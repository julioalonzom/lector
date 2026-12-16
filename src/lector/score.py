"""Score page-file drafts against golden page files.

Works for any route (lector drafts, raw OCR, VLM readers): it only needs two
directories of `<stem>.md` files.

Metrics per page:
  md_cer    edit distance on the whole page file (text + markup + note placement) / gold length.
            The headline: what fraction of the page a VLM fixer must rewrite.
  hunks     word-level diff hunks on the page file.
  edits / fix_tokens   Edit calls (nearby hunks merged) and the output tokens they cost a fixer.
  fix/new   fix_tokens / tokens to write the page from scratch (capped at 1: past that, rewrite).
  patch/new the same with one `lector patch` corrections list instead of Edit calls (3 tokens a line).
            The number that says whether a draft saves the VLM pass money.
  cer_body / cer_notes / wer   text only (markup stripped), body and footnotes apart.
  italic_f1 / bold_f1          per word, over words both sides agree on.
  para_f1   paragraph breaks, over agreed words.
  notes     footnotes found / gold footnotes, and how many are anchored after the right word.
  found     notes the draft has at all (text match, anywhere), apart by kind: footnotes, marginal notes
            (`^[⟦M⟧ …]` in the gold) and notes continued from the previous page (`⟦CONTINUED-NOTE⟧`).
            The safety numbers: a dropped note is what a text-only fixer can't repair.
  fs        f / long s / s confusions over aligned words (`fs_confusion`), pooled: f misread (as ſ or s), ſ or s
            misread as f, and, on pages whose gold keeps ſ, ſ written as s and s as ſ. Separate from CER because
            one stroke tells f from ſ and many confusions are real words either way (fit/ſit): a model can score
            well on CER and still corrupt every ſ/f it doubts. `--fold` leaves f alone, so `f_err` is comparable
            across folded and diplomatic gold.
Besides each work and ALL, the summary has OLD (works whose gold keeps ſ: hand-press print) and NEW (the rest).
Long s is reported as precision, recall and F1 over the ſ the reader wrote and the ſ the gold has, always on the
unfolded text, with or without `--fold`: both are standing parts of every score (BENCHMARK.md rule 7).

`--fold` folds orthography (æ→ae, j→i, accents, ſ) before comparing: use it to ignore
house-style differences between a diplomatic draft and a normalized gold.
"""
import argparse
import difflib
import json
import re
import sys
import unicodedata
from pathlib import Path

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

QUOTES = str.maketrans({"“": '"', "”": '"', "„": '"', "‘": "'", "’": "'", " ": " "})


def fold(s):
    s = s.replace("æ", "ae").replace("Æ", "Ae").replace("œ", "oe").replace("Œ", "Oe").replace("ſ", "s")
    s = "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c))
    return s.replace("j", "i").replace("J", "I")


def canon(md, folded=False, drop_editor=True):
    """Page file -> canonical form: comments and editor's notes out, spacing normalized."""
    md = unicodedata.normalize("NFC", md).translate(QUOTES)
    md = re.sub(r"<!--.*?-->", "", md, flags=re.S)
    if drop_editor:
        md = re.sub(r"\^\[[^\]]*?(?:[Ee]ditor|the print (?:reads|sets|has))[^\]]*\]", "", md)
    # a whole-bold line is its own block even without a blank line around it
    md = re.sub(r"^(\*\*[^\n]*\*\*)[ \t]*$", r"\n\1\n", md, flags=re.M)
    md = re.sub(r"\s+\^\[", "^[", md)
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", md)]
    md = "\n\n".join(p for p in paras if p)
    md = re.sub(r"«\s*", "« ", md)
    md = re.sub(r"\s*»", " »", md)
    md = re.sub(r"([,;])(?=[^\W\d])", r"\1 ", md)
    md = re.sub(r" +([;:,.!?)\]])", r"\1", md)
    md = re.sub(r"([(\[]) +", r"\1", md)
    return fold(md) if folded else md


def words(md):
    """Canonical page file -> [(text, italic, bold, note_id, para_end)]."""
    out, ital, bold, note, depth, nid = [], False, False, None, 0, 0
    for pi, para in enumerate(md.split("\n\n")):
        buf, flags = [], []
        i = 0

        def flush():
            if buf:
                core = [f for c, f in zip(buf, flags) if c.isalnum()] or flags
                out.append(("".join(buf),
                            sum(f[0] for f in core) * 2 > len(core),
                            sum(f[1] for f in core) * 2 > len(core),
                            core[0][2], False))
                buf.clear(), flags.clear()

        while i < len(para):
            c = para[i]
            if para.startswith("**", i):
                bold = not bold; i += 2; continue
            if c == "*":
                ital = not ital; i += 1; continue
            if para.startswith("^[", i) and note is None:
                flush(); nid += 1; note = nid; depth = 1; i += 2; continue
            if note is not None and c == "[":
                depth += 1
            if note is not None and c == "]":
                depth -= 1
                if depth == 0:
                    flush(); note = None; i += 1; continue
            if c.isspace():
                flush()
            else:
                buf.append(c); flags.append((ital, bold, note))
            i += 1
        flush()
        ital = bold = False  # markup never spans a paragraph
        if out:
            t = out[-1]
            out[-1] = t[:4] + (True,)
    return out


def key(w):
    return re.sub(r"[^\w]", "", fold(w).lower())


CHARS_PER_TOKEN = 3.2   # Latin with markup, measured roughly on Claude's tokenizer
EDIT_OVERHEAD = 40      # tokens of tool-call scaffolding per Edit
PATCH_OVERHEAD = 3      # tokens per line of a `lector patch` corrections list (" => ", newline)
CONTEXT = 2             # words of context an Edit needs on each side to be unique


def fix_cost(G, P, ops, merge_gap=6, overhead=EDIT_OVERHEAD):
    """Output tokens a fixer spends turning draft P into gold G with Edit calls: hunks closer than
    merge_gap words become one call; each call carries old and new text plus context and overhead."""
    groups = []
    for o in ops:
        if groups and o[1] - groups[-1][-1][2] < merge_gap:
            groups[-1].append(o)
        else:
            groups.append([o])
    tokens = 0
    for grp in groups:
        g0, g1 = max(0, grp[0][1] - CONTEXT), min(len(G), grp[-1][2] + CONTEXT)
        p0, p1 = max(0, grp[0][3] - CONTEXT), min(len(P), grp[-1][4] + CONTEXT)
        chars = len(" ".join(G[g0:g1])) + len(" ".join(P[p0:p1]))
        tokens += chars / CHARS_PER_TOKEN + overhead
    return len(groups), tokens


def f1(tp, fp, fn):
    if tp + fp + fn == 0:
        return None
    return 2 * tp / (2 * tp + fp + fn)


def notes(md):
    """Top-level ^[…] contents, in order."""
    out, i = [], 0
    while (i := md.find("^[", i)) >= 0:
        depth, j = 1, i + 2
        while j < len(md) and depth:
            depth += {"[": 1, "]": -1}.get(md[j], 0)
            j += 1
        out.append(md[i + 2:j - 1])
        i = j
    return out


def found(g, p):
    """Gold notes the draft has, by kind: {kind: [found, gold]}."""
    pn = [re.sub(r"⟦(?:M|R)⟧\s*", "", n) for n in notes(p)]
    out = {"foot": [0, 0], "marg": [0, 0], "cont": [0, 0]}
    for n in notes(g):
        kind = "marg" if n.startswith("⟦M⟧") else "foot"
        n = re.sub(r"⟦(?:M|R)⟧\s*", "", n)
        out[kind][1] += 1
        best = max(range(len(pn)), key=lambda k: Levenshtein.normalized_similarity(n, pn[k]), default=None)
        if best is not None and Levenshtein.normalized_similarity(n, pn[best]) >= 0.6:
            out[kind][0] += 1
            pn.pop(best)
    for para in g.split("\n\n"):
        if para.startswith("⟦CONTINUED-NOTE⟧"):
            t = para.removeprefix("⟦CONTINUED-NOTE⟧").strip()[:120]
            out["cont"][1] += 1
            out["cont"][0] += fuzz.partial_ratio(t, p) >= 80
    return out


def margins_last(md):
    """Marginal notes (`^[⟦M⟧ …]`) moved to the end of their paragraph. Where a marginal note is anchored is a
    convention (clause end, printed line), not something the page shows, so md_cer doesn't score it."""
    out = []
    for para in md.split("\n\n"):
        ms = [n for n in notes(para) if n.startswith("⟦M⟧")]
        for n in ms:
            para = para.replace("^[" + n + "]", "", 1)
        out.append(re.sub(r" +", " ", para).strip() + "".join("^[" + n + "]" for n in ms))
    return "\n\n".join(out)


FS = "fſs"


def _fskey(w):
    """Letters of a word with f, ſ and s merged: words that differ only there align."""
    w = "".join(c for c in unicodedata.normalize("NFD", w) if not unicodedata.combining(c))
    return re.sub(r"[^\w]", "", w).translate(str.maketrans("fſjvJV", "ssiuIU")).lower()


def fs_confusion(gold_words, pred_words):
    """{gold char + pred char: n} over f/ſ/s positions of aligned words, gold char in f, ſ, s."""
    strip = lambda w: [c for c in unicodedata.normalize("NFD", w) if not unicodedata.combining(c) and c.isalpha()]
    gk, pk = [_fskey(w) for w in gold_words], [_fskey(w) for w in pred_words]
    out = {}
    for a, b, n in difflib.SequenceMatcher(None, gk, pk, autojunk=False).get_matching_blocks():
        for k in range(n):
            g, p = strip(gold_words[a + k]), strip(pred_words[b + k])
            if len(g) != len(p):
                continue
            for x, y in zip(g, p):
                if x in FS:
                    out[x + y] = out.get(x + y, 0) + 1
    return out


def fs_summary(conf, long_s):
    """Pooled confusion -> the reported numbers. `long_s`: some gold page keeps ſ, so ſ/s is scored too."""
    c = lambda g, p: conf.get(g + p, 0)
    f_n = sum(v for k, v in conf.items() if k[0] == "f")
    out = {"f_n": f_n, "f_as_s": c("f", "ſ") + c("f", "s"), "s_as_f": c("ſ", "f") + c("s", "f")}
    out["f_err"] = (out["f_as_s"] + out["s_as_f"]) / max(1, f_n + c("ſ", "f") + c("s", "f"))
    if long_s:
        ls = sum(v for k, v in conf.items() if k[0] == "ſ")
        wrote = c("ſ", "ſ") + c("s", "ſ") + c("f", "ſ")   # every ſ the reader wrote at an f/ſ/s position
        out |= {"long_s_n": ls, "long_s_as_s": c("ſ", "s"), "s_as_long_s": c("s", "ſ"),
                "long_s_recall": c("ſ", "ſ") / max(1, ls), "long_s_precision": c("ſ", "ſ") / max(1, wrote)}
        pr, rc = out["long_s_precision"], out["long_s_recall"]
        out["long_s_f1"] = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    return out


def fs_str(fs):
    s = f"fs: f_err={fs['f_err']:.4f} f->s/ſ={fs['f_as_s']} s/ſ->f={fs['s_as_f']} (f={fs['f_n']})"
    if "long_s_n" in fs:
        s += (f" ſ_P={fs['long_s_precision']:.4f} ſ_R={fs['long_s_recall']:.4f} ſ_F1={fs['long_s_f1']:.4f}"
              f" ſ->s={fs['long_s_as_s']} s->ſ={fs['s_as_long_s']} (ſ={fs['long_s_n']})")
    return s


def runs(n, matched):
    """Longest run of the n words not in `matched` (an aligned index set)."""
    best = cur = 0
    for i in range(n):
        cur = 0 if i in matched else cur + 1
        best = max(best, cur)
    return best


def score_page(gold_md, pred_md, folded=False):
    g, p = canon(gold_md, folded), canon(pred_md, folded)
    r = {"found": found(g, p), "old": "ſ" in gold_md}   # before folding: the gold keeps ſ only on old print
    untag = lambda md: re.sub(r"⟦(?:M|R)⟧\s*", "", margins_last(md))   # the tag isn't scored, so older routes compare
    g, p = untag(g), untag(p)
    gw, pw = words(g), words(p)
    r |= {"md_cer": Levenshtein.distance(p, g) / max(1, len(g)), "gold_chars": len(g)}

    tok = lambda md: md.replace("\n\n", " ¶ ").split()
    G, P = tok(g), tok(p)
    ops = [o for o in difflib.SequenceMatcher(None, G, P, autojunk=False).get_opcodes() if o[0] != "equal"]
    r["hunks"] = len(ops)
    r["edits"], r["fix_tokens"] = fix_cost(G, P, ops)
    r["patch_tokens"] = fix_cost(G, P, ops, overhead=PATCH_OVERHEAD)[1]
    r["scratch_tokens"] = len(g) / CHARS_PER_TOKEN

    text = lambda ws, notes: " ".join(w[0] for w in ws if (w[3] is not None) == notes)
    for name, notes in (("cer_body", False), ("cer_notes", True)):
        gt, pt = text(gw, notes), text(pw, notes)
        r[name] = Levenshtein.distance(pt, gt) / len(gt) if gt else (None if not pt else 1.0)
    gk, pk = [key(w[0]) for w in gw], [key(w[0]) for w in pw]
    r["wer"] = Levenshtein.distance(pk, gk) / max(1, len(gk))

    # attribute agreement over aligned words
    cnt = {k: [0, 0, 0] for k in ("italic", "bold", "para")}
    anchors_ok, pairs = 0, {}
    for a, b, n in difflib.SequenceMatcher(None, gk, pk, autojunk=False).get_matching_blocks():
        for k in range(n):
            pairs[a + k] = b + k
    # how VLMs fail where OCR doesn't: a skipped passage (column jump) or text not on the page (loop, recitation)
    r["omit_max"], r["insert_max"] = runs(len(gk), pairs.keys()), runs(len(pk), set(pairs.values()))
    # f / ſ / s are always scored unfolded: --fold would erase the very letters, and every recorded eval is folded
    fw = (gw, pw) if not folded else (words(untag(canon(gold_md))), words(untag(canon(pred_md))))
    r["fs_conf"], r["long_s"] = fs_confusion(*([w[0] for w in ws] for ws in fw)), r["old"]
    for gi, pi in pairs.items():
        G, P = gw[gi], pw[pi]
        for name, idx in (("italic", 1), ("bold", 2), ("para", 4)):
            if G[idx] and P[idx]: cnt[name][0] += 1
            elif P[idx]: cnt[name][1] += 1
            elif G[idx]: cnt[name][2] += 1
    for name, c in cnt.items():
        r[f"{name}_f1"] = f1(*c)
        r[f"{name}_counts"] = c
    # footnotes & marginal notes: count, and anchor = the body word right before the note.
    # Use a multiset (Counter) because margins_last() places multiple marginal notes at the same paragraph-end anchor.
    from collections import Counter

    def anchors(ws):
        out = []
        for i, w in enumerate(ws):
            if w[3] is not None and (i == 0 or ws[i - 1][3] != w[3]):
                j = i - 1
                while j >= 0 and ws[j][3] is not None:
                    j -= 1
                out.append(j)
        return out
    ga, pa_list = anchors(gw), anchors(pw)
    pa = Counter(pa_list)
    anchored = 0
    for j in ga:
        pj = pairs.get(j) if j >= 0 else None
        if pj is not None and pa[pj] > 0:
            anchored += 1
            pa[pj] -= 1
    r["notes_gold"], r["notes_pred"], r["notes_anchored"] = len(ga), len(pa_list), anchored
    return r


SKIP = 30   # words: a run this long is a lost passage or an invented one, not misreadings
AVG = ["md_cer", "hunks", "edits", "fix_tokens", "scratch_tokens", "cer_body", "cer_notes", "wer", "italic_f1", "bold_f1", "para_f1"]


def summarize(rows):
    out = {}
    for k in AVG:
        vals = [r[k] for r in rows if r.get(k) is not None]
        out[k] = sum(vals) / len(vals) if vals else None
    # pooled F1s are steadier than page means when a page has 2 italics
    for name in ("italic", "bold", "para"):
        c = [sum(r[f"{name}_counts"][i] for r in rows) for i in range(3)]
        out[f"{name}_f1_pooled"] = f1(*c)
    out["notes"] = f"{sum(r['notes_anchored'] for r in rows)}/{sum(r['notes_gold'] for r in rows)} anchored, {sum(r['notes_pred'] for r in rows)} predicted"
    out["pages"] = len(rows)
    out["omits"] = sum(r["omit_max"] >= SKIP for r in rows)      # pages that lost a passage
    out["inserts"] = sum(r["insert_max"] >= SKIP for r in rows)  # pages with a run of text the page doesn't have
    conf = {}
    for r in rows:
        for k, v in r["fs_conf"].items():
            conf[k] = conf.get(k, 0) + v
    out["fs"] = fs_summary(conf, any(r["long_s"] for r in rows))
    out["found"] = {k: [sum(r["found"][k][i] for r in rows) for i in (0, 1)] for k in ("foot", "marg", "cont")}
    # a fixer rewrites a page whenever that is cheaper than editing it
    fix = sum(min(r["fix_tokens"], r["scratch_tokens"]) for r in rows)
    out["fix_vs_scratch"] = fix / max(1, sum(r["scratch_tokens"] for r in rows))
    patch = sum(min(r["patch_tokens"], r["scratch_tokens"]) for r in rows)
    out["patch_vs_scratch"] = patch / max(1, sum(r["scratch_tokens"] for r in rows))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gold", type=Path, help="golden dir; subdirs are works (golden/<work>/<stem>.md)")
    ap.add_argument("pred", type=Path, help="predictions, same layout as gold")
    ap.add_argument("--fold", action="store_true")
    ap.add_argument("--json", type=Path)
    ap.add_argument("-v", "--verbose", action="store_true", help="per-page rows")
    ap.add_argument("--record", metavar="RUN", help="append the summary to experiments-test.tsv under this run name")
    ap.add_argument("--note", default="")
    a = ap.parse_args(argv)

    rows, missing = [], []
    for g in sorted(a.gold.rglob("*.md")):
        rel = g.relative_to(a.gold)
        p = a.pred / rel
        if not p.exists():
            missing.append(str(rel)); continue
        r = score_page(g.read_text(), p.read_text(), a.fold)
        r["page"], r["work"] = str(rel), rel.parts[0] if len(rel.parts) > 1 else "-"
        rows.append(r)
    if not rows:
        sys.exit(f"no predictions found under {a.pred}")

    fmt = lambda v: "  -  " if v is None else (f"{v:5.3f}" if isinstance(v, float) else str(v))
    cols = ["md_cer", "edits", "fix_tokens", "cer_body", "cer_notes", "wer", "italic_f1", "bold_f1", "para_f1"]
    print(f"{'':28}" + " ".join(f"{c[:9]:>9}" for c in cols) + "  fix/new patch/new  notes")
    if a.verbose:
        for r in rows:
            print(f"{r['page']:28}" + " ".join(f"{fmt(r[c]):>9}" for c in cols)
                  + f"  {min(1, r["fix_tokens"] / r["scratch_tokens"]):7.2f} {min(1, r["patch_tokens"] / r["scratch_tokens"]):9.2f}  {r['notes_anchored']}/{r['notes_gold']}({r['notes_pred']}) omit {r['omit_max']} insert {r['insert_max']}")
    groups = {}
    for r in rows:
        groups.setdefault(r["work"], []).append(r)
    summary = {w: summarize(rs) for w, rs in groups.items()}
    # old print = a work whose gold keeps ſ (diplomatic gold of a hand-press book); one mean over both hides either
    old = {w for w, rs in groups.items() if any(r["old"] for r in rs)}
    for name, sel in (("OLD", [r for r in rows if r["work"] in old]), ("NEW", [r for r in rows if r["work"] not in old])):
        if sel and len(sel) < len(rows):
            summary[name] = summarize(sel)
    summary["ALL"] = summarize(rows)
    for w, s in summary.items():
        vals = [s[c] if c not in ("italic_f1", "bold_f1", "para_f1") else s[c + "_pooled"] for c in cols]
        print(f"{w + ' (' + str(s['pages']) + 'p)':28}" + " ".join(f"{fmt(v):>9}" for v in vals)
              + f"  {s['fix_vs_scratch']:7.2f} {s['patch_vs_scratch']:9.2f}  {s['notes']}  found {found_str(s)}")
    if missing:
        print(f"missing predictions: {len(missing)} ({', '.join(missing[:5])}...)", file=sys.stderr)
    if a.json:
        a.json.write_text(json.dumps({"pages": rows, "summary": summary}, indent=1, ensure_ascii=False))
    if a.record:
        record(a.record, summary, a.fold, a.note)


def found_str(s):
    return " ".join(f"{k}={a}/{b}" for k, (a, b) in s["found"].items() if b) + f" omit30={s['omits']} insert30={s['inserts']} " + fs_str(s["fs"])


TEST_LOG = Path(__file__).resolve().parents[2] / "experiments-test.tsv"


def record(run, summary, folded, note):
    """One row per scored route on the held-out test works (data/pages/test): overall + md_cer per work."""
    import subprocess
    import time
    works = sorted(w for w in summary if w != "ALL")
    f = lambda v: "" if v is None else f"{v:.4f}"
    al = summary["ALL"]
    cols = ["date", "git", "run", "fold", "md_cer", "wer", "patch_vs_scratch", "italic_f1", "bold_f1", "para_f1"]
    row = [time.strftime("%Y-%m-%d %H:%M"),
           subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
           run, str(folded), f(al["md_cer"]), f(al["wer"]), f(al["patch_vs_scratch"]), f(al["italic_f1_pooled"]),
           f(al["bold_f1_pooled"]), f(al["para_f1_pooled"])]
    cols += ["pages", "md_cer_by_work", "notes_found", "note"]   # one column for all works: the schema survives new test works
    row += [str(al["pages"]), " ".join(f"{w}={f(summary[w]['md_cer'])}" for w in works), found_str(al), note]
    new = not TEST_LOG.exists()
    with TEST_LOG.open("a") as fh:
        if new:
            fh.write("\t".join(cols) + "\n")
        fh.write("\t".join(row) + "\n")


if __name__ == "__main__":
    main()
