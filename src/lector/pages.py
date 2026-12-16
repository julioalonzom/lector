"""Page pairs (scan, page file) from the scriptorium works, for training and evaluating page readers.

Every work's page files are brought into one dialect, the one lector drafts and the golden set uses:
- one paragraph per block;
- `*italic*`, whole-bold heading lines;
- notes as `^[…]` at their anchors.

Comments and zone markers are dropped, but zone text stays, since it is printed on the page. Leonine
apparatus and marginal entries move to their anchors. Long s is folded to s, because the works
disagree on it. Each work is tagged diplomatic or normalized (see SPLIT).

Notes the page doesn't print are dropped: editorial notes (`^[Editor's note: the print reads …]`) out of
every target, and training pages with a "the print reads X" note are skipped, since their body holds the
emended word ("so the print; probably …" notes leave the body as printed, so those pages stay).
Printed marginal notes are tagged `^[⟦M⟧ …]` (works in MARGINAL, Leonine `*N` entries), so readers and
the scorer can tell them from footnotes. The reader is kind-blind (Julio, 2026-11-01): a note's kind
(summary, citation, gloss…) needs the whole paragraph, so scouting and QA assign it, not the reader;
targets drop the source's `⟦R⟧` summary role and keep the note's words and font. An adjacent `^[⟦R-NOTE⟧ Editor's note: …]` explicitly belongs to the preceding rubric in source;
like other unprinted editorial notes it is removed from targets. Existing emended-page exclusions apply.

The split is by **work**. A test work is never trained on, and golden pages are never trained on:

  uv run python -m lector.pages build      -> data/pages/{train,test}/<work>/<stem>.{jpg,md} + data/pages/index.json
  uv run lector score data/pages/test runs/<route>      # score a route on the test works
"""
import json
import os
import re
import sys
from pathlib import Path

from PIL import Image

from . import ROOT

WORKS = Path(os.environ.get("LECTOR_WORKS_DIR", Path.home() / "code/scriptorium/works"))
OUT = ROOT / "data" / "pages"
E2E = Path(os.environ.get("LECTOR_E2E_DIR", Path.home() / "code/scriptorium/evals/e2e-digitize/gold"))   # read only, like WORKS
GOLD = ROOT / "golden"
GOLD_OLD = ROOT / "golden-old"   # old-print reference pages: Bañez 1602 (QQ 65+, no overlap with banez-1934)
KEPT = ROOT / "cache" / "pages-ft4"   # the ft4 build's images (Torquemada, Lombard: their scans are gone)
MAXSIDE = 1600   # stored scans; readers downsample further as they need
N_TEST = 20      # pages sampled from each test work
VAL = 0.03       # share of each training work held out for validation (evenly spaced)
MARGINAL = {"alvarez", "torquemada", "banez-1602"}   # every printed note in these is a marginal note
# Training pages whose target leaves out printed text or doesn't match its scan, found by `lector.audit` (Vision OCR
# of the same scan) and checked by hand, 2026-10-11. A page that drops text teaches the reader to skip.
DEFECTS = {
    "franzelin-de-deo-uno": {"pg-053": "invented '(continued)' labels", "pg-058": "unnumbered note left out",
                             "pg-218": "continued note left out", "pg-439": "note block moved to the previous page",
                             "pg-454": "lines missing", "pg-679": "***", "pg-680": "***", "pg-684": "***", "pg-685": "***"},
    "franzelin": {"pg-041": "lines missing", "pg-122": "15 lines missing", "pg-212": "lines missing"},
    "banez-1934": {"pg-047": "lines missing", "pg-576": "scan of another print", "pg-577": "scan of another print",
                   "pg-578": "scan of another print"},
    "torquemada": {"pg-648": "lines missing", "pg-654": "lines missing", "pg-814": "lines missing",
                   "pg-915": "lines missing"},
}
# Salmanticenses records its printed marginal labels in the page comment only ("marginals (dropped): …"), the
# convention Brizeno was removed for: it teaches skipping margins. Pages whose comment lists marginals stay out.
MARGINS_DROPPED = re.compile(r"marginal\w*[^:|]{0,25}:\s*(?!none|no\b|-|—)\S", re.I)
# Test pages fixed by name: "evenly spaced" would move as a work grows and put old test pages in training.
# Benchmark v0 (2026-11-01) added pages evenly spaced over each work's clean pages (no emendation left, counts
# matching, 800+ characters); Álvarez's from pp. 332+, which ft4 never saw. Never remove a page from these sets.
_s = lambda *ns, w=3: {f"pg-{n:0{w}d}" for n in ns}
TEST_STEMS = {
    "alvarez": _s(21, 34, 48, 61, 74, 88, 101, 115, 128, 141, 155, 168, 181, 195, 208, 222, 235, 248, 262, 275,
                  363, 421, 467, 514, 561, 608, 656, 704, 754, 809),
    "banez-prima-pars-q27-64": _s(326, 347, 368, 391, 413, 435, 458, 481, 503, 524, 548, 574, 599, 624, 646),
    "soto-de-natura-et-gratia": _s(9, 27, 45, 63, 81, 99, 117, 135, 154, 172, 192, 210, 228, 247, 266),
    "franzelin-de-divina-traditione": _s(40, 101, 162, 228, 288, 349, 411, 473, 533, 595, 656, 717, w=4),
    "billot-de-inspiratione": _s(18, 35, 52, 69, 86, 104, 121, 138, 155, 172),
    "billot-de-immutabilitate": _s(195, 211, 229, 245, 261, 278, 294, 310, 327, 344),
    "hurtado-universa-philosophia": _s(6, 13, 21, 27, 35, 42, 50, 56, 64, 70),
    "merkelbach-summa-theologiae-moralis-ii": _s(14, 25, 37, 48, 60, 71, 83, 95, 108, 120, 131, 143, 154, 167, 188),
    # Pinned 2026-12-13, before these works first train (ft7): `python -m lector.pages pins`, n shared by one print.
    "barbieri-cursus-theologicus": _s(43, 96, 150, 203, 259, 312, 366, 421, 474, 530, 583, 636, 689, 742, 796),
    "billuart-t4": _s(48, 139, 232, 325, 419),
    "billuart-t5": _s(12, 103, 196, 289, 382),
    "billuart-t6": _s(28, 120, 212, 308, 399),
    "poinsot-nat-quarta-de-anima": _s(39, 82, 126, 170, 215, 258, 302, 345, 388, 432),
    "poinsot-nat-tertia-tail": _s(717, 761, 804, 848, 892),
    "scotus-academicus-xi": _s(35, 83, 132, 180, 228, 276, 325, 373, 423, 473),
    "scotus-academicus-xii": _s(36, 84, 132, 181, 229),
    "albert-perihermenias": _s(377, 385, 394, 402, 411, 420, 429, 437, 446, 454),
    "leonine-summa-t05": _s(177, 372, 568),
    "leonine-summa-t06": _s(192, 391),
    "leonine-summa-t07": _s(124, 325),
    "leonine-summa-t08": _s(208, 404),
    "leonine-summa-t09": _s(183, 379),
    "leonine-summa-t10": _s(102, 299, 496),
    "leonine-summa-t11": _s(153, 351, 549),
    "leonine-summa-t12": _s(166, 362),
    "leonine-t12-supplementum": _s(657),
}
M = "⟦M⟧ "
EDITORIAL = re.compile(r"\^\[[^\]]*?(?:[Ee]ditor|the print (?:reads|sets|has))[^\]]*\]")
EMENDED = re.compile(r"\^\[[^\]]*?print reads[^\]]*\]")   # the body beside it was corrected away from the print
# The contract's emendation form: the body carries Y, the print has X. Restoring X makes the page diplomatic again.
READ = re.compile(r"\^\[(?:⟦R-NOTE⟧ )?(?:\d+\. )?Editor[’']s note: the print reads (.+?); read (.+?)\.\]")
PRINTED = re.compile(r"the print reads (.+?)(?:[;,]|\.\]|\]$)")

# work -> (era, split, mode). Mode is what the page files are, from each work's brief and spot checks:
# diplomatic copies the print; normalized is a house-style reading text (Franzelin: & -> et, accents
# stripped; Bañez 1934: certain emendations; Torquemada: contractions expanded). Diplomatic targets keep long s
# as printed (Julio, 2026-11-01: diplomatic means diplomatic); normalized ones write s. ft1–ft6 wrote s everywhere.
# Álvarez is split by page: N_TEST pages are test, the rest train.
SPLIT = {
    # franzelin and banez-1934: out from ft7. Normalized house files (& -> et, accents stripped, emendations): with
    # ~4,000 modern diplomatic pages to train on, pages that differ from their print only teach rewriting.
    "salmanticenses": ("modern", "train", "diplomatic"),
    "leonine-t4": ("modern", "train", "diplomatic"),
    # leonine-t5: out. None of its page files carries the printed critical apparatus (audit, 2026-10-11).
    # brizeno: out. Its page files omit the printed marginal notes by house decision, which teaches skipping them.
    # torquemada: out from ft7 (Julio, 2026-11-06). Old print whose targets fold long s to s and expand
    # contractions, against old-print diplomatic targets that keep ſ: the same glyph taught two ways.
    "alvarez": ("old", "both", "diplomatic"),
    # banez-1968 and lombard retired (2026-11-28): normalized legacy house files; Lombard apparatus had English
    # paraphrases and broken note syntax. Replaced by diplomatic old-print test sets (Douai Bañez 1614, Soto 1550).
    "banez-prima-pars-q27-64": ("old", "both", "diplomatic"),
    "soto-de-natura-et-gratia": ("old", "both", "diplomatic"),
    # benchmark v0/v1 (BENCHMARK.md). Merkelbach Tomus II is held out whole: an unseen modern work,
    # and it keeps golden/merkelbach (Tomus I, same press) unseen. Franzelin De Deo uno is all train: ft4 saw it.
    # Billot (both volumes) and Hurtado were drafted by lector ft4 + DeepSeek: test-only (never train/val).
    "merkelbach-summa-theologiae-moralis-ii": ("modern", "test", "diplomatic"),
    "franzelin-de-divina-traditione": ("modern", "test", "diplomatic"),
    "billot-de-inspiratione": ("modern", "test", "diplomatic"),
    "billot-de-immutabilitate": ("modern", "test", "diplomatic"),
    "hurtado-universa-philosophia": ("old", "test", "diplomatic"),
}


# Declared works that do not join train/val. The Leonine volumes joined in ft7, pinned and capped (CAP).
HOLD_DECLARED = {
    "guillelmus-de-la-mare-correctorium",   # the same 432 page files as richard-knapwell-correctorium-quare (below)
    "proclus-elementatio-theologica",       # Greek text (Dodds 1963), another reading task
    "berthold-expositio-proclus", "berthold-expositio-proclus-3",   # no scans left; a 20th-century edition
    "molina-concordia-liberi-arbitrii",     # read by small in-harness subagents, not a stronger teacher; no scans
    "lennerz-de-deo-uno", "meyer-institutiones-iuris-naturalis",    # no scans left, no test pages pinned
    "aquinas-super-ephesios",               # 80 of 81 page files leave the printed footnotes out ("footnotes: N dropped")
    # Glorieux 1927: every page prints a numbered variant apparatus and lettered source notes; the page files carry
    # neither (3 notes in 432 pages; pg-200 checked on the scan, 2026-12-13)
    "richard-knapwell-correctorium-quare",
    # The Leonine Aristotle commentaries (t. 1-3, read with reader-prompt-lectiones) leave out the printed critical
    # apparatus and the marginal variants: De caelo has an apparatus zone on 4 of 256 pages, and its print carries
    # one on most (pg-110: `θ) vel per tantam…` and the marginal `distant v.` are not in the file). As leonine-t5.
    "leonine-t01-caietani-peri-hermeneias", "leonine-t01-peri-hermeneias", "leonine-t01-posteriora-analytica",
    "leonine-t02-physicorum", "leonine-t03-de-caelo", "leonine-t03-de-generatione", "leonine-t03-meteora",
}
# Gold pages of scriptorium's evals/e2e-digitize (slice.json orig_pages): never trained, so a lector arm there is
# a fair comparison. ft5 and ft6 did train on the Álvarez five.
HELD = {
    "soto-de-natura-et-gratia": _s(12, 13, 14, 15, 16),
    "alvarez": _s(595, 596, 597, 598, 599),
    "leonine-summa-t07": _s(157, 158, 159, 160),
}
VAL_MAX = 6   # validation pages per work: the val pass runs every 75 steps, and 30 works at 3% would be 250 pages
# Works whose scans scriptorium deleted after the facsimile upload: the published copy (WebP, 2400 px) is at
# media.scholathomistica.com/scans/<site slug>/<sha256 of the uploaded file>.webp (facsimile-uploads.json).
WEB = {
    "billuart-t4": "summa-summae-s-thomae-tomus-iv", "billuart-t5": "summa-summae-s-thomae-tomus-v",
    "billuart-t6": "summa-summae-s-thomae-tomus-vi",
    "poinsot-nat-quarta-de-anima": "cursus-philosophicus-thomisticus-tertia-pars-philosophiae-naturalis",
    "poinsot-nat-tertia-tail": "cursus-philosophicus-thomisticus-secunda-pars-philosophiae-naturalis",
}


def cap(work):
    """Most train pages a work gives (evenly spaced). The 16 new Leonine volumes hold 5,200 pages of one layout
    family: uncapped they would be half the training set and drown the old print."""
    return 100 if work.startswith("leonine-") and work != "leonine-t4" else 10 ** 6


def _golden(work):
    return {p.stem for p in (GOLD / work).glob("*.md")}


def _leonine(md):
    """Zones -> body text with apparatus (`α) …`) and marginal (`*1 …`) entries placed at their anchors. Entries are
    placed in print order, each at the first anchor of its letter still open: the letters restart with every article,
    so one page can carry two `α)` (keyed by letter, the second replaced the first and its printed text was lost)."""
    body, app, zone = [], [], "THOMAS"
    for line in md.splitlines():
        m = re.fullmatch(r"<<<(END )?([A-Z-]+)>>>", line.strip())
        if m:
            zone = "THOMAS" if m[1] else m[2]
            body.append("")   # a zone is a block of its own on the page
        elif zone.endswith("APPARATUS") or zone.endswith("MARGINALIA"):
            app.append(line)
        else:
            body.append(line)
    text, notes = "\n".join(body), []
    for line in app:
        e = re.match(r"\s*(\*\d+|[α-ωϛϝϰ]{1,2}\)|[a-z0-9]{1,2}\))\s*(.*)", line)
        # a reader sometimes writes χ as x: a Latin or digit key counts only when the body carries its anchor
        if e and (e[1][0] in "*" or re.match("[α-ωϛϝϰ]", e[1]) or f"[{e[1][:-1]}]" in text):
            # `*1` numbers a marginal reference in the old page files only (the print has a bare asterisk): the note
            # is its words, as in the volumes read since, whose page files tag ⟦M⟧ themselves
            notes.append([e[1].rstrip(")"), M + e[2].strip() if e[1][0] == "*" else f"{e[1]} {e[2]}".strip()])
        elif notes and line.strip().strip("-—"):
            notes[-1][1] += " " + line.strip()
    for k, v in notes:
        anchor = f"[{k}]"
        text = text.replace(anchor, f"^[{v}]", 1) if anchor in text else text.rstrip() + f"^[{v}]"
    return re.sub(r"\[(\*\d+|[α-ωϛϝϰ]{1,2})\]", "", text)   # anchors with no entry on this page


def restore(md):
    """Undo contract emendations (`the print reads X; read Y.`, Y just before the note) -> (md, ok). ok is False
    when a "print reads" note is left whose printed form isn't in the body before it: the body was emended."""
    ok = True
    for m in reversed(list(EMENDED.finditer(md))):
        before = md[max(0, m.start() - 400):m.start()]
        r = READ.fullmatch(m[0])
        x = r[1] if r else (PRINTED.search(m[0]) or [None, None])[1]
        if r and r[2] in before and (x not in before or before.rfind(r[2]) > before.rfind(x)):
            i = m.start() - len(before) + before.rfind(r[2])
            md = md[:i] + x + md[i + len(r[2]):]
        elif not (x and x.strip("*") in before):
            ok = False
    return md, ok


def target(md, work):
    """A work's page file -> the common page-file dialect."""
    md = re.sub(r"<!--.*?-->", "", md, flags=re.S)
    if work.startswith("leonine"):
        md = _leonine(md)
    md = re.sub(r"^[ \t]*<<<(END )?[A-Z-]+>>>[ \t]*$", "", md, flags=re.M)
    if SPLIT.get(work, ("", "", "diplomatic"))[2] == "normalized":
        md = md.replace("ſ", "s")
    md = restore(md)[0]
    md = EDITORIAL.sub("", md).replace("⟦M⟧⟦R⟧", "⟦M⟧")   # kind-blind (module docstring)
    if work in MARGINAL:
        md = re.sub(r"\^\[(?!⟦M⟧)", "^[" + M, md)   # pages under the contract tag their own
    md = re.sub(r"\n{3,}", "\n\n", md)
    return md.strip() + "\n"


SELF_READER = re.compile(r"\b(?:lector(?:-[a-z0-9-]+)?|reader-ft\d+|ft[1-9]\d*)\b", re.I)
OCR_ONLY_READER = re.compile(r"\b(?:no vlm|text-only cleanup|macos vision ocr)\b", re.I)


def is_self_distilled(work_json: dict) -> bool:
    """True when a work's primary reader/drafter in work.json was lector itself.

    Training lector on books drafted by lector risks self-distillation / model collapse:
    only works read by a stronger vision teacher (e.g. Gemini 3.8 Flash, frontier vision)
    may enter train/val. Held-out scan-verified test pages (TEST_STEMS) remain eligible
    for test-only evaluation.
    """
    reader = work_json.get("reader")
    if not reader:
        return False
    blob = reader if isinstance(reader, str) else json.dumps(reader, ensure_ascii=False)
    return bool(SELF_READER.search(blob))


def train_excluded(work_json: dict) -> bool:
    """True when a declared work must NOT enter train/val (fail-closed provenance gate):
    self-distilled (lector/ft*), missing reader provenance (e.g. scotus-academicus-x), or OCR-only without a VLM
    (e.g. lennerz-de-gratia-redemptoris, which drops bold-italics)."""
    reader = work_json.get("reader")
    if not reader:
        return True
    blob = reader if isinstance(reader, str) else json.dumps(reader, ensure_ascii=False)
    return bool(SELF_READER.search(blob) or OCR_ONLY_READER.search(blob))


def declared():
    """Works whose work.json declares the page-file contract (scriptorium skill schola-diplomatic-transcription):
    (work dir, its "page_files" entry, excluded_from_train)."""
    for wj in sorted(WORKS.glob("*/work.json")):
        data = json.loads(wj.read_text())
        pf = data.get("page_files") or {}
        if pf.get("contract") == "diplomatic-v1":
            yield wj.parent, pf, train_excluded(data)


def miscounted(raw, text):
    """The page's trailing comment declares note counts that its notes don't match: a dropped or merged note."""
    m = re.search(r"margins:\s*(\d+)", raw)
    f = re.search(r"footnotes:\s*(\d+)", raw)
    marg = text.count("^[⟦M⟧")
    return bool(m and int(m[1]) != marg or f and int(f[1]) != text.count("^[") - marg)


def _pdf(d):
    """A work's local source PDF, whose page n is page file pg-n (checked against scans for Álvarez and Franzelin
    De Deo uno, 2026-11-01): scriptorium deletes a work's page scans once its facsimile is uploaded."""
    j = json.loads((d / "work.json").read_text())
    src = j.get("source")
    rel = j.get("source_pdf") or (src.get("local_pdf") if isinstance(src, dict) else None)
    p = d / Path(rel).expanduser() if rel else None   # the Leonine volumes name ~/code/schola-leonine-src/…
    return p if p and p.exists() else None


def sources():
    """(work, stem, image source, page-file path). An image source is a path, ("pdf", path, page) or
    ("web", site slug, sha256)."""
    hand = {"franzelin-de-ecclesia-christi", "salmanticenses-t1", "leonine-summa-cajetan", "leonine-summa-t5-cajetan",
            "brizeno-tomus-alter", "banez-prima-pars", "torquemada-summa-de-ecclesia", "banez-disputatio-efficacia",
            "banez-replica-suarez", "alvarez-de-auxiliis", "lombard-sententiae-tom1-pars2"}   # mapped below
    for d, pf, excluded in declared():
        if d.name in hand or d.name in HOLD_DECLARED:
            continue
        if excluded:
            if d.name in TEST_STEMS:
                # Keep pinned scan-verified test pages only; never train/val on self-distilled/unverified works.
                SPLIT[d.name] = (pf.get("print", "old"), "test", pf.get("mode", "diplomatic"))
            else:
                continue
        else:
            SPLIT.setdefault(d.name, (pf.get("print", "old"), "train", pf.get("mode", "diplomatic")))
        pdf, up = _pdf(d), d / "facsimile-uploads.json"
        web = json.loads(up.read_text()) if d.name in WEB and up.exists() else {}
        for md in sorted((d / pf.get("dir", "diplomatic")).glob("pg-*.md")):
            jpg = d / pf.get("scans", "pages") / f"{md.stem}.jpg"
            if not jpg.exists() and pdf:
                jpg = ("pdf", pdf, int(md.stem[3:]))
            elif not jpg.exists() and f"{md.stem}.jpg" in web:
                jpg = ("web", WEB[d.name], web[f"{md.stem}.jpg"])
            yield d.name, md.stem, jpg, md
    golden = {w: _golden(w) for w in ("franzelin", "salmanticenses")}
    f = WORKS / "franzelin-de-ecclesia-christi"
    for md in sorted((f / "transcription").glob("pg-*.md")):
        if md.stem not in golden["franzelin"]:
            yield "franzelin", md.stem, ("pdf", f / "tmp/franzelin.pdf", int(md.stem[3:])), md
    s = WORKS / "salmanticenses-t1"
    for md in sorted((s / "transcription").glob("p[0-9]*.md")):
        n = int(md.stem[1:])
        if f"pg-{n:03d}" not in golden["salmanticenses"]:
            yield "salmanticenses", f"pg-{n:03d}", s / "pages" / f"pg-{n:03d}.jpg", md
    for work, d in [("leonine-t4", "leonine-summa-cajetan"), ("leonine-t5", "leonine-summa-t5-cajetan"),
                    ("brizeno", "brizeno-tomus-alter")]:
        for md in sorted((WORKS / d / "transcription").glob("pg-*.md")):
            yield work, md.stem, WORKS / d / "pages" / f"{md.stem}.jpg", md
    b = WORKS / "banez-prima-pars"
    for md in sorted((b / "transcription").glob("p[0-9]*.md")):
        yield "banez-1934", f"pg-{md.stem[1:]}", b / "pages" / f"pg-{md.stem[1:]}.jpg", md
    t = WORKS / "torquemada-summa-de-ecclesia"
    for md in sorted((t / "transcription").glob("pg-*.md")):
        n = int(md.stem[3:])
        yield "torquemada", md.stem, next(iter((t / "tmp/qa/img").glob(f"p{n:03d}-*.jpg")), None), md
    for d in ("banez-disputatio-efficacia", "banez-replica-suarez"):
        for md in sorted((WORKS / d / "transcription").glob("pg-*.md")):
            yield "banez-1968", md.stem, WORKS / d / "tmp/pages" / f"{md.stem}.jpg", md
    for d in ("billot-de-inspiratione", "billot-de-immutabilitate"):   # cloud pilots: work.json one level down
        scans = {p.stem: p for p in (WORKS / d).glob("**/tmp/scans/*/pg-*.jpg")}
        for md in sorted((WORKS / d / "cloud-pilot-current/diplomatic").glob("pg-*.md")):
            yield d, md.stem, scans.get(md.stem), md
    a = WORKS / "alvarez-de-auxiliis"
    for md in sorted((a / "diplomatic").glob("pg-*.md")):
        jpg = a / "pages" / f"{md.stem}.jpg"
        # no scan and no PDF left: build reuses the image an earlier build kept, in whatever split it then was
        yield "alvarez", md.stem, jpg if jpg.exists() or not _pdf(a) else ("pdf", _pdf(a), int(md.stem[3:])), md
    # Lombard: one page file per scanned spread
    lo = WORKS / "lombard-sententiae-tom1-pars2"
    for md in sorted((lo / "transcription").glob("pg-*.md")):
        yield "lombard", md.stem, lo / "runs/run-2026-09-27/images" / f"leaf-{md.stem[3:]}.jpg", md


def _image(src, maxside=MAXSIDE):
    if isinstance(src, tuple) and src[0] == "web":
        import subprocess
        f = ROOT / "cache" / "scans" / f"{src[2]}.webp"
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["curl", "-sfL", "--retry", "3", "-A", "lector", "-o", str(f),
                            f"https://media.scholathomistica.com/scans/{src[1]}/{src[2]}.webp"], check=True)
        src = f
    if isinstance(src, tuple):
        import pymupdf
        _, pdf, n = src
        page = pymupdf.open(pdf)[n - 1]
        s = maxside / max(page.rect.width, page.rect.height)
        pix = page.get_pixmap(matrix=pymupdf.Matrix(s, s), colorspace=pymupdf.csGRAY)
        return Image.frombytes("L", (pix.width, pix.height), pix.samples)
    im = Image.open(src).convert("L")
    s = maxside / max(im.size)
    return im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS) if s < 1 else im


def fix(text, work, stem):
    """A test page's gold as adjudicated on the scan (bench/): a page read again whole, else word corrections."""
    whole = ROOT / "bench" / "reread" / work / f"{stem}.md"
    if whole.exists():
        return whole.read_text()
    for line in (ROOT / "bench" / "corrections.tsv").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        w, s, before, after, _ = (line.split("\t") + [""] * 5)[:5]
        if w == work and s == stem:
            before, after = before.replace("\\n", "\n"), after.replace("\\n", "\n")
            assert text.count(before) == 1, f"correction no longer applies: {work} {stem} {before!r}"
            text = text.replace(before, after)
    return text.strip() + "\n"


def leaks(index, k=8, share=0.3):
    """Train/val pages whose text is largely a test page's (the same page in another work's folder, an edition
    built twice) -> [(train page, test page, share)]. Word 8-grams, folded."""
    from .score import fold
    def grams(r):
        w = re.findall(r"\w+", fold((OUT / r["split"] / r["work"] / f"{r['stem']}.md").read_text()).lower())
        return {" ".join(w[i:i + k]) for i in range(len(w) - k + 1)}
    owner, size = {}, {}
    for r in index:
        if r["split"] == "test":
            g = grams(r)
            size[(r["work"], r["stem"])] = len(g)
            for x in g:
                owner.setdefault(x, set()).add((r["work"], r["stem"]))
    found = []
    for r in index:
        if r["split"] == "test":
            continue
        g, hits = grams(r), {}
        for x in g:
            for t in owner.get(x, ()):
                hits[t] = hits.get(t, 0) + 1
        for t, n in hits.items():
            if n / max(1, min(len(g), size[t])) > share:
                found.append((f"{r['split']}/{r['work']}/{r['stem']}", "/".join(t), round(n / min(len(g), size[t]), 2)))
    return found


def _rows():
    """Every usable page of every work in SPLIT, with its train-only `drop` flag."""
    rows = []
    for work, stem, src, md in sources():
        if work not in SPLIT:
            continue
        if src is None or (not isinstance(src, tuple) and not Path(src).exists()):
            # scans deleted since: reuse an image from cache/pages-ft4 or an earlier data/pages build
            src = next(KEPT.glob(f"*/{work}/{stem}.jpg"), None) or next(OUT.glob(f"*/{work}/{stem}.jpg"), None)
            if src is None:
                continue
        raw = md.read_text()
        text = target(raw, work)
        if len(text) < 200:          # blank, plate, front matter
            continue
        if "⟪" in text:              # ⟪ST OMITTED⟫: printed text left out of the page file (Bañez 1934)
            continue
        # train-only drops; they don't move the test pages, which are picked over all rows as before
        drop = not restore(re.sub(r"<!--.*?-->", "", raw, flags=re.S))[1] or miscounted(raw, text) or (
            work == "torquemada" and "bold block" in raw) or (   # margin labels kept as body blocks, not notes
            stem in DEFECTS.get(work, {})) or bool(re.search(r"Editor[’']s note", text)) or (
            work == "salmanticenses" and bool(MARGINS_DROPPED.search(raw))) or stem in HELD.get(work, ())
        rows.append({"work": work, "stem": stem, "src": src, "text": text, "drop": drop})
    return rows


def pins(n=15, *works):
    """Propose test pages for works that have none pinned: n evenly spaced clean pages (not dropped, 800+ characters),
    to paste into TEST_STEMS before the work's first build (BENCHMARK.md rule 1). Several works named together
    (the tomes of one print) share the n."""
    by_work = {}
    for r in _rows():
        if not r["drop"] and len(r["text"]) >= 800 and (not works or r["work"] in works):
            by_work.setdefault(r["work"], []).append(r["stem"])
    groups = [[w for w in works if w in by_work]] if works else [[w] for w in by_work if w not in TEST_STEMS]
    for g in groups:
        pool = [(w, st) for w in g for st in by_work[w]]
        pick = [pool[round((k + .5) * len(pool) / int(n))] for k in range(min(int(n), len(pool)))]
        for w in g:
            print(f'    "{w}": _s({", ".join(str(int(st[3:])) for ww, st in pick if ww == w)}),   # of {len(by_work[w])}')


def build():
    rows = _rows()
    by_work = {}
    for r in rows:
        by_work.setdefault(r["work"], []).append(r)
    index = []
    for work, rs in by_work.items():
        era, split, mode = SPLIT[work]
        test = set()
        if work in TEST_STEMS:
            test = {i for i, r in enumerate(rs) if r["stem"] in TEST_STEMS[work]}
        elif split in ("test", "both"):   # evenly spaced through the volume
            test = {round(i * (len(rs) - 1) / (N_TEST - 1)) for i in range(min(N_TEST, len(rs)))}
        train = [i for i in range(len(rs)) if i not in test and not rs[i]["drop"]]
        if len(train) > (c := cap(work)):
            train = [train[round(k * (len(train) - 1) / (c - 1))] for k in range(c)]
        n_val = min(VAL_MAX, round(len(train) * VAL)) if split != "test" else 0
        val = {train[round((k + .5) * len(train) / n_val)] for k in range(n_val)}
        keep = set(train)
        for i, r in enumerate(rs):
            sp = "test" if i in test else "val" if i in val else "train"
            if split == "test" and sp != "test" or sp == "train" and i not in keep:
                continue
            d = OUT / sp / work
            d.mkdir(parents=True, exist_ok=True)
            img = d / f"{r['stem']}.jpg"
            if not img.exists():
                _image(r["src"], 2560 if work == "lombard" else MAXSIDE).save(img, quality=88)  # spreads
            (d / f"{r['stem']}.md").write_text(fix(r["text"], work, r["stem"]) if sp == "test" else r["text"])
            index.append({"work": work, "stem": r["stem"], "era": era, "split": sp, "mode": mode})
        n = lambda sp: sum(1 for x in index if x["work"] == work and x["split"] == sp)
        print(f"{work:15} {era:6} {mode:10} train {n('train')} val {n('val')} test {n('test')}"
              f" dropped {sum(r['drop'] for r in rs)}", flush=True)
    golden = [(GOLD / w, f"golden-{w}", "modern") for w in ("franzelin", "salmanticenses", "merkelbach", "contenson-1875")]
    golden += [(d, d.name, "old") for d in sorted(GOLD_OLD.iterdir()) if d.is_dir()]
    for src, name, era in golden:   # golden: test only (merkelbach and the golden-old works are unseen)
        d = OUT / "test" / name
        d.mkdir(parents=True, exist_ok=True)
        for md in sorted(src.glob("*.md")):
            img = next(p for p in src.glob(md.stem + ".*") if p.suffix != ".md")
            _image(img).save(d / f"{md.stem}.jpg", quality=88)
            (d / f"{md.stem}.md").write_text(target(md.read_text(), name))
            index.append({"work": name, "stem": md.stem, "era": era, "split": "test", "mode": "diplomatic"})
    # scriptorium's end-to-end benchmark gold (23 pages, each read against its scan): scored with every run, and a
    # run's reads of them (runs/<x>/e2e-<slice>/) are what `run_bench.py prepare-external` takes. HELD keeps them unseen.
    for sl in sorted(p for p in E2E.glob("*") if (p / "gold_diplomatic").is_dir()):
        name, d = f"e2e-{sl.name}", OUT / "test" / f"e2e-{sl.name}"
        d.mkdir(parents=True, exist_ok=True)
        for md in sorted((sl / "gold_diplomatic").glob("pg-*.md")):
            _image(sl / "fixture" / "pages" / f"{md.stem}.jpg").save(d / f"{md.stem}.jpg", quality=88)
            (d / f"{md.stem}.md").write_text(target(md.read_text(), "leonine-e2e" if "leonine" in name else name))
            index.append({"work": name, "stem": md.stem, "era": "modern" if sl.name[-4:] > "1800" else "old",
                          "split": "test", "mode": "diplomatic"})
    (OUT / "index.json").write_text(json.dumps(index, indent=0))
    # Remove stale .md files from retired works/stems so `lector score data/pages/test` scores only current index,
    # while keeping cached .jpg scans intact on disk (deleted scriptorium scans may still rely on them).
    keep_md = {OUT / r["split"] / r["work"] / f"{r['stem']}.md" for r in index}
    for sp in ("train", "val", "test"):
        sp_dir = OUT / sp
        if not sp_dir.exists():
            continue
        for md in sp_dir.rglob("*.md"):
            if md not in keep_md:
                md.unlink()
    print(f"{len(index)} pages -> {OUT}")
    bad = leaks(index)   # a trained page can never be a test page (BENCHMARK.md rule 1)
    assert not bad, f"train/val pages that are test pages, fix SPLIT or TEST_STEMS: {bad[:10]}"


def _spans(text):
    """Top-level `^[…]` notes -> [(start, end)]."""
    out, i = [], 0
    while (i := text.find("^[", i)) >= 0:
        depth, j = 1, i + 2
        while j < len(text) and depth:
            depth += {"[": 1, "]": -1}.get(text[j], 0)
            j += 1
        out.append((i, j))
        i = j
    return out


def _bounds(W, lines):
    """The body's outer edges, from the median start of left-half lines and median end of right-half lines -> (left,
    right): a word ending before `left` or starting after `right` is in the margin."""
    xs0 = sorted(l["box"][0] for l in lines if l["box"][2] - l["box"][0] > 0.2 * W and l["box"][0] < W / 2)
    xs1 = sorted(l["box"][2] for l in lines if l["box"][2] - l["box"][0] > 0.2 * W and l["box"][2] > W / 2)
    return (xs0[len(xs0) // 2] if xs0 else 0) + 0.004 * W, (xs1[len(xs1) // 2] if xs1 else W) - 0.004 * W


def reanchor(text, W, lines):
    """Old print: each marginal note moves to the end of the printed body line beside the note's first line, found
    with Vision word boxes, so the target puts the note where the reader's eyes are (JOURNAL: ft3 and ft4 lose their
    place on Álvarez columns, whose notes sit a median 5 lines from where they are printed). Vision merges a margin
    note into the body line beside it, so words outside the body's edges are margin words. A note whose margin
    words or body line can't be matched stays where the page file put it. -> (text, moved, notes)."""
    from rapidfuzz import fuzz
    from .audit import flat, norm
    sp = _spans(text)
    marg = [(a, b) for a, b in sp if text.startswith("^[⟦M⟧", a)]
    if not marg:
        return text, 0, 0
    body, notes, last = "", [], 0   # body: text without marginal notes; notes: (note, position in body)
    for a, b in marg:
        body += text[last:a]
        notes.append((text[a:b], len(body)))
        last = b
    body += text[last:]
    inside = _spans(body)   # footnotes left in the body: their words are not line text
    toks = [(norm(m[0]), m.end()) for m in re.finditer(r"[^\s^\[\]]+", body)
            if norm(m[0]) and not any(a <= m.start() < b for a, b in inside)]
    keys = [t[0] for t in toks]
    left, right = _bounds(W, lines)
    frags = []   # (margin text, y0, y1, body words of the same line, or None for a line all in the margin)
    for l in lines:
        ws, bs = l["text"].split(), l.get("words") or []
        if len(ws) != len(bs) or None in bs:
            continue
        out = [w for w, b in zip(ws, bs) if b[2] < left or b[0] > right]
        if out:
            inb = [w for w, b in zip(ws, bs) if not (b[2] < left or b[0] > right)]
            frags.append((" ".join(out), l["box"][1], l["box"][3], inb or None))
    frags.sort(key=lambda f: f[1])
    wide = [l for l in lines if l["box"][2] - l["box"][0] > 0.2 * W]
    used, out = set(), []
    for n, pos in notes:
        c, new = flat(re.sub(r"⟦\w+⟧", "", n[2:-1])), None
        free = [i for i, f in enumerate(frags) if i not in used and len(flat(f[0])) >= 3 and len(c) >= 4]
        # the note's first line: the topmost fragment that reads like the note's opening, else like any part of it
        cand = [i for i in free if fuzz.ratio(flat(frags[i][0]), c[:len(flat(frags[i][0]))]) >= 70] or [
            i for i in free if fuzz.partial_ratio(flat(frags[i][0]), c) >= 80]
        if cand:
            i = cand[0]
            used.add(i)
            _, y0, y1, ws = frags[i]
            if ws is None:   # the note line stood alone: the body line beside it
                beside = [l for l in wide if abs((l["box"][1] + l["box"][3]) / 2 - (y0 + y1) / 2) < 0.6 * (y1 - y0)]
                ws = min(beside, key=lambda l: abs(l["box"][1] - y0))["text"].split() if beside else []
            hyphen = bool(ws) and ws[-1][-1] in "-¬="
            lk = "".join(k for k in map(norm, ws[:-1] if hyphen else ws) if k)[-24:]
            near = [j for j in range(len(keys)) if abs(toks[j][1] - pos) < 2500]   # within half a page of the old anchor
            if len(lk) >= 8 and near:
                def tail(j):   # the target's words ending at token j, joined like lk
                    s, k = "", j
                    while k >= 0 and len(s) < len(lk):
                        s, k = keys[k] + s, k - 1
                    return s[-len(lk):]
                sc = sorted(((fuzz.ratio(tail(j), lk), j) for j in near), reverse=True)
                rival = max((v for v, j in sc[1:] if abs(j - sc[0][1]) > 2), default=0)
                if sc[0][0] >= 80 and sc[0][0] - rival >= 8:
                    j = sc[0][1] + hyphen
                    if j < len(toks):
                        new = toks[j][1]
        out.append((n, pos if new is None else new, new is not None and new != pos))
    order = sorted(range(len(out)), key=lambda k: (out[k][1], k), reverse=True)   # same-position notes keep their order
    for k in order:
        body = body[:out[k][1]] + out[k][0] + body[out[k][1]:]
    return body, sum(x[2] for x in out), len(out)


def reanchor_all():
    """Rewrite the built train/val targets of old-print works by `reanchor` (needs `lector.audit ocr` first)."""
    from .audit import CACHE
    ix = json.loads((OUT / "index.json").read_text())
    stats = {}
    for r in ix:
        if r["split"] == "test" or r["era"] != "old":
            continue
        md, c = OUT / r["split"] / r["work"] / f"{r['stem']}.md", CACHE / r["work"] / f"{r['stem']}.json"
        text = md.read_text()
        if "⟦M⟧" not in text or not c.exists():
            continue
        d = json.loads(c.read_text())
        text, moved, n = reanchor(text, d["W"], d["lines"])
        md.write_text(text)
        st = stats.setdefault(r["work"], [0, 0, 0])
        st[0], st[1], st[2] = st[0] + moved, st[1] + n, st[2] + 1
    for w, (moved, n, pages) in stats.items():
        print(f"{w:30} {pages} pages: {moved}/{n} marginal notes moved")


if __name__ == "__main__":
    {"build": build, "reanchor": reanchor_all, "pins": pins}[sys.argv[1]](*sys.argv[2:])
