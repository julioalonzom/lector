"""f or long s (ſ)? A small CNN that reads one glyph, cut from the scan, and says which letter is printed.

For the pairs no lexicon settles (fit/ſit, fine/ſine, forte/ſorte, differt/diſſert): the page file gives
the word, Apple Vision gives its box, the model looks at the glyph. It never sees the transcription's
letter, so its verdict is independent of the reader that wrote the page file.

  uv run python -m lector.fs build                 # glyph crops from train/val/test pages -> cache/fs/*.npz
  uv run python -m lector.fs train                 # -> models/fs.npz (about 9 min on the M1, beside other work)
  uv run python -m lector.fs train clean           # again, without the labels the first model is sure are wrong
  uv run python -m lector.fs test                  # accuracy on val and on the test works (never trained on)
  uv run python -m lector.fs check PAGES_DIR MD_DIR [--words fit,sit] [--stems pg-106,pg-173] > sites.tsv
        # every f/ſ in the page files, with p(ſ) from the scan; `flag` marks the ones the model reads otherwise

`check` reads `MD_DIR/<stem>.md` against `PAGES_DIR/<stem>.jpg` and writes nothing but the OCR cache
(cache/fs/ocr). A site Vision cannot find, on the page or on enlarged bands of it, is reported as `unlocated`.
"""
import difflib
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image

from . import ROOT
from .adjudicate import toks
from .audit import norm

PAGES = ROOT / "data" / "pages"
CACHE = ROOT / "cache" / "fs"
MODEL = ROOT / "models" / "fs.npz"
S, IN = 48, 40          # stored crop side; the model reads the centre IN x IN (training jitters inside S)
SIDE = 1.44             # stored crop side, in word-box heights
NARROW, WIDE = set("iljtfſrI.,:;'!()[]1"), set("mwMWæœÆŒ")


def xfrac(tok, k):
    """Where the centre of character k sits along the word box, 0..1, from rough letter widths."""
    w = [0 if unicodedata.combining(c) else .55 if c in NARROW else 1.5 if c in WIDE else 1.25 if c.isupper() else 1
         for c in tok]
    return (sum(w[:k]) + w[k] / 2) / sum(w)


def ocr_lines(d):
    """Cached Vision OCR (either cache layout) -> lines of [(token, box)]."""
    out = []
    for l in d["lines"]:
        ts = [t for t in l["text"].split(" ") if t]
        out.append([(t, b) for t, b in zip(ts, (w[1] if isinstance(w[0], str) else w for w in l["words"])) if b])
    return out


def words(md, lines, strict=False):
    """Every word of the page file that Vision located: (token index, token, the box's text, the token's
    offset in it, word box). The box's text is the token itself unless Vision ran several words together.
    Vision's lines come in no reading order (columns interleave) and misread old print, so each line is
    placed in the page file by fuzzy match, then paired word by word there. A word counts as located when
    Vision read it the same up to f/ſ/s (it reads most ſ as f), or nearly so in a one-for-one run. `strict`
    (training data) leaves out the words placed only by their neighbours: about one in twenty, and many of
    them the wrong word or the wrong spot in it."""
    from rapidfuzz import fuzz
    gold = toks(md)
    vk = lambda t: norm(t).replace("l", "s").replace("si", "h")     # noqa: E731  Vision reads ſ as l and fi/ſi as h: "lit", "ht"
    gk = [vk(t) for t in gold]
    text, starts, used = " ".join(gk), np.cumsum([0] + [len(k) + 1 for k in gk]), set()
    for line in lines:
        lk = [vk(t) for t, _ in line]
        q = " ".join(lk)
        al = fuzz.partial_ratio_alignment(q, text) if 8 <= len(q) <= len(text) else None
        if not al or al.score < 70:     # too short or too garbled to say where this line is
            continue
        lo = max(0, int(np.searchsorted(starts, al.dest_start, "right")) - 2)
        hi = min(len(gk), int(np.searchsorted(starts, al.dest_end)) + 1)
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, gk[lo:hi], lk, autojunk=False).get_opcodes():
            gi, vj = range(lo + i1, lo + i2), range(j1, j2)
            if op == "equal" or op == "replace" and len(gi) == len(vj):
                # one or two misread words between matched ones are still those words (Vision reads fi as h: "ht")
                pairs = [(i, gold[i], 0, line[j][1]) for i, j in zip(gi, vj)
                         if op == "equal" or len(gi) <= 2 and not strict or fuzz.ratio(gk[i], lk[j]) >= 80]
            elif not strict and op == "replace" and len(vj) == 1 and fuzz.ratio("".join(gk[i] for i in gi), lk[j1]) >= 80:
                joined, pairs, off = "".join(gold[i] for i in gi), [], 0      # Vision ran words together: "modo,fit"
                for i in gi:
                    pairs.append((i, joined, off, line[j1][1]))
                    off += len(gold[i])
            else:
                continue
            for i, geom, off, box in pairs:
                if i not in used:
                    used.add(i)
                    yield i, gold[i], geom, off, box


def sites(md, lines, strict=False):
    """Every f or ſ of the located words: (token index, token, char index, word box, where along the box
    the letter sits)."""
    for i, tok, geom, off, box in words(md, lines, strict):
        yield from ((i, tok, k, box, xfrac(geom, off + k)) for k, c in enumerate(tok) if c in "fſ")


def offsets(md):
    """For each token of toks(md), the offset in `md` of each of its characters (None where it has none:
    punctuation). `md` must be NFC. Letters come in the same order in both, so the n-th run of letters in the
    tokens is the n-th in the file (comments and editor's notes aside: toks drops them); a run the file
    lacks, where canon rewrote the text, gets no offset."""
    raw = re.sub(r"<!--.*?-->|\^\[[^\]]*?(?:[Ee]ditor|the print (?:reads|sets|has))[^\]]*\]|⟦\w+(?:-\w+)?⟧",
                 lambda m: " " * len(m.group()), md, flags=re.S)
    runs = [(m.start(), m.group()) for m in re.finditer(r"[^\W\d_]+", raw)]
    out, n = [], 0
    for t in toks(md):
        offs = [None] * len(t)
        for m in re.finditer(r"[^\W\d_]+", t):
            j = next((j for j in range(n, min(n + 12, len(runs))) if runs[j][1] == m.group()), None)
            if j is None:       # canon rewrote this stretch (quotes, a split heading): no offset for it
                continue
            offs[m.start():m.end()] = range(runs[j][0], runs[j][0] + len(m.group()))
            n = j + 1
        out.append(offs)
    return out


def crop(im, box, fx):
    x0, y0, x1, y1 = box
    h = y1 - y0
    cx, cy, r = x0 + fx * (x1 - x0), (y0 + y1) / 2, SIDE * h / 2
    box = (cx - r, cy - r, cx + r, cy + r)
    if box[0] < 0 or box[1] < 0 or box[2] > im.width or box[3] > im.height:     # at the page edge: pad with white
        return np.asarray(im.transform((S, S), Image.EXTENT, box, Image.BILINEAR, fillcolor=255))
    return np.asarray(im.resize((S, S), Image.BILINEAR, box=box))


def build():
    """All f, and as many ſ, per page. Test works go to their own file and are never trained on."""
    ix = json.loads((PAGES / "index.json").read_text())
    rng = random.Random(0)
    out = {}
    for n, r in enumerate(x for x in ix if x["era"] == "old"):
        base = PAGES / r["split"] / r["work"] / r["stem"]
        c = next((p for p in (ROOT / "cache" / d / r["work"] / f"{r['stem']}.json" for d in ("ocr-audit", "ocr-test"))
                  if p.exists() and '"words"' in p.read_text()), None)
        if not c or not base.with_suffix(".md").exists():
            continue
        ss = list(sites(base.with_suffix(".md").read_text(), ocr_lines(json.loads(c.read_text())), strict=True))
        f = [s for s in ss if s[1][s[2]] == "f"]
        s_ = [s for s in ss if s[1][s[2]] == "ſ"]
        if r["split"] != "test":
            s_ = rng.sample(s_, min(len(s_), len(f)))
        im = Image.open(base.with_suffix(".jpg")).convert("L")
        X, y, meta = out.setdefault(r["split"], ([], [], []))
        for i, tok, k, box, fx in f + s_:
            X.append(crop(im, box, fx)); y.append(tok[k] == "ſ"); meta.append(f"{r['work']}/{r['stem']}\t{i}\t{tok}\t{k}")
        if n % 200 == 0:
            print(n, r["work"], r["stem"], {k: len(v[1]) for k, v in out.items()}, flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    for split, (X, y, meta) in out.items():
        np.savez_compressed(CACHE / f"{split}.npz", X=np.stack(X), y=np.array(y), meta=np.array(meta))
        print(split, len(y), "ſ share", round(float(np.mean(y)), 3))


# --- model (MLX) ---

def net():
    import mlx.nn as nn

    def block(i, o):
        return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm(o), nn.ReLU(), nn.MaxPool2d(2)]
    return nn.Sequential(*block(1, 32), *block(32, 64), *block(64, 128), nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm(128), nn.ReLU(),
                         nn.AvgPool2d(5), nn.Dropout(0.2), lambda x: x.reshape(x.shape[0], -1), nn.Linear(128, 2))


def prep(X, off=None):
    """uint8 (n, S, S) -> float (n, IN, IN, 1): crop (centre, or per-sample offsets), then standardize each crop."""
    n, m = len(X), (S - IN) // 2
    if off is None:
        X = X[:, m:m + IN, m:m + IN]
    else:
        idx = np.arange(IN)
        X = X[np.arange(n)[:, None, None], (off[:, 0, None] + idx)[:, :, None], (off[:, 1, None] + idx)[:, None, :]]
    X = X.astype(np.float32)
    X = (X - X.mean((1, 2), keepdims=True)) / (X.std((1, 2), keepdims=True) + 1e-3)
    return X[..., None]


def load_model():
    import mlx.core as mx
    m = net()
    m.load_weights(str(MODEL))
    m.eval()
    mx.eval(m.parameters())
    return m


def predict(m, X, bs=1024):
    """p(ſ) for each stored crop."""
    import mlx.core as mx
    out = [np.array(mx.softmax(m(mx.array(prep(X[i:i + bs]))), -1)[:, 1]) for i in range(0, len(X), bs)]
    return np.concatenate(out) if out else np.zeros(0)


def train(clean=False, epochs=6, bs=256, lr=1e-3):      # 2e-3 without warm-up collapses to a constant answer
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    d, v = np.load(CACHE / "train.npz"), np.load(CACHE / "val.npz")
    X, y = d["X"], d["y"].astype(np.int32)
    if clean:       # second pass: leave out the labels the first model is sure are wrong (ſit written for a printed fit)
        keep = np.abs(predict(load_model(), X) - y) < .95
        from collections import Counter
        print(f"dropped {int((~keep).sum())} of {len(y)} labels; most often:",
              Counter(norm(x.split("\t")[2]) + (" as ſ" if l else " as f") for x, l in zip(d["meta"][~keep], y[~keep])).most_common(12))
        X, y = X[keep], y[keep]
    m = net()
    steps = epochs * (len(X) // bs)
    opt = optim.AdamW(learning_rate=optim.join_schedules(
        [optim.linear_schedule(lr / 20, lr, 200), optim.cosine_decay(lr, steps - 200)], [200]), weight_decay=1e-4)
    step = nn.value_and_grad(m, lambda xb, yb: nn.losses.cross_entropy(m(xb), yb, reduction="mean"))
    rng = np.random.default_rng(0)
    for ep in range(epochs):
        m.train()
        tot, perm = 0, rng.permutation(len(X))
        for i in range(0, len(perm) - bs + 1, bs):
            b = perm[i:i + bs]
            loss, g = step(mx.array(prep(X[b], rng.integers(0, S - IN + 1, (bs, 2)))), mx.array(y[b]))
            opt.update(m, g)
            mx.eval(m.parameters(), opt.state)
            tot += loss.item()
        m.eval()
        acc = float(((predict(m, v["X"]) > .5) == v["y"]).mean())
        print(f"epoch {ep + 1}: loss {tot / (len(X) // bs):.4f}  val acc {acc:.4f}", flush=True)
    MODEL.parent.mkdir(exist_ok=True)
    m.save_weights(str(MODEL))


def report(name, p, y, meta, show=0):
    pred = p > .5
    f, s = ~y, y
    print(f"{name}: n {len(y)}  acc {(pred == y).mean():.4f}  f read as ſ {int((pred & f).sum())}/{int(f.sum())}"
          f"  ſ read as f {int((~pred & s).sum())}/{int(s.sum())}")
    for i in np.argsort(-np.abs(p - y))[:show]:
        print(f"   {meta[i]}\tp(ſ)={p[i]:.3f}")


def test(show=0):
    m = load_model()
    for split in ("val", "test"):
        d = np.load(CACHE / f"{split}.npz")
        p, y, meta = predict(m, d["X"]), d["y"], d["meta"]
        report(split, p, y, meta, show)
        works = np.array([x.split("/")[0] for x in meta])
        for w in sorted(set(works)):
            report(f"  {w}", p[works == w], y[works == w], meta[works == w])


# --- use on a work ---

def page_ocr(img):
    from .ocr import ocr
    c = CACHE / "ocr" / f"{img.parent.parent.name}-{img.parent.name}" / f"{img.stem}.json"    # <work>-pages, test-<work>
    if not c.exists():
        W, H, lines = ocr(img)
        c.parent.mkdir(parents=True, exist_ok=True)
        c.write_text(json.dumps({"W": W, "H": H, "lines": [
            {"text": l["text"], "box": l["box"], "words": [[w["text"], w["box"]] for w in l["words"]]} for l in lines]}))
    return ocr_lines(json.loads(c.read_text()))


def bands(img, n, scale, ov=90):
    """Vision again, on `n` overlapping horizontal bands of the page enlarged `scale` times: it finds words the
    whole-page pass misread or skipped (on the old-print test pages 8% more of the f/ſ letters, read 97% right
    against 98.7% on the first pass). Boxes come back in page pixels."""
    from .ocr import ocr
    c = CACHE / "ocr" / f"{img.parent.parent.name}-{img.parent.name}" / f"{img.stem}.b{n}x{scale}.json"
    if not c.exists():
        im, out = Image.open(img).convert("L"), []
        for b in range(n):
            y0, y1 = max(0, int(b * im.height / n - ov)), min(im.height, int((b + 1) * im.height / n + ov))
            ls = ocr(im.crop((0, y0, im.width, y1)).resize((im.width * scale, (y1 - y0) * scale), Image.LANCZOS))[2]
            out += [[(w["text"], [w["box"][0] / scale, w["box"][1] / scale + y0, w["box"][2] / scale, w["box"][3] / scale + y0])
                     for w in l["words"] if w["box"]] for l in ls]
        c.parent.mkdir(parents=True, exist_ok=True)
        c.write_text(json.dumps(out))
    return json.loads(c.read_text())


def check(pages_dir, md_dir, words=None, stems=None):
    """TSV on stdout: page, token index, occurrence of the token on its page, token, char index, as written,
    p(ſ), x y w h of the word box, verdict (ok / flag / unsure / unlocated), offset of the letter in the
    page file (NFC), so that whoever owns the file can change that one character."""
    m = load_model()
    print("page\ttoken_index\toccurrence\ttoken\tchar\twritten\tp_long_s\tx\ty\tw\th\tverdict\toffset")
    for md in sorted(Path(md_dir).glob("*.md")):
        img = Path(pages_dir) / f"{md.stem}.jpg"
        if stems and md.stem not in stems or not img.exists():
            continue
        text = unicodedata.normalize("NFC", md.read_text())
        offs = offsets(text)
        want = lambda t: not words or norm(t) in words     # noqa: E731  (norm folds f/ſ to s: "fit" selects ſit too)
        gold, seen, found = toks(text), {}, {}
        n = sum(c in "fſ" for t in gold if want(t) for c in t)
        for ocr_pass in (lambda: page_ocr(img), lambda: bands(img, 3, 2), lambda: bands(img, 5, 3)):
            if len(found) < n:      # the enlarged bands only where the page pass left a letter unlocated
                for i, tok, k, box, fx in sites(text, ocr_pass()):
                    if want(tok):
                        found.setdefault((i, k), (box, fx))
        im = Image.open(img).convert("L")
        keys = list(found)
        p = dict(zip(keys, predict(m, np.stack([crop(im, *found[key]) for key in keys])))) if keys else {}
        for i, tok in enumerate(gold):
            seen[tok] = occ = seen.get(tok, 0) + 1
            for k, c in enumerate(tok):
                if c not in "fſ" or not want(tok):
                    continue
                if (i, k) not in p:
                    print(f"{md.stem}\t{i}\t{occ}\t{tok}\t{k}\t{c}\t\t\t\t\t\tunlocated\t{offs[i][k]}")
                    continue
                x0, y0, x1, y1 = found[i, k][0]
                ps = float(p[i, k])
                v = "unsure" if .1 < ps < .9 else "ok" if (ps > .5) == (c == "ſ") else "flag"
                print(f"{md.stem}\t{i}\t{occ}\t{tok}\t{k}\t{c}\t{ps:.3f}\t{x0:.0f}\t{y0:.0f}\t{x1 - x0:.0f}\t{y1 - y0:.0f}\t{v}\t{offs[i][k]}")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    opt = {a: args[args.index(a) + 1].split(",") for a in ("--words", "--stems") if a in args}
    if cmd == "check":
        check(args[0], args[1], {norm(w) for w in opt.get("--words", [])}, opt.get("--stems"))
    else:
        {"build": build, "train": lambda: train("clean" in args), "test": lambda: test(int(args[0]) if args else 0)}[cmd]()
