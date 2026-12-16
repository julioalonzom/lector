"""Check test-page gold against the scan (BENCHMARK.md rule 3). Corrections go to bench/corrections.tsv, whole
re-read pages to bench/reread/; pages.build applies them.

  uv run python -m lector.adjudicate vision work[:pg-1,pg-2] ...    # Vision OCR -> cache/ocr-test; missing lines
  uv run python -m lector.adjudicate flags work[:stems] ... [--runs runs/ft2-v0 runs/ft4-v0]
        # gold words two witnesses agree against -> cache/adjudicate/flags.json, list.txt, sheet-NN.jpg
  uv run python -m lector.adjudicate zoom out.jpg work/stem:"words on the line" ...   # 2x crops of lines

A witness is a run of predictions or Vision. The model that drafted a work's gold still counts: its agreement
with the gold proves nothing, but its disagreement is evidence. Dropping ft4 cut the flags on Hurtado p. 64,
whose ft4-drafted gold had 16 errors among 18 flags, from 18 to 6.
"""
import difflib
import json
import re
import sys
from pathlib import Path

from . import ROOT
from .score import canon, fold

TEST = ROOT / "data" / "pages" / "test"
OCR = ROOT / "cache" / "ocr-test"
OUT = ROOT / "cache" / "adjudicate"
FONT = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"


def targets(args):
    for a in args:
        work, _, stems = a.partition(":")
        for g in sorted((TEST / work).glob("*.md")):
            if not stems or g.stem in stems.split(","):
                yield work, g


def vision(args):
    from .audit import check
    from .ocr import ocr
    for work, g in targets(args):
        c = OCR / work / f"{g.stem}.json"
        if not c.exists():
            W, H, lines = ocr(g.with_suffix(".jpg"))
            c.parent.mkdir(parents=True, exist_ok=True)
            c.write_text(json.dumps({"W": W, "H": H, "lines": [
                {"text": l["text"], "box": l["box"], "words": [[w["text"], w["box"]] for w in l["words"]]}
                for l in lines]}))
        d = json.loads(c.read_text())
        lines = [{**l, "words": [w[1] for w in l["words"]]} for l in d["lines"]]
        runs, recall = check(g.read_text(), d["W"], d["H"], lines)
        if runs or recall < 0.9:
            print(f"{work}/{g.stem}: recall {recall:.2f}, missing runs {runs}")


def toks(md):
    md = re.sub(r"⟦\w+(?:-\w+)?⟧", " ", canon(md))
    return [t for t in re.split(r"\s+", md.replace("*", "").replace("^[", " ").replace("]", " ")) if t]


def key(t):
    return re.sub(r"[^\w]", "", fold(t).lower()).replace("v", "u").replace("j", "i")


def align(a, b):
    """index in a -> index in b, over matching or same-length replaced runs."""
    m = {}
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, [key(t) for t in a], [key(t) for t in b],
                                                      autojunk=False).get_opcodes():
        if op == "equal" or (op == "replace" and i2 - i1 == j2 - j1):
            m.update({i1 + k: j1 + k for k in range(i2 - i1)})
    return m


def flags(args):
    from rapidfuzz import fuzz
    runs = args[args.index("--runs") + 1:] if "--runs" in args else ["runs/ft2-v0", "runs/ft4-v0"]
    args = args[:args.index("--runs")] if "--runs" in args else args
    strip = lambda s: s.strip(".,;:!?()«»")
    expanded = re.compile(r"[ãẽĩõũ]|q\.$")
    found = []
    for work, g in targets(args):
        G = toks(g.read_text())
        oc = json.loads((OCR / work / f"{g.stem}.json").read_text())
        V = [w for l in oc["lines"] for w in l["words"] if w[1]]
        jv = align(G, [w[0] for w in V])
        reads = []
        for r in runs:
            p = ROOT / r / work / g.name
            if p.exists():
                R = toks(p.read_text())
                reads.append({i: R[j] for i, j in align(G, R).items()})
        for i, gw in enumerate(G):
            alts = [m[i] for m in reads if i in m]
            vw = V[jv[i]][0] if i in jv else None
            a = alts[0] if alts else None
            if not a or key(a) == key(gw):   # spelling or diacritics only: witnesses normalizing
                continue
            if expanded.search(gw) and not expanded.search(a):   # witnesses expanding an abbreviation
                continue
            two_runs = len(alts) > 1 and strip(alts[0]) == strip(alts[1]) != strip(gw)
            run_and_vision = vw is not None and key(a) == key(vw) != key(gw) and strip(a) != strip(gw)
            if two_runs or run_and_vision:
                box = next((V[jv[k]][1] for k in (i, i - 1, i + 1) if k in jv), None)
                if box is None:   # the word in the Vision line that best matches the context
                    ctx = " ".join(G[max(0, i - 3):i + 4])
                    best = max(oc["lines"], key=lambda l: fuzz.partial_ratio(ctx, l["text"]) if l["words"] else -1)
                    box = max(best["words"], key=lambda w: fuzz.ratio(w[0], gw))[1] if best["words"] else None
                found.append({"work": work, "stem": g.stem, "gold": gw, "alt": " | ".join(dict.fromkeys(alts)),
                              "ctx": " ".join(G[max(0, i - 4):i + 5]), "box": box})
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("sheet-*.jpg"):
        old.unlink()
    (OUT / "flags.json").write_text(json.dumps(found, ensure_ascii=False, indent=0))
    (OUT / "list.txt").write_text("".join(f"{k} {f['work']} {f['stem']} {f['gold']!r} -> {f['alt']!r} | {f['ctx']}\n"
                                          for k, f in enumerate(found)))
    sheets(found)
    print(f"{len(found)} flags -> {OUT} (list.txt, sheet-NN.jpg, 6 a sheet)")


def sheets(found, per=6, pad=(300, 45)):
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(FONT, 18)
    crops = []
    for k, f in enumerate(found):
        img = Image.open(TEST / f["work"] / f"{f['stem']}.jpg").convert("RGB")
        if f["box"]:
            x0, y0, x1, y1 = f["box"]
            ox, oy = max(0, x0 - pad[0]), max(0, y0 - pad[1])
            c = img.crop((ox, oy, min(img.width, x1 + pad[0]), min(img.height, y1 + pad[1])))
            c = c.resize((c.width * 3 // 2, c.height * 3 // 2))
            ImageDraw.Draw(c).rectangle([((x0 - ox) * 1.5 - 3, (y0 - oy) * 1.5 - 3),
                                         ((x1 - ox) * 1.5 + 3, (y1 - oy) * 1.5 + 3)], outline="red")
        else:
            c = Image.new("RGB", (400, 60), "white")
        lab = Image.new("RGB", (max(c.width, 700), c.height + 44), "white")
        lab.paste(c, (0, 44))
        d = ImageDraw.Draw(lab)
        d.text((4, 2), f"#{k} {f['work'][:12]} {f['stem']}  GOLD: {f['gold']}", fill="black", font=font)
        d.text((4, 22), f"WITNESSES: {f['alt']}", fill="red", font=font)
        crops.append(lab)
    for s in range(0, len(crops), per):
        group = crops[s:s + per]
        sheet = Image.new("RGB", (max(c.width for c in group), sum(c.height for c in group)), "white")
        y = 0
        for c in group:
            sheet.paste(c, (0, y))
            y += c.height
        sheet.save(OUT / f"sheet-{s // per:02d}.jpg", quality=85)


def zoom(args):
    """zoom out.jpg work/stem:query ...: the scan around the Vision line best matching each query, 2x."""
    from PIL import Image, ImageDraw, ImageFont
    from rapidfuzz import fuzz
    font = ImageFont.truetype(FONT, 20)
    crops = []
    for a in args[1:]:
        ws, q = a.split(":", 1)
        img = Image.open(TEST / f"{ws}.jpg").convert("RGB")
        oc = json.loads((OCR / f"{ws}.json").read_text())
        x0, y0, x1, y1 = max(oc["lines"], key=lambda l: fuzz.partial_ratio(q, l["text"]))["box"]
        c = img.crop((max(0, x0 - 40), max(0, y0 - 40), min(img.width, x1 + 40), min(img.height, y1 + 40)))
        c = c.resize((c.width * 2, c.height * 2))
        lab = Image.new("RGB", (max(c.width, 600), c.height + 28), "white")
        lab.paste(c, (0, 28))
        ImageDraw.Draw(lab).text((4, 2), a, fill="red", font=font)
        crops.append(lab)
    sheet = Image.new("RGB", (max(c.width for c in crops), sum(c.height for c in crops)), "white")
    y = 0
    for c in crops:
        sheet.paste(c, (0, y))
        y += c.height
    sheet.save(args[0], quality=88)


if __name__ == "__main__":
    {"vision": vision, "flags": flags, "zoom": zoom}[sys.argv[1]](sys.argv[2:])
