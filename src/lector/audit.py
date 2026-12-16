"""Audit training targets against an independent witness: Apple Vision OCR of the same scan.

Two failures no grep finds:
- **text missing from the target** (a dropped column top, a skipped paragraph): runs of OCR lines
  whose words are absent from the target. A model trained on such pages learns to skip.
- **the wrong page file** (an off-by-one pairing): most target words absent from the OCR.

  uv run python -m lector.audit ocr [work ...]     # Vision OCR of train/val pages, cached
  uv run python -m lector.audit report [work ...]  # pages with missing runs or poor recall -> cache/audit.json
"""
import json
import os
import re
import sys
import unicodedata

from . import ROOT

PAGES = ROOT / "data" / "pages"
CACHE = ROOT / "cache" / "ocr-audit"


def norm(w):
    w = unicodedata.normalize("NFD", w.lower().replace("ſ", "s").replace("æ", "ae").replace("œ", "oe"))
    w = "".join(c for c in w if c.isalpha() and not unicodedata.combining(c))
    return w.replace("j", "i").replace("v", "u").replace("f", "s")   # Vision reads long s as f


def words(text, n=4):
    return [w for w in map(norm, re.split(r"[\s\-—]+", text)) if len(w) >= n]


def rows(works):
    ix = json.loads((PAGES / "index.json").read_text())
    return [r for r in ix if r["split"] in ("train", "val") and (not works or r["work"] in works)]


def ocr_all(works):
    from .ocr import ocr
    def stale(r):   # old print needs word boxes, to tell marginal notes from body (pages.reanchor)
        c = CACHE / r["work"] / f"{r['stem']}.json"
        return not c.exists() or r["era"] == "old" and '"words"' not in c.read_text()
    todo = [r for r in rows(works)[::int(os.environ.get("AUDIT_EVERY", 1))] if stale(r)]   # a sample finds a work-wide omission
    for i, r in enumerate(todo):
        img = PAGES / r["split"] / r["work"] / f"{r['stem']}.jpg"
        W, H, lines = ocr(img)
        out = CACHE / r["work"] / f"{r['stem']}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"W": W, "H": H, "lines": [
            {"text": l["text"], "box": l["box"], "words": [w["box"] for w in l["words"]]} for l in lines]}))
        if i % 50 == 0:
            print(f"{i}/{len(todo)} {r['work']}/{r['stem']}", flush=True)


def flat(text):
    return "".join(words(text, 1))


def check(target, W, H, lines):
    """(missing runs, recall of target words in the OCR). A run is >= 3 consecutive OCR lines of one column
    (top to bottom) that match nowhere in the target, even fuzzily (Vision garbles old italic)."""
    from rapidfuzz import fuzz
    t = flat(target)
    oset = {w for l in lines for w in words(l["text"])}
    tw = words(target)
    recall = sum(w in oset for w in tw) / max(1, len(tw))
    cols = {}
    for l in lines:
        f = flat(l["text"])
        if len(f) < 15 or "digitizedby" in f:
            continue
        x0, y0, x1, y1 = l["box"]
        cols.setdefault(int(((x0 + x1) / 2) / W * 2), []).append((l, fuzz.partial_ratio(f, t) < 65))
    runs = []
    for c, ls in sorted(cols.items()):
        ls.sort(key=lambda x: x[0]["box"][1])
        cur = []
        for l, miss in ls + [(None, False)]:
            if miss:
                cur.append(l)
                continue
            if len(cur) >= 3:
                runs.append(cur)
            cur = []
    return [{"col": int(r[0]["box"][0] / W * 2), "y": round(r[0]["box"][1] / H, 2), "n": len(r),
             "text": " / ".join(l["text"] for l in r)[:300]} for r in runs], recall


def report(works):
    out = []
    for r in rows(works):
        c = CACHE / r["work"] / f"{r['stem']}.json"
        if not c.exists():
            continue
        d = json.loads(c.read_text())
        target = (PAGES / r["split"] / r["work"] / f"{r['stem']}.md").read_text()
        runs, recall = check(target, d["W"], d["H"], d["lines"])
        out.append({"work": r["work"], "stem": r["stem"], "split": r["split"], "recall": round(recall, 3), "runs": runs})
    (ROOT / "cache" / "audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=0))
    by = {}
    for o in out:
        by.setdefault(o["work"], []).append(o)
    for w, os_ in by.items():
        rec = sorted(o["recall"] for o in os_)
        print(f"{w:22} pages {len(os_):4}  with missing runs {sum(bool(o['runs']) for o in os_):3}"
              f"  median recall {rec[len(rec) // 2]:.2f}  recall<0.5: {sum(x < .5 for x in rec)}")


if __name__ == "__main__":
    cmd, works = sys.argv[1], set(sys.argv[2:])
    {"ocr": ocr_all, "report": report}[cmd](works)
