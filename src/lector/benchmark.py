"""Export the benchmark (BENCHMARK.md): the built test pages, a manifest, the scorer and the card.

  uv run python -m lector.benchmark export cache/lector-bench-v0           # public split (prints before 1931)
  uv run python -m lector.benchmark export cache/lector-bench-v0-private --private

The public split holds only prints whose page images may be shared (published before 1931, author long dead).
Modern editions (Bañez 1968, Lombard 1971) and the 1930s Merkelbach volumes stay private: the hidden split.
"""
import csv
import json
import re
import shutil
import sys
from pathlib import Path

from . import ROOT
from .pages import OUT

# work -> (year, edition, scan source, track for lector ft5, who drafted the gold, how it was checked, public)
WORKS = {
    "alvarez": (1610, "Diego Álvarez, De auxiliis, Rome: Stephanus Paulinus", "Google Books KNqAStBtccUC",
                "in-domain", "LLM vision readers (scriptorium pipeline)", "independent LLM critic, scan adjudication; disputed words re-read (v0 + 2026-11-28)", True),
    "banez-prima-pars-q27-64": (1614, "Domingo Báñez, Scholastica commentaria in Primam Partem (qq. 27–64), Douai: Borremans",
                                "BSB bsb11406173 (NoC-NC)", "in-domain", "Gemini 3.8 Flash (high-res diplomatic)",
                                "scriptorium diplomatic-v1 teacher pass, pinned before first train (2026-11-28)", True),
    "soto-de-natura-et-gratia": (1550, "Domingo de Soto, De natura et gratia, Antwerp: Steelsius",
                                 "BSB bsb11203949 (NoC-NC)", "in-domain", "Gemini 3.8 Flash (high-res diplomatic)",
                                 "3-way dual-witness scan adjudication (~1,660 fixes), pinned before first train (2026-11-28)", True),
    "hurtado-universa-philosophia": (1624, "Pedro Hurtado de Mendoza, Universa philosophia, Lyon: Prost",
                                     "BSB bsb10944193", "out-of-domain", "lector ft4", "DeepSeek correction; all 10 test scans audited & fixed (2026-11-28)", True),
    "billot-de-inspiratione": (1903, "Louis Billot, De inspiratione Sacrae Scripturae, Rome", "Internet Archive deinspirationesa00bill",
                               "out-of-domain", "lector ft4", "DeepSeek correction; all 10 test scans audited & fixed (2026-11-28)", True),
    "billot-de-immutabilitate": (1907, "Louis Billot, De immutabilitate traditionis, Rome", "Internet Archive deinspirationesa00bill",
                                 "out-of-domain", "lector ft4", "DeepSeek correction; all 10 test scans audited & fixed (2026-11-28)", True),
    "golden-franzelin": (1887, "J. B. Franzelin, De Ecclesia Christi, Rome", "PDF (scriptorium)", "in-domain",
                         "LLM reader", "all 5 pages scan-audited & fixed (2026-11-28)", True),
    "golden-salmanticenses": (1870, "Salmanticenses, Cursus theologicus, t. I, Paris: Palmé", "scan (scriptorium)", "in-domain",
                              "LLM reader", "all 5 pages scan-audited; 16 marginal notes restored (2026-11-28)", True),
    "golden-contenson-1875": (1875, "Vincent Contenson, Theologia mentis et cordis (1875 ed.)", "scan (scriptorium)",
                              "out-of-domain", "LLM reader", "all 5 pages scan-audited & fixed (2026-11-28)", True),
    "banez-1602": (1602, "Domingo Báñez, Scholastica commentaria (1602 print)", "scan (scriptorium)", "out-of-domain",
                   "Claude Opus on native-resolution quarter crops", "all 6 pages scan-audited; long-s restored (2026-11-28)", True),
    "contenson-1681": (1681, "Vincent Contenson, Theologia mentis et cordis (1681 print)", "scan (scriptorium)",
                       "out-of-domain", "Claude Opus on native-resolution quarter crops", "all 5 pages scan-audited; long-s restored (2026-11-28)", True),
    "merkelbach-summa-theologiae-moralis-ii": (1935, "B. H. Merkelbach, Summa theologiae moralis II, Paris: Desclée",
                                               "Internet Archive summatheologiaem0002merk", "out-of-domain",
                                               "LLM reader (scriptorium pipeline)", "adjudication on scan (v0 + 2026-11-28)", False),
    "golden-merkelbach": (1931, "B. H. Merkelbach, Summa theologiae moralis I, Paris: Desclée", "scan (scriptorium)",
                          "out-of-domain", "LLM reader", "all 5 pages scan-verified clean (2026-11-28)", False),
}


def features(md):
    notes = re.findall(r"\^\[(⟦M⟧)?(⟦R⟧)?", md)
    return {"footnotes": sum(1 for m, _ in notes if not m), "marginal_notes": sum(1 for m, _ in notes if m),
            "paragraph_summaries": sum(1 for _, r in notes if r), "continued_note": int("⟦CONTINUED-NOTE⟧" in md),
            "chars": len(md)}


def export(out, private=False):
    out = Path(out)
    ix = [r for r in json.loads((OUT / "index.json").read_text()) if r["split"] == "test"]
    rows = []
    for r in ix:
        meta = WORKS[r["work"]]
        if meta[6] == private:
            continue
        src = OUT / "test" / r["work"]
        d = out / "data" / r["work"]
        d.mkdir(parents=True, exist_ok=True)
        for ext in (".jpg", ".md"):
            shutil.copy(src / f"{r['stem']}{ext}", d / f"{r['stem']}{ext}")
        md = (src / f"{r['stem']}.md").read_text()
        rows.append({"work": r["work"], "page": r["stem"], "image": f"data/{r['work']}/{r['stem']}.jpg",
                     "transcription": f"data/{r['work']}/{r['stem']}.md", "year": meta[0], "edition": meta[1],
                     "scan_source": meta[2], "print_era": r["era"], "mode": r["mode"], "track": meta[3],
                     "drafted_by": meta[4], "checked_by": meta[5], **features(md)})
    # the scorer splits old from new print by ſ in the gold (BENCHMARK.md rule 7): the manifest must agree,
    # or an old-print work with normalized gold would be scored as new print without a word
    for w in {r["work"] for r in rows}:
        keeps = any("ſ" in (out / r["transcription"]).read_text() for r in rows if r["work"] == w)
        era = {r["print_era"] for r in rows if r["work"] == w}
        assert era == {"old" if keeps else "modern"}, f"{w}: print_era {era} but gold {'keeps' if keeps else 'has no'} ſ"
    with (out / "manifest.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    shutil.copy(Path(__file__).with_name("score.py"), out / "score.py")
    shutil.copy(ROOT / "bench" / "README.md", out / "README.md")
    print(f"{len(rows)} pages, {len({r['work'] for r in rows})} works -> {out}")


if __name__ == "__main__":
    export(sys.argv[2], private="--private" in sys.argv)
