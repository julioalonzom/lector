"""lector CLI: page transcription, scoring, and correction patching.

  lector draft pages/pg-*.jpg --out out/                 transcribe scans locally via MLX (optional extra)
  lector score gold/ preds/ [-v] [--fold] [--json FILE]  score transcriptions against reference pages
  lector patch draft/ fixes.txt                          apply a batch corrections list (`old => new`)
"""
import argparse
import sys
from pathlib import Path

from . import ROOT

READER = ROOT / "models" / "reader"


def draft_cmd(argv):
    ap = argparse.ArgumentParser(prog="lector draft")
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--force", action="store_true", help="overwrite existing page files")
    ap.add_argument("--model", default=str(READER), help="MLX model directory or Hub repo")
    ap.add_argument("--tiles", action="store_true", help="read two-column pages a quarter at a time")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    from .vlm import read_paths
    jobs = [(p, a.out / f"{p.stem}.md") for p in a.images]
    read_paths([(p, d) for p, d in jobs if a.force or not d.exists()], a.model, a.tiles)


def patch(pages_dir, fixes):
    """Apply a corrections list: `## <page>.md` headers, then `old => new` lines (\\n for a line break).
    Each `old` must occur exactly once in its page. Returns (applied_count, failed_lines)."""
    page, text, failed, done = None, None, [], 0

    def save():
        if page is not None:
            page.write_text(text)

    for line in Path(fixes).read_text().splitlines():
        if line.startswith("## "):
            save()
            page = Path(pages_dir) / line[3:].strip()
            text = page.read_text() if page.exists() else None
            if text is None:
                failed.append(f"{line}  (no such page)")
                page = None
            continue
        if not line.strip() or page is None:
            continue
        old, sep, new = line.partition(" => ")
        old, new = old.replace("\\n", "\n"), new.replace("\\n", "\n")
        n = text.count(old) if sep else 0
        if n != 1:
            failed.append(f"{page.name}: {line}  ({'no =>' if not sep else 'not found' if n == 0 else f'{n} matches'})")
            continue
        text, done = text.replace(old, new), done + 1
    save()
    return done, failed


def main():
    cmd, argv = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("-h", [])
    if cmd == "draft":
        draft_cmd(argv)
    elif cmd == "patch":
        done, failed = patch(*argv)
        print(f"{done} corrections applied")
        for f in failed:
            print("NOT APPLIED", f)
        sys.exit(1 if failed else 0)
    elif cmd == "score":
        from .score import main as m
        m(argv)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
