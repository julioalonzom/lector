"""Local Apple Silicon (MLX) inference for fine-tuned lector models.

Convert a Hugging Face checkpoint to MLX first:
  uv run python -m mlx_vlm.convert --hf-path julioalonzom/lector-4b-v2 --mlx-path models/reader -q --q-bits 8 --dtype bfloat16
  uv run python -m lector.vlm path/to/pages --out runs/reader --model models/reader
"""
import argparse
import time
from pathlib import Path

from PIL import Image

from . import prompts
from .prompts import unloop

DEFAULT_MODEL = "julioalonzom/lector-4b-v2"
MAXSIDE = 1600


def _maxside(model_path):
    p = Path(model_path) / "maxside.txt"
    return int(p.read_text().strip()) if p.exists() else MAXSIDE


def load(model=DEFAULT_MODEL, maxside=None):
    from mlx_vlm import load as _load
    ms = maxside or _maxside(model)
    model_obj, proc = _load(str(model))
    ip = proc.image_processor
    ip.max_pixels = ms * ms
    return model_obj, proc, ms


def page_image(path, maxside=MAXSIDE):
    im = Image.open(path).convert("RGB")
    s = maxside / max(im.size)
    return im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS) if s < 1 else im


def halves(path, tiles=False):
    """Split a two-page spread at the gutter; optionally split a dense two-column page into four tiles."""
    im = Image.open(path)
    if im.width <= im.height and not tiles:
        return [path]
    from .prep import gutter, split
    if im.width <= im.height:
        x = gutter(im)
        parts = []
        for col in (im.crop((0, 0, x, im.height)), im.crop((x, 0, im.width, im.height))):
            y = gutter(col.transpose(Image.Transpose.ROTATE_90), 0.4, 0.6, k=1)
            parts += [col.crop((0, 0, col.width, y)), col.crop((0, y, col.width, col.height))]
    else:
        parts = split(im)
    out = []
    for side, part in zip("abcd", parts):
        p = Path("/tmp") / f"lector-{Path(path).stem}{side}.png"
        part.save(p)
        out.append(p)
    return out


def _prompt(model, proc, text=None):
    from mlx_vlm.prompt_utils import apply_chat_template
    return apply_chat_template(proc, model.config, text or prompts.page("diplomatic"), num_images=1)


def blank(im, ink=0.005):
    """Return True for a near-blank page (<0.5% dark pixels)."""
    import numpy as np
    return (np.asarray(im.convert("L")) < 128).mean() < ink


def read(model, proc, path, max_tokens=3500, tiles=False, prompt=None, maxside=MAXSIDE):
    from mlx_vlm import generate
    parts = []
    for p in halves(path, tiles):
        if blank(Image.open(p)):
            continue
        r = generate(model, proc, _prompt(model, proc, prompt), [page_image(p, maxside)], max_tokens=max_tokens,
                     temperature=0.0, verbose=False)
        parts.append(unloop(r.text if hasattr(r, "text") else r).strip())
    return "\n\n".join(parts) + "\n"


def read_paths(jobs, model=DEFAULT_MODEL, tiles=False):
    """Transcribe [(image, dest .md)] pairs; callers skip existing outputs."""
    import mlx.core as mx
    pinned = Path(model) / "prompt.txt"
    prompt = pinned.read_text() if pinned.exists() else None
    model_obj, proc, ms = load(model)
    t0 = time.time()
    for n, (img, dest) in enumerate(jobs, 1):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(read(model_obj, proc, img, tiles=tiles, prompt=prompt, maxside=ms))
        print(f"{dest}  ({(time.time() - t0) / n:.1f}s/page, peak {mx.get_peak_memory() / 1e9:.1f} GB)", flush=True)


def read_dir(src, out, model=DEFAULT_MODEL, force=False, tiles=False):
    src, out = Path(src), Path(out)
    imgs = sorted(p for p in src.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
    jobs = [(p, out / p.relative_to(src).with_suffix(".md")) for p in imgs]
    read_paths([(p, d) for p, d in jobs if force or not d.exists()], model, tiles)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path, help="image directory (subdirectories preserved)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="MLX model directory or Hub repo")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--tiles", action="store_true", help="read two-column pages a quarter at a time")
    a = ap.parse_args(argv)
    read_dir(a.src, a.out, a.model, a.force, a.tiles)


if __name__ == "__main__":
    main()
