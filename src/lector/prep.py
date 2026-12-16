"""Page images: spread splitting."""
import numpy as np
from PIL import Image


def gutter(im, lo=0.35, hi=0.65, k=7):
    """x of the gutter between two pages (or two columns): centre of the longest blank vertical band
    between lo and hi (fractions of the width). A median filter first, so a thin rule does not count as text."""
    a = np.asarray(im.convert("L").resize((im.width // 4, im.height // 4)), dtype=np.float32)
    ink = (a < 128).mean(axis=0)
    ink = np.array([np.median(ink[max(0, i - k):i + k + 1]) for i in range(len(ink))])
    lo, hi = int(len(ink) * lo), int(len(ink) * hi)
    blank = ink[lo:hi] <= max(0.01, ink[lo:hi].min() * 1.5)
    best, start, run = (0, 0), None, 0
    for i, b in enumerate(np.append(blank, False)):
        if b and start is None:
            start = i
        if not b and start is not None:
            best = max(best, (i - start, start))
            start = None
    if best[0] == 0:
        return im.width // 2
    return (lo + best[1] + best[0] // 2) * 4


def split(im):
    """[im] for a single page, [left, right] for a spread (wider than tall)."""
    if im.width <= im.height:
        return [im]
    x = gutter(im)
    return [im.crop((0, 0, x, im.height)), im.crop((x, 0, im.width, im.height))]
