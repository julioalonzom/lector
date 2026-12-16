"""Is run A better than run B, or is it noise? Paired, page by page, on the pages both read.

    uv run lector score data/pages/test runs/ft7  --fold --json /tmp/a.json
    uv run lector score data/pages/test runs/ft7b --fold --json /tmp/b.json
    uv run python bench/paired.py /tmp/a.json /tmp/b.json

Prints the mean difference in md_cer (A - B, negative = A better) with a 95% interval from a bootstrap
that resamples works (pages of one work fail together, so pages are not independent), the medians, and
the same comparison on pages where neither run lost or invented 30 words. 2026-12-13: three reads of
the same 249 pages spanned 0.6 points, so a mean alone settles nothing.
"""
import json
import random
import statistics as st
import sys


def paired(A, B, n=10000, seed=0):
    pages = sorted(set(A) & set(B))
    works = {}
    for p in pages:
        works.setdefault(A[p]["work"], []).append(A[p]["md_cer"] - B[p]["md_cer"])
    rnd, names = random.Random(seed), list(works)
    boot = sorted(st.mean(d for w in rnd.choices(names, k=len(names)) for d in works[w]) for _ in range(n))
    diffs = [d for ds in works.values() for d in ds]
    clean = [p for p in pages if all(r[p]["omit_max"] < 30 and r[p]["insert_max"] < 30 for r in (A, B))]
    return {"pages": len(pages), "works": len(works), "mean_diff": st.mean(diffs),
            "ci95": (boot[int(.025 * n)], boot[int(.975 * n)]),
            "median": (st.median(A[p]["md_cer"] for p in pages), st.median(B[p]["md_cer"] for p in pages)),
            "better_worse": (sum(d < -0.002 for d in diffs), sum(d > 0.002 for d in diffs)),
            "clean_pages": len(clean),
            "clean_mean": (st.mean(A[p]["md_cer"] for p in clean), st.mean(B[p]["md_cer"] for p in clean))}


if __name__ == "__main__":
    A, B = ({r["page"]: r for r in json.load(open(f))["pages"]} for f in sys.argv[1:3])
    r = paired(A, B)
    lo, hi = r["ci95"]
    print(f"{r['pages']} pages, {r['works']} works: A - B = {r['mean_diff']:+.4f}, 95% interval [{lo:+.4f}, {hi:+.4f}]"
          f" -> {'A better' if hi < 0 else 'B better' if lo > 0 else 'no difference shown'}")
    print(f"median page: A {r['median'][0]:.4f}, B {r['median'][1]:.4f}; pages A better / worse by 0.2 points: "
          f"{r['better_worse'][0]} / {r['better_worse'][1]}")
    print(f"on the {r['clean_pages']} pages where neither lost or invented 30 words: A {r['clean_mean'][0]:.4f}, B {r['clean_mean'][1]:.4f}")
