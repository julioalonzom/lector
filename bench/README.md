---
license: cc-by-4.0
language:
  - la
task_categories:
  - image-to-text
tags:
  - ocr
  - htr
  - historical-documents
  - latin
  - early-modern-print
  - digital-humanities
  - document-understanding
pretty_name: lector-bench
size_categories:
  - n<1K
configs:
  - config_name: default
    data_files: manifest.csv
---

# lector-bench

A page-level benchmark for diplomatic transcription of historical Latin scholastic print (1550–1907).

Each example pairs a full-page scan with its ground-truth Markdown transcription as printed: preserving long `ſ`, ligatures (`æ`/`œ`), accents, abbreviation marks, footnotes, marginal notes, and footnotes continued across page boundaries.

- **Code & scorer:** [github.com/julioalonzom/lector](https://github.com/julioalonzom/lector)
- **Reference model:** [julioalonzom/lector-4b-v2](https://huggingface.co/julioalonzom/lector-4b-v2)

## Dataset Overview

The public release (`v1-pre`) contains **116 pages across 11 works** (81 early-modern pages with long `ſ`, 35 modern-print pages):

| Work | Year | Pages | Characteristics |
|---|---:|---:|---|
| Domingo de Soto, *De natura et gratia* (Antwerp: Steelsius) | 1550 | 15 | 16th-c. two-column roman, heavy abbreviations, italic marginals, long `ſ` |
| Domingo Báñez, *Scholastica commentaria* | 1602 | 6 | Dense two-column folio, small type, heavy contractions, long `ſ` |
| Diego Álvarez, *De auxiliis* (Rome: Paulinus) | 1610 | 30 | Dense two-column print, abbreviations, marginal citations and summaries, long `ſ` |
| Domingo Báñez, *Scholastica commentaria Ia qq. 27–64* (Douai: Borremans) | 1614 | 15 | 17th-c. two-column folio, abbreviations, long `ſ` |
| Pedro Hurtado de Mendoza, *Universa philosophia* (Lyon: Prost) | 1624 | 10 | Two-column early-modern print, marginal summaries, long `ſ` |
| Vincent Contenson, *Theologia mentis et cordis* | 1681 | 5 | Early-modern print, long `ſ` |
| Salmanticenses, *Cursus theologicus* I (Paris: Palmé) | 1870 | 5 | Modern two-column edition, marginal notes |
| Vincent Contenson, *Theologia mentis et cordis* (1875 ed.) | 1875 | 5 | Modern reprint |
| J. B. Franzelin, *De Ecclesia Christi* (Rome) | 1887 | 5 | Footnotes, cross-page continued notes, Greek |
| Louis Billot, *De inspiratione* / *De immutabilitate traditionis* (Rome) | 1903, 1907 | 20 | Two works (10 pages each); footnotes, continued notes |

`manifest.csv` records per-page metadata: work, year, edition, scan source, print era (`old`/`modern`), evaluation track (`in-domain`/`out-of-domain` relative to `lector` training works), provenance, and structural feature counts.

A separate 20-page private split of post-1930 modern prints (Merkelbach, 1931/1935) is held out from redistribution for copyright reasons.

## Transcription Format

- One paragraph per blank-line-separated block; `*italic*` and `**bold**` as printed; headings as whole-bold lines.
- Footnotes inline at their anchor as `^[text]`.
- Marginal notes inline beside the passage they accompany as `^[⟦M⟧ text]` (the scorer ignores exact anchor position within the paragraph).
- Footnotes carried over from the previous page appear as a final block prefixed with `⟦CONTINUED-NOTE⟧`.
- **Diplomatic text:** preserves printed spelling, long `ſ`, `æ`/`œ`, `&`, accents, `u`/`v`, `i`/`j`, abbreviation marks, and printer's typos.
- Running heads, page/folio numbers, signatures, and catchwords are omitted.

## Scoring

`score.py` is bundled in this repository and requires only `rapidfuzz`. Predictions should mirror the `data/<work>/<stem>.md` layout:

```bash
python score.py data runs/my-model          # strict diplomatic scoring
python score.py data runs/my-model --fold   # orthography-folded (æ→ae, ſ→s, accents; f kept separate)
```

Reported metrics:

- **`md_cer`**: character error rate over the full Markdown file (text, styling, and note structure), page-weighted and reported separately for old print and modern print.
- **`cer_body` / `cer_notes` / `wer`**: plain-text error rates with markup stripped.
- **`found`**: note recovery by type (footnotes, marginal notes, continued notes).
- **`omit30` / `insert30`**: count of pages where ≥30 consecutive words were skipped (e.g., dropped column) or inserted (e.g., repetition loop or hallucination).
- **`f`/`ſ` confusion (`f_err`, long-`ſ` precision/recall/F1)**: always computed on unfolded text, even under `--fold`, because `f`/`ſ` swaps often form valid Latin words (*fit*/*ſit*, *fine*/*ſine*) and barely register in overall CER.

## Baselines

Evaluated on all 116 public pages (`--fold` for `md_cer`; long-`ſ` F1 and `f`/`ſ` error unfolded; greedy decoding with repetition loop guard):

| Model | Old print (81p) | Modern print (35p) | All public (116p) | `omit30` / `insert30` | Marginal notes | `f`/`ſ` err | Long-`ſ` F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [lector-4b-v1](https://huggingface.co/julioalonzom/lector-4b-v1) (Qwen3.5-4B, 1280 px) | 0.040 (med 0.026) | 0.010 (med 0.003) | 0.031 | 3 / 1 | 145 / 231 | 0.021 | — (`ſ`→`s`) |
| Gemini 3.8 Flash (batch, generic prompt) | 0.022 (med 0.008) | 0.007 (med 0.006) | 0.017 | 2 / 2 | **220 / 231** | 0.014 | 0.988 |
| **[lector-4b-v2](https://huggingface.co/julioalonzom/lector-4b-v2)** (LightOnOCR-3-4B, 1600 px) | **0.022** (med 0.011) | **0.004** (med 0.002) | **0.016** | **1 / 0** | 210 / 231 | **0.010** | **0.996** |

*Note on provenance:* Two works (Soto 1550, Douai Báñez 1614) were initially drafted by Gemini 3.8 Flash, three works (Billot ×2, Hurtado) were initially drafted by an earlier `lector` checkpoint before scan auditing, and `lector-4b-v2` trained on non-overlapping pages of 4 of the 11 works. A paired work-level bootstrap test shows no statistically significant difference between `lector-4b-v2` and Gemini 3.8 Flash on this split.

## Reference Creation & Provenance

References were produced with multi-model transcription pipelines and visually audited against high-resolution scan crops to restore dropped marginalia, verify long `ſ` across all early-modern pages (15,858 occurrences), and revert editorial emendations back to the printed reading. Per-work drafting and verification details are recorded in `manifest.csv`, and individual scan-verified corrections are tracked in `bench/corrections.tsv` in the [lector repository](https://github.com/julioalonzom/lector).

This release is tagged `v1-pre` because full human-only double-keyed verification has not yet been completed for all pages.

## License & Sources

- **Transcriptions & metadata:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Page images:** reproductions of public-domain printed books (published 1550–1907; latest author, Louis Billot, died in 1931). Faithful scans of public-domain works carry no separate copyright (*Bridgeman v. Corel*, 1999; EU Directive 2019/790, Art. 14). Scan sources (Bayerische Staatsbibliothek, Google Books, Internet Archive) are credited per page in `manifest.csv`. If you have a concern regarding a specific image, please open a discussion on this dataset page.

## Citation

If you use `lector-bench`, please cite the dataset repository:

```bibtex
@misc{alonzo2026lectorbench,
  title  = {lector-bench: Page-level Diplomatic Transcription Benchmark for Historical Latin Print},
  author = {Alonzo, Julio},
  year   = {2026},
  url    = {https://huggingface.co/datasets/julioalonzom/lector-bench}
}
```
