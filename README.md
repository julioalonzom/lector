# lector

[![Model](https://img.shields.io/badge/Hugging%20Face-lector--4b--v2-yellow)](https://huggingface.co/julioalonzom/lector-4b-v2)
[![Benchmark](https://img.shields.io/badge/Dataset-lector--bench-blue)](https://huggingface.co/datasets/julioalonzom/lector-bench)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

Page-level diplomatic OCR for historical Latin print (16th–20th century): fine-tuning code, evaluation suite, and open weights.

Standard OCR pipelines struggle on early-modern scholastic books: dense two-column layouts, long `ſ` vs. `f`, ligatures and nasal tildes, marginal citations, and footnotes that continue across pages. `lector-4b-v2` is a full fine-tune of [`lightonai/LightOnOCR-3-4B`](https://huggingface.co/lightonai/LightOnOCR-3-4B) (4.54B parameters, Apache 2.0) that takes a single page scan and outputs a structured Markdown transcription preserving the original orthography and note structure.

## Example

Input scan from Domingo Báñez, *Scholastica commentaria* (1602, held out completely from training), alongside the raw output of `lector-4b-v2` (`0.019` page CER, 5/5 marginal notes recovered):

<table>
<tr>
<td width="46%" valign="top">
<img src="assets/example-banez-1602.jpg" alt="1602 Latin two-column print with marginal notes" />
</td>
<td width="54%" valign="top">

```markdown
SED contra. In dæmonibus magis viget naturalis cognitio,
quam in anima ſeparata. Sed dæmones non omnia naturalia
cognoſcunt, ſed multa addiſcunt per longi temporis
experientiam, vt Iſidor. dicit.^[⟦M⟧ lib. 1. de ſum.
bon. ca. 13. poſt med.] Ergo neque animæ ſeparatæ omnia
naturalia cognoſcunt.

§ 4. Præterea. Si anima ſtatim cum eſt ſeparata, omnia
naturalia cognoſceret, fruſtra homines ſtuderent ad rerum
ſcientiam capeſſendam. Hoc autem eſt inconueniens. Non
ergo anima ſeparata omnia naturalia cognoſcit.

RESPONDEO dicendum, quod ſicut ſu prædictum eſt,^[⟦M⟧
Art. 1. huius q.] anima ſeparata intelligit per ſpecies,
quas recipit ex influentia diuini luminis, ſicut & angeli,
ſed tamen quia natura animæ eſt infra naturam angeli, cui
iſte modus cognoſcendi eſt naturalis, anima ſeparata per
huiuſmodi ſpecies non accipit perfectam rerum cognitionem,
ſed quaſi in communi & confuſam. Sicut igitur ſe habent
angeli ad perfectam cognitionem rerum naturalium per
huiuſmodi ſpecies, ita animæ ſeparatæ ad imperfectã &
confuſam. Angeli autẽ per huiuſmodi ſpecies cognoſcunt
cognitione perfecta omnia naturalia, quia omnia, quæ Deus
fecit in propriis naturis, fecit in intelligentia angelica,
ut dicit Augu. ſuper Gen. ad lit.^[⟦M⟧ Li. 1. c. 8. to. 3.]
Vnde & animæ ſeparatæ de omnibus naturalibus cognitionẽ
habent, non certam & propriam, ſed communem & confuſam.
```

</td>
</tr>
</table>

## Quickstart

### Inference with vLLM (recommended)

`lector-4b-v2` runs at ~1.1–1.5 pages/sec on a single L40S GPU in `bfloat16` via vLLM. Load the prompt shipped in the model repository (`prompt.txt`) and resize the longest side of each single page to `1600` px:

```python
import base64
import io
import re
from huggingface_hub import hf_hub_download
from PIL import Image
from vllm import LLM, SamplingParams

MODEL = "julioalonzom/lector-4b-v2"
prompt = open(hf_hub_download(MODEL, "prompt.txt")).read().strip()

def prepare_image(path: str, max_side: int = 1600) -> str:
    im = Image.open(path).convert("RGB")
    scale = max_side / max(im.size)
    if scale < 1:
        im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

def unloop(text: str) -> str:
    text = re.sub(r"^\|.*$\n?", "", text, flags=re.M)
    return re.sub(r"(.{12,1500}?)\1{2,}", r"\1", text, flags=re.S)

llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=8192)
params = SamplingParams(temperature=0.0, repetition_penalty=1.0, max_tokens=3500)

messages = [{
    "role": "user",
    "content": [
        {"type": "image_url", "image_url": {"url": prepare_image("page.jpg")}},
        {"type": "text", "text": prompt},
    ],
}]
out = llm.chat(messages, sampling_params=params, chat_template_kwargs={"enable_thinking": False})
markdown = unloop(out[0].outputs[0].text)
```

### Inference with `transformers`

```python
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL = "julioalonzom/lector-4b-v2"
prompt = open(hf_hub_download(MODEL, "prompt.txt")).read().strip()

processor = AutoProcessor.from_pretrained(MODEL)
processor.image_processor.min_pixels = 256 * 32 * 32
processor.image_processor.max_pixels = 1600 * 1600

model = AutoModelForImageTextToText.from_pretrained(
    MODEL, dtype=torch.bfloat16, device_map="auto"
)

im = Image.open("page.jpg").convert("RGB")
scale = 1600 / max(im.size)
if scale < 1:
    im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)

messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
text = processor.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
)
inputs = processor(text=[text], images=[im], return_tensors="pt").to(model.device)

with torch.inference_mode():
    ids = model.generate(**inputs, max_new_tokens=3500, do_sample=False)
output = processor.batch_decode(ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
```

> Two-page spreads should be split at the gutter before inference (`lector.prep.split`). On Apple Silicon, the model can also be quantized to 8-bit MLX via `mlx-vlm` (`uv sync --extra mlx`).

## Output Format

Each page is transcribed as a standalone Markdown file:

- **Paragraphs & emphasis:** one paragraph per blank-line-separated block; `*italic*` and `**bold**` as printed; headings as whole-bold lines.
- **Footnotes:** inline at their anchor as `^[1. Footnote text]`.
- **Marginal notes:** inline beside their line as `^[⟦M⟧ Note text]`.
- **Continued footnotes:** a footnote carried over from the previous page appears as a final block prefixed with `⟦CONTINUED-NOTE⟧`.
- **Diplomatic text:** preserves printed spelling, long `ſ`, `æ`/`œ`, `&`, accents, `u`/`v`, `i`/`j`, and abbreviation marks. Running heads, page numbers, signatures, and catchwords are omitted.

## Benchmarks

### Public benchmark: `lector-bench` (116 pages, 11 works, 1550–1907)

Evaluated on the public split of [`julioalonzom/lector-bench`](https://huggingface.co/datasets/julioalonzom/lector-bench) using `lector score --fold` (spelling folded for `md_cer`, while `f`/`ſ` error and long-`ſ` F1 are always measured unfolded). All outputs pass through `unloop`.

| Model | Old print (81p) | Modern print (35p) | All public (116p) | `omit30` / `insert30` | Marginal notes | `f`/`ſ` err | Long-`ſ` F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [`lector-4b-v1`](https://huggingface.co/julioalonzom/lector-4b-v1) (Qwen3.5-4B, 1280 px) | 0.040 (med 0.026) | 0.010 (med 0.003) | 0.031 | 3 / 1 | 145 / 231 | 0.021 | — (`ſ`→`s`) |
| Gemini 3.8 Flash (batch, generic prompt) | 0.022 (med 0.008) | 0.007 (med 0.006) | 0.017 | 2 / 2 | **220 / 231** | 0.014 | 0.988 |
| **[`lector-4b-v2`](https://huggingface.co/julioalonzom/lector-4b-v2)** (LightOnOCR-3-4B, 1600 px) | **0.022** (med 0.011) | **0.004** (med 0.002) | **0.016** | **1 / 0** | 210 / 231 | **0.010** | **0.996** |

*Notes:* `md_cer` is page-weighted character error over text, markup, and note structure. `omit30 / insert30` counts pages with ≥30 consecutive words skipped or hallucinated. Paired work-level bootstrap (`bench/paired.py`) shows `lector-4b-v2` and Gemini 3.8 Flash are statistically tied (95% CI spans zero). Provenance caveat: Gemini drafted initial references for 2 works before scan auditing, an earlier lector model drafted 3, and `lector-4b-v2` trained on non-overlapping pages of 4 of the 11 works.

### Extended held-out evaluation (249 pages, 36 works)

| Model | Old print (126p) | Modern print (123p) | All (249p) | `omit30` / `insert30` | Footnotes | Marginal notes | Long-`ſ` F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lector-4b-v1` | 0.038 (med 0.025) | 0.058 (med 0.010) | 0.048 | 11 / 8 | 155 / 180 | 384 / 555 | — |
| **`lector-4b-v2`** | **0.021** (med 0.009) | **0.006** (med 0.004) | **0.014** | **3 / 0** | **179 / 180** | **505 / 555** | **0.996** |

On completely unseen early-modern editions (zero pages in training): Báñez 1602 **0.029** (v1: 0.114), Hurtado 1624 **0.019** (v1: 0.081), Contenson 1681 **0.008** (v1: 0.010).

## Training & Data Hygiene

`lector-4b-v2` was trained with [`cloud/vlm.py`](cloud/vlm.py) on Modal:

- **Base model:** `lightonai/LightOnOCR-3-4B` (full fine-tune, all 4.54B parameters).
- **Data:** 6,569 full pages (3,328 early-modern, 3,241 modern print) plus 1,500 historical Latin line crops from Rescribe ground truth (weighted so full pages carry ~85% of gradient updates).
- **Schedule:** 1.2 epochs, effective batch size 16, cosine schedule, `lr=1e-5` (vision encoder `2e-6`), `fp32` master weights with `bf16` autocast, longest side `1600` px. Runs in ~2 hours on a single H200 (~$10).
- **Safeguards enforced in code and tests ([`tests/test_leaks.py`](tests/test_leaks.py)):**
  - **Teacher-only provenance:** works drafted by earlier `lector` checkpoints are automatically excluded from training (`is_self_distilled` / `train_excluded`).
  - **Leak gate:** dataset builds fail if any training or validation page shares an 8-word sequence with any held-out test page.
  - **Faithful targets:** editorial emendations in source files are reverted to the printed reading, and marginal notes are re-anchored geometrically to the body line they sit beside.

## Installation & Evaluation CLI

Requires Python 3.12+. Core installation is lightweight and cross-platform (no GPU or macOS packages required):

```bash
uv sync
```

Score a directory of predicted page files (`<dir>/<work>/<stem>.md`) against a reference directory:

```bash
uv run lector score path/to/gold path/to/preds --fold --json preds.json
uv run python bench/paired.py run_a.json run_b.json   # paired work-level bootstrap CI
```

Run the test suite:

```bash
uv run pytest -q
```

Optional extras:

```bash
uv sync --extra infer   # PyTorch + Transformers inference
uv sync --extra vllm    # vLLM batched GPU inference
uv sync --extra mlx     # Apple Silicon MLX inference
```

### f or long s?

`lector.fs` settles the pairs no dictionary can (*fit*/*ſit*, *fine*/*ſine*): a small classifier looks at the printed letter
and never sees the transcription's. On 17,966 letters of held-out old-print pages it is right 99.3% of the time. It ships with its
weights and needs macOS on Apple silicon (Apple Vision finds the words).

```bash
uv run --extra mlx --extra macos python -m lector.fs check PAGES_DIR MD_DIR --words fit,fine > sites.tsv   # <stem>.jpg against <stem>.md
```

## Repository Layout

```text
src/lector/
  cli.py          CLI entry point (score, patch, draft)
  prompts.py      Training/inference prompts and repetition loop guard (unloop)
  prep.py         Two-page spread detection and gutter splitting
  score.py        Page-level scorer (md_cer, omit30/insert30, notes recall, f/ſ confusion)
  pages.py        Training/test dataset builder, leak gate, and provenance guards
  benchmark.py    Public benchmark exporter (manifest, images, transcriptions, scorer)
  audit.py        OCR witness checks for missing lines / misaligned scans
  adjudicate.py   Multi-witness discrepancy flagging and line-crop sheets
  fs.py           f or long s? A 240k-parameter glyph classifier for the pairs no lexicon settles (fit/ſit)
  vlm.py          Optional Apple Silicon (MLX) runner
cloud/vlm.py      Modal fine-tuning, vLLM evaluation, and Hugging Face publishing
bench/            Paired bootstrap comparison and benchmark gold corrections
tests/            Unit tests for scoring, leak gates, provenance, and target cleanup
```

## Limitations

- **Silent block omissions:** on ~1% of pages (3/249, concentrated in dense early-modern print), the model can skip a paragraph or column cleanly and continue reading. For production digitization, collate against a second pass or another witness; two independent checkpoints caught 8/8 high-error pages in testing.
- **Dense marginalia:** recovers ~91% of marginal notes overall (505/555), dropping to ~85–90% on heavily annotated 16th–17th century folios.
- **`f` vs. long `ſ`:** ~1.4% confusion rate on old print (57 of 4,214 `f` tokens), mostly in minimal pairs (`fit`/`ſit`, `fine`/`ſine`).
- **Diplomatic only:** outputs text strictly as printed; expanding abbreviations and modernizing orthography are left to downstream steps.

## License

Code and model weights are released under the [Apache 2.0 License](LICENSE). The public benchmark transcriptions in [`julioalonzom/lector-bench`](https://huggingface.co/datasets/julioalonzom/lector-bench) are licensed under CC BY 4.0, with public-domain historical page scans.
