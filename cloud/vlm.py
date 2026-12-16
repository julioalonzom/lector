"""Fine-tune and evaluate a small VLM page reader on Modal.

  uv run modal run cloud/vlm.py::upload                       # data/pages + line GT -> tars on the volume
  uv run modal run cloud/vlm.py::predict --model Qwen/Qwen3-VL-2B-Instruct --name zeroshot
  uv run modal run cloud/vlm.py::train --name ft1 [--epochs 2] [--max-steps 20]
  uv run modal run cloud/vlm.py::fetch --name ft1 [--model]    # predictions -> runs/<name>/ (+ checkpoint)
  uv run modal run cloud/vlm.py::curves --name ft3             # the live training log -> runs/<name>/log.json

Training holds out data/pages/val: eval loss every `eval_every` steps, and at each epoch end a checkpoint
(/ckpt/<name>/ep<k>) plus a greedy read of the val pages, scored (md_cer, notes found). All of it goes to
/ckpt/<name>/log.json as it happens, so the curves can be watched mid-run.

Predictions land in runs/<name>/<work>/<stem>.md, so `lector score data/pages/test runs/<name>` scores them.
"""
import json
import os
import random
import time
from pathlib import Path

import modal

app = modal.App("lector-vlm")
data = modal.Volume.from_name("lector-data", create_if_missing=True)
ckpt = modal.Volume.from_name("lector-ckpt", create_if_missing=True)
hf = modal.Volume.from_name("hf-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.13.0", "torchvision==0.28.0", "transformers==5.19.0", "accelerate", "kernels", "flash-linear-attention",
                 "pillow", "numpy", "rapidfuzz")
    .env({"HF_HOME": "/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("lector")
)
VOLS = {"/data": data, "/ckpt": ckpt, "/hf": hf}

BASE = "lightonai/LightOnOCR-3-4B"   # ft7+. ft4-ft6: Qwen/Qwen3.5-2B and -4B; ft1-ft3: Qwen/Qwen3-VL-2B-Instruct
# Qwen3.5's linear-attention layers fall back to reference PyTorch without flash-linear-attention:
# 2.2 s/sample on the H100 against 0.33 for Qwen3-VL (smoke35, 2026-10-10)
from lector import prompts
MAXSIDE = 1280   # ft1-ft6, and any model saved without a maxside.txt: ~1000 visual tokens a page
MIN_PIXELS = 256 * 32 * 32


# ---------------------------------------------------------------- data
# The volume holds two tars: reading thousands of small files off a volume one by one is very slow.
LOCAL = Path("/tmp/data")


def _unpack():
    import tarfile
    for t in ("pages", "lines"):
        if not (LOCAL / f".{t}").exists() and Path(f"/data/tars/{t}.tar").exists():
            LOCAL.mkdir(parents=True, exist_ok=True)
            with tarfile.open(f"/data/tars/{t}.tar") as tf:
                tf.extractall(LOCAL)
            (LOCAL / f".{t}").touch()


def _pages(split):
    ix = json.loads((LOCAL / "pages/index.json").read_text())
    return [r for r in ix if r["split"] == split]


def _lines(n, seed=0):
    root = LOCAL / "gt-20210412"
    if not root.exists():
        return []
    items = sorted(root.glob("*.txt"))
    random.Random(seed).shuffle(items)
    out = []
    for t in items:
        img = t.with_suffix(".png")
        text = t.read_text().strip()
        if img.exists() and text:
            out.append({"img": str(img), "text": text, "prompt": prompts.LINE})
        if len(out) >= n:
            break
    return out


def _maxside(src):
    """The longest side a model was trained to read at (maxside.txt beside its weights, as prompt.txt is)."""
    p = Path(src) / "maxside.txt"
    return int(p.read_text()) if p.exists() else MAXSIDE


def _resize(im, maxside=MAXSIDE):
    """Longest side `maxside`, Lanczos (as lector.vlm.page_image does locally at 1280)."""
    from PIL import Image
    im = im.convert("RGB")
    s = maxside / max(im.size)
    return im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS) if s < 1 else im


def _halves(path, maxside=MAXSIDE):
    """A two-page spread -> its pages (lector's gutter split); anything else -> itself."""
    from PIL import Image
    from lector.prep import split
    im = Image.open(path)
    return [_resize(p, maxside) for p in (split(im) if im.width > im.height else [im])]


def _messages(prompt, answer=None):
    m = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    if answer is not None:
        m.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return m


def _processor(name, maxside=MAXSIDE):
    from transformers import AutoProcessor
    p = AutoProcessor.from_pretrained(name)
    p.image_processor.size = {"shortest_edge": MIN_PIXELS, "longest_edge": maxside * maxside}
    p.image_processor.min_pixels, p.image_processor.max_pixels = MIN_PIXELS, maxside * maxside
    return p


# ---------------------------------------------------------------- generation

def _generate(model, proc, items, bs=8, max_new=3500):
    """items: [(key, PIL image, prompt)] -> {key: text}"""
    import torch
    out = {}
    proc.tokenizer.padding_side = "left"
    items = sorted(items, key=lambda x: x[1].width * x[1].height)
    for i in range(0, len(items), bs):
        chunk = items[i:i + bs]
        texts = [proc.apply_chat_template(_messages(p), add_generation_prompt=True, enable_thinking=False) for _, _, p in chunk]
        enc = proc(text=texts, images=[im for _, im, _ in chunk], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, repetition_penalty=1.0,
                                 eos_token_id=[proc.tokenizer.convert_tokens_to_ids("<|im_end|>"), proc.tokenizer.eos_token_id])
        for (k, _, _), g in zip(chunk, gen[:, enc["input_ids"].shape[1]:]):
            out[k] = proc.decode(g, skip_special_tokens=True)
        print(f"generated {min(i + bs, len(items))}/{len(items)}", flush=True)
    return out


def _prompt(src):
    """The prompt a served model was trained on (prompt.txt beside its weights), else the current one."""
    p = Path(src) / "prompt.txt"
    if not p.exists() and not src.startswith("/"):   # a Hugging Face repo id
        from huggingface_hub import hf_hub_download
        try:
            p = Path(hf_hub_download(src, "prompt.txt"))
        except Exception:   # base models carry none
            pass
    return p.read_text().strip() if p.exists() else prompts.page("diplomatic")


def _test_items(prompt, maxside, limit=None, work=""):
    rows = [r for r in _pages("test") if not work or r["work"] == work][:limit]
    items = []
    for r in rows:
        for j, im in enumerate(_halves(f"{LOCAL}/pages/test/{r['work']}/{r['stem']}.jpg", maxside)):
            items.append(((r["work"], r["stem"], j), im, prompt))
    return rows, items


def _write_preds(rows, gen, outdir):
    for r in rows:
        parts = [gen[(r["work"], r["stem"], j)] for j in range(2) if (r["work"], r["stem"], j) in gen]
        for d, f in ((outdir, prompts.unloop), (f"{outdir}-raw", str)):   # scored as the deployed reader reads; raw kept
            p = Path(d) / r["work"] / f"{r['stem']}.md"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("\n\n".join(f(x).strip() for x in parts) + "\n")


def _predict_test(model, proc, outdir, limit=None, work="", prompt=None, maxside=MAXSIDE):
    rows, items = _test_items(prompt or prompts.page("diplomatic"), maxside, limit, work)
    t = time.time()
    gen = _generate(model, proc, items)
    print(f"{len(items)} images in {time.time() - t:.0f}s")
    _write_preds(rows, gen, outdir)


@app.function(image=image, gpu="L40S", volumes=VOLS, timeout=3600)
def predict(model: str = BASE, name: str = "zeroshot", limit: int = 0, work: str = ""):
    """--model ckpt:ft3 (its final model), ckpt:ft3/ep1 (an epoch checkpoint) or a Hugging Face id
    (julioalonzom/lector-reader-ft5); --work alvarez reads one work. A model reads with its own prompt.txt."""
    import torch
    from transformers import AutoModelForImageTextToText
    _unpack()
    src = model if not model.startswith("ckpt:") else f"/ckpt/{model[5:]}"
    if model.startswith("ckpt:") and Path(src, "model").is_dir():
        src += "/model"
    proc = _processor(src, _maxside(src))
    m = AutoModelForImageTextToText.from_pretrained(src, dtype=torch.bfloat16, device_map="cuda")
    _predict_test(m, proc, f"/ckpt/preds/{name}", limit or None, work, _prompt(src), _maxside(src))
    ckpt.commit()


vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm", "pillow", "numpy", "rapidfuzz")
    .env({"HF_HOME": "/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("lector")
)


@app.function(image=vllm_image, gpu=os.environ.get("LECTOR_PREDICT_GPU", "L40S"), volumes=VOLS, timeout=3600)
def predict_fast(model: str = BASE, name: str = "zeroshot", limit: int = 0, work: str = "", temperature: float = 0.0,
                 seed: int = 0):
    """`predict` through vLLM (continuous batching): the test pages in minutes on an L40S, not most of an hour of
    `generate` at batch 8. Greedy, the model's own prompt.txt and maxside.txt, the same loop guard. Prints pages/s
    and tokens/s, which is what a digitization job would pay for. --temperature 0.2 --seed 1 gives a second,
    independent read: where two reads of a page differ, one of them lost or invented text (JOURNAL 2026-12-13)."""
    import io, base64
    from vllm import LLM, SamplingParams
    _unpack()
    src = model if not model.startswith("ckpt:") else f"/ckpt/{model[5:]}"
    if model.startswith("ckpt:") and Path(src, "model").is_dir():
        src += "/model"
    maxside = _maxside(src)
    rows, items = _test_items(_prompt(src), maxside, limit or None, work)
    t0 = time.time()
    llm = LLM(model=src, dtype="bfloat16", max_model_len=8192, limit_mm_per_prompt={"image": 1},
              mm_processor_kwargs={"min_pixels": MIN_PIXELS, "max_pixels": maxside * maxside})

    def url(im):
        b = io.BytesIO()
        im.save(b, "PNG")
        return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
    msgs = [[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url(im)}},
                                          {"type": "text", "text": p}]}] for _, im, p in items]
    t1 = time.time()
    outs = llm.chat(msgs, SamplingParams(temperature=temperature, seed=seed, max_tokens=3500, repetition_penalty=1.0),
                    chat_template_kwargs={"enable_thinking": False})
    dt, toks = time.time() - t1, sum(len(o.outputs[0].token_ids) for o in outs)
    print(f"{len(items)} images, {toks} tokens in {dt:.0f}s: {len(items) / dt:.2f} pages/s, {toks / dt:.0f} tokens/s "
          f"(model load {t1 - t0:.0f}s)", flush=True)
    _write_preds(rows, {k: o.outputs[0].text for (k, _, _), o in zip(items, outs)}, f"/ckpt/preds/{name}")
    Path(f"/ckpt/preds/{name}/speed.json").write_text(json.dumps(
        {"model": model, "gpu": os.environ.get("LECTOR_PREDICT_GPU", "L40S"), "images": len(items), "tokens": toks,
         "seconds": dt, "load_seconds": t1 - t0, "maxside": maxside}))
    ckpt.commit()


# ---------------------------------------------------------------- training

GPU = os.environ.get("LECTOR_GPU", "H200")   # a 4B needs it: fp32 weights + AdamW peak at 97 GB (ft7). LECTOR_GPU=H100 for a 2B


@app.function(image=image, gpu=GPU, volumes=VOLS, timeout=6 * 3600)
def train(name: str = "ft1", epochs: float = 1.2, lr: float = 1e-5, vis_lr: float = 2e-6, accum: int = 16,
          n_lines: int = 1500, line_weight: float = 0.35, max_steps: int = 0, max_len: int = 6144,
          eval_after: bool = True, eval_every: int = 75, n_val_read: int = 24, base: str = BASE, prompt: str = "",
          maxside: int = 1600, bs: int = 1, seed: int = 0, stop_if: str = ""):
    """--prompt ckpt:ft5 trains on the prompt ft5 was trained on (its prompt.txt), so a run differs from ft5
    only where you mean it to (the 4B on ft5's data). The model is saved with its prompt.txt and maxside.txt.
    --maxside: pages are read at this longest side (ft1-ft6: 1280, a dense 1600s page then has 5 characters per
    visual token and a 1-2 px f/ſ crossbar). --bs: pages per forward pass (same-kind neighbours by length).
    --stop-if 225:0.0304 ends the run at the first validation check from step 225 on whose loss is above 0.0304
    (the last state is saved as usual): a stop rule nobody has to be awake for (ft7b ran $5 past its rule)."""
    import math
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, get_cosine_schedule_with_warmup

    torch.manual_seed(0)
    _unpack()
    pinned = Path(f"/ckpt/{prompt[5:]}/model/prompt.txt").read_text().strip() if prompt else None

    def page(mode):   # a pinned prompt keeps its own page part; the mode sentences are unchanged since ft2
        return pinned.removesuffix(prompts.MODE["diplomatic"]) + prompts.MODE[mode] if pinned else prompts.page(mode)
    proc = _processor(base, maxside)
    # fp32 master weights under bf16 autocast: pure-bf16 AdamW loses updates this small
    model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.float32, device_map="cuda",
                                                        attn_implementation="sdpa")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    # Qwen3.5-2B ships no generation_config, so generate stopped only at <|endoftext|> and read past the page
    # (ft4's val md_cer 2.55); the saved config carries this to mlx_vlm too
    model.generation_config.eos_token_id = [proc.tokenizer.convert_tokens_to_ids("<|im_end|>"), proc.tokenizer.eos_token_id]

    def pair(r, split):
        return {"img": f"{LOCAL}/pages/{split}/{r['work']}/{r['stem']}.jpg", "work": r["work"], "stem": r["stem"],
                "text": Path(f"{LOCAL}/pages/{split}/{r['work']}/{r['stem']}.md").read_text().strip(),
                "prompt": page(r["mode"])}
    items = [pair(r, "train") for r in _pages("train")]
    # what the model under-produces is rare in the targets: show it more often
    # ft3 showed continued-note pages 3x and Alvarez 2x. Since the new Franzelin book continued notes are no longer
    # rare (182 pages), and Alvarez's marginal anchors sit away from the printed note (JOURNAL, ft3 skips), so
    # repeating them taught the jumps. Now 2x and 1x.
    rare = [it for it in items if "⟦CONTINUED-NOTE⟧" in it["text"] or "⟦NOTE-CONTINUES⟧" in it["text"]]
    items += rare
    val = [pair(r, "val") for r in _pages("val")]
    lines = _lines(n_lines)
    print(f"{len(items)} pages ({len(rare)} oversampled) + {len(lines)} lines (w={line_weight}); {len(val)} val pages",
          flush=True)
    log = {"name": name, "train": [], "val": [], "epochs": []}

    def save_log():
        Path(f"/ckpt/{name}").mkdir(parents=True, exist_ok=True)
        Path(f"/ckpt/{name}/log.json").write_text(json.dumps(log))
        ckpt.commit()

    def val_loss():
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for it in val:
                enc = encode(it)
                if enc is not None:
                    tot += model(**enc.to("cuda")).loss.item()
                    n += 1
        model.train()
        return tot / max(1, n)

    def val_read():
        """Greedy read of the first n_val_read val pages (spread across works), scored strict and folded."""
        from lector.score import score_page, summarize
        model.eval()
        model.gradient_checkpointing_disable()
        model.config.use_cache = True
        pick = val[::max(1, len(val) // n_val_read)][:n_val_read]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gen = _generate(model, proc, [(i, _resize(Image.open(it["img"]), maxside), it["prompt"]) for i, it in enumerate(pick)],
                            bs=12)
        preds = [prompts.unloop(gen[i]).strip() for i in range(len(pick))]
        s_fold = summarize([score_page(it["text"], preds[i], folded=True) for i, it in enumerate(pick)])
        s_strict = summarize([score_page(it["text"], preds[i], folded=False) for i, it in enumerate(pick)])
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        return {"md_cer": s_fold["md_cer"], "md_cer_strict": s_strict["md_cer"], "cer_body": s_fold["cer_body"],
                "found": s_fold["found"], "omits": s_fold["omits"], "inserts": s_fold["inserts"],
                "fs": s_strict["fs"], "pages": len(pick)}

    def save(out):
        out.mkdir(parents=True, exist_ok=True)
        # an explicit state_dict skips the tied-weight dedup; a duplicate lm_head breaks mlx_vlm.convert
        sd, seen = {}, set()
        for k, v in model.state_dict().items():
            if v.data_ptr() not in seen:
                seen.add(v.data_ptr())
                sd[k] = v.to(torch.bfloat16)
        model.save_pretrained(out, safe_serialization=True, state_dict=sd)
        proc.save_pretrained(out)
        (out / "prompt.txt").write_text(page("diplomatic"))   # the prompt belongs to the model
        (out / "maxside.txt").write_text(str(maxside))        # and so does the size it reads at

    def encode(it):
        im = Image.open(it["img"]).convert("RGB")
        if it["prompt"] != prompts.LINE:
            im = _resize(im, maxside)
        prompt = proc.apply_chat_template(_messages(it["prompt"]), add_generation_prompt=True, enable_thinking=False)
        full = proc.apply_chat_template(_messages(it["prompt"], it["text"]), enable_thinking=False)
        assert full.startswith(prompt), (prompt[-80:], full[len(prompt) - 80:len(prompt) + 40])
        enc = proc(text=[full], images=[im], return_tensors="pt")
        p_ids = proc(text=[prompt], images=[im], return_tensors="pt")["input_ids"]
        n_prompt = p_ids.shape[1]
        assert torch.equal(enc["input_ids"][0, :n_prompt], p_ids[0]), "BPE boundary shifted across prompt/answer"
        labels = enc["input_ids"].clone()
        labels[:, :n_prompt] = -100
        if enc["input_ids"].shape[1] > max_len:
            return None
        enc["labels"] = labels
        return enc

    vis = [p for n, p in model.named_parameters() if "visual" in n and "merger" not in n]
    rest = [p for n, p in model.named_parameters() if not ("visual" in n and "merger" not in n)]
    opt = torch.optim.AdamW([{"params": rest, "lr": lr}, {"params": vis, "lr": vis_lr}], weight_decay=0.0,
                            betas=(0.9, 0.95))
    per_epoch = math.ceil((len(items) + len(lines)) / accum)
    steps = max_steps or math.ceil(per_epoch * epochs)
    sched = get_cosine_schedule_with_warmup(opt, max(1, steps // 30), steps)

    rnd = random.Random(seed)   # a continuation (--base /ckpt/ftN/model) takes another seed: a new page order
    order = []
    while len(order) < steps * accum:
        ep = items + lines
        rnd.shuffle(ep)
        order += ep
    def collate(encs):
        """Encoded samples -> one right-padded batch (image patches are a flat list, so they concatenate)."""
        if len(encs) == 1:
            return encs[0]
        n, pad = max(e["input_ids"].shape[1] for e in encs), proc.tokenizer.pad_token_id
        def padded(k, v):
            return torch.cat([torch.nn.functional.pad(e[k], (0, n - e[k].shape[1]), value=v) for e in encs])
        out = {"input_ids": padded("input_ids", pad), "attention_mask": padded("attention_mask", 0),
               "labels": padded("labels", -100)}
        for k in encs[0]:
            if k in out:
                continue
            if all(e[k].shape == e["input_ids"].shape for e in encs):   # any other per-token key (smoke7q crashed here)
                out[k] = padded(k, 0)
            else:
                out[k] = torch.cat([e[k] for e in encs])
        return out

    def step_batches(its):
        """One optimizer step's samples -> [(batch, weight, n samples)]: groups of `bs` by length, lines and pages
        apart (they weigh differently)."""
        encs = [(e, line_weight if it["prompt"] == prompts.LINE else 1.0) for it in its if (e := encode(it)) is not None]
        out = []
        for w in sorted({w for _, w in encs}):
            same = sorted((e for e, ww in encs if ww == w), key=lambda e: e["input_ids"].shape[1])
            out += [(collate(same[i:i + bs]), w, len(same[i:i + bs])) for i in range(0, len(same), bs)]
        return out

    # The processor (image decode, resize, patching, twice) ran between GPU steps; threads now keep it 3 steps ahead.
    from concurrent.futures import ThreadPoolExecutor
    pool, ahead = ThreadPoolExecutor(3), {}

    def prepared(step):
        for k in range(step, min(steps, step + 3)):
            if k not in ahead:
                ahead[k] = pool.submit(step_batches, order[k * accum:(k + 1) * accum])
        return ahead.pop(step).result()

    def settle():   # before a validation pass: `generate` changes the tokenizer's padding, which encoding threads share
        for f in list(ahead.values()):
            f.result()

    model.train()
    wall, seen, skipped, loss_acc = time.time(), 0, 0, 0.0
    log["val"].append({"step": 0, "loss": val_loss()})
    save_log()
    t0 = time.time()   # training time only: validation passes are kept out of s/sample (one killed ft5 at step 1)
    for step in range(steps):
        batch = prepared(step)
        n_step = sum(n for _, _, n in batch)
        skipped += accum - n_step
        w_sum = sum(w * n for _, w, n in batch)
        if not batch or w_sum <= 0:
            sched.step()
            continue
        for enc, w, n in batch:
            enc = enc.to("cuda")
            if seen == 0:   # the resize must hold under the processor's new kwargs
                print(f"first batch: {tuple(enc['input_ids'].shape)} tokens, image grid {enc.get('image_grid_thw')}", flush=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**enc).loss * (w * n / w_sum)
            loss.backward()
            loss_acc += loss.item()
            seen += n
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if step % 10 == 0 or step == steps - 1:
            el = time.time() - t0
            print(f"step {step + 1}/{steps} loss {loss_acc / (10 if step else 1):.4f} "
                  f"{el / max(1, seen):.2f}s/sample eta {el / (step + 1) * (steps - step - 1) / 60:.0f}min skipped {skipped} "
                  f"peak {torch.cuda.max_memory_allocated() / 1e9:.0f}GB",
                  flush=True)
            log["train"].append({"step": step + 1, "loss": loss_acc / (10 if step else 1)})
            loss_acc = 0.0
        if (step + 1) % eval_every == 0:
            settle()
            tv = time.time()
            log["val"].append({"step": step + 1, "loss": val_loss()})
            t0 += time.time() - tv
            print(f"val loss {log['val'][-1]['loss']:.4f}", flush=True)
            save_log()
            if stop_if and step + 1 >= int(stop_if.split(":")[0]) and log["val"][-1]["loss"] > float(stop_if.split(":")[1]):
                print(f"stop_if {stop_if}: stopping at step {step + 1}", flush=True)
                break
        if (step + 1) % per_epoch == 0 or step == steps - 1:
            settle()
            tv = time.time()
            ep = len(log["epochs"]) + 1
            save(Path(f"/ckpt/{name}/ep{ep}"))
            log["epochs"].append({"epoch": ep, "step": step + 1, "val_loss": val_loss(), **val_read()})
            t0 += time.time() - tv
            print(f"epoch {ep}: {log['epochs'][-1]}", flush=True)
            save_log()
    out = Path(f"/ckpt/{name}/model")   # the last epoch; an earlier one is /ckpt/<name>/ep<k>
    save(out)
    model.config.use_cache = True
    model.to(torch.bfloat16)   # training is over: bf16 generation is faster
    Path(f"/ckpt/{name}/train.json").write_text(json.dumps(
        {"base": base, "epochs": epochs, "lr": lr, "vis_lr": vis_lr, "accum": accum, "steps": steps,
         "pages": len(items), "lines": len(lines), "line_weight": line_weight, "val": len(val), "skipped": skipped,
         "maxside": maxside, "bs": bs, "seconds": time.time() - wall, "prompt": page("diplomatic")}, indent=1))
    ckpt.commit()
    if eval_after:
        model.eval()
        model.gradient_checkpointing_disable()
        _predict_test(model, proc, f"/ckpt/preds/{name}", prompt=page("diplomatic"), maxside=maxside)
        ckpt.commit()


# ---------------------------------------------------------------- local helpers

@app.local_entrypoint()
def upload(lines: bool = False):
    """data/pages -> /tars/pages.tar. --lines also re-sends the Rescribe line ground truth, which has not changed
    since ft1 and sits in an archive folder that tars at 5 KB/s (it cost 12 minutes before anyone looked, ft7)."""
    import subprocess
    import tarfile
    root = Path(__file__).resolve().parents[1]
    tars = root / "cache/tar"
    tars.mkdir(parents=True, exist_ok=True)
    # Tar only index.json and files referenced in it so retired cached scans are not uploaded.
    pages_root = root / "data/pages"
    ix = json.loads((pages_root / "index.json").read_text())
    with tarfile.open(tars / "pages.tar", "w") as tf:
        tf.add(pages_root / "index.json", arcname="pages/index.json")
        for r in ix:
            for ext in (".jpg", ".md"):
                rel = Path(r["split"]) / r["work"] / f"{r['stem']}{ext}"
                tf.add(pages_root / rel, arcname=str(Path("pages") / rel))
    if lines:
        gt = Path.home() / "Desktop/coding-projects/my-projects/_archive/latin-ocr/data/ground-truth/lat"  # Rescribe, CC-BY-SA
        subprocess.run(["tar", "-cf", tars / "lines.tar", "-C", gt, "gt-20210412"], check=True)
    for t in ("pages", "lines") if lines else ("pages",):
        subprocess.run(["modal", "volume", "put", "-f", "lector-data", str(tars / f"{t}.tar"), f"/tars/{t}.tar"],
                       check=True)


@app.local_entrypoint()
def curves(name: str):
    """The training log, as it stands, -> runs/<name>/log.json."""
    import subprocess
    d = Path(__file__).resolve().parents[1] / "runs" / name
    d.mkdir(parents=True, exist_ok=True)
    subprocess.run(["modal", "volume", "get", "--force", "lector-ckpt", f"{name}/log.json", "."], cwd=d, check=True)


@app.local_entrypoint()
def fetch(name: str, model: bool = False):
    """Predictions -> runs/<name>/; with --model also the checkpoint -> cache/ckpt/<name>/model."""
    import subprocess
    root = Path(__file__).resolve().parents[1]
    # `volume get <dir> .` writes <basename(dir)> under cwd; other forms flatten or misplace it
    (root / "runs").mkdir(exist_ok=True)
    subprocess.run(["modal", "volume", "get", "--force", "lector-ckpt", f"preds/{name}", "."], cwd=root / "runs",
                   check=True)
    if model:
        d = root / "cache/ckpt" / name
        d.mkdir(parents=True, exist_ok=True)
        subprocess.run(["modal", "volume", "get", "--force", "lector-ckpt", f"{name}/model", "."], cwd=d, check=True)


@app.function(image=modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub", "hf_xet")
              .add_local_python_source("lector"),   # this module imports lector at the top
              volumes={"/ckpt": ckpt}, secrets=[modal.Secret.from_name("huggingface")], timeout=3600)
def _publish(name: str, repo: str, card: str, tag: str):
    """/ckpt/<name>/model + card -> HF repo, tagged. The weights never touch the Mac."""
    from huggingface_hub import HfApi
    api = HfApi()   # HF_TOKEN from the Modal secret `huggingface`, which Julio creates
    api.create_repo(repo, exist_ok=True)
    d = Path(f"/ckpt/{name}/model")
    (d / "README.md").write_text(card)
    c = api.upload_folder(repo_id=repo, folder_path=d, commit_message=f"{repo.split('/')[1]} (run {name})")
    if tag:
        api.create_tag(repo, tag=tag, revision=c.oid, exist_ok=True)
    files = {s.rfilename: s.size for s in api.model_info(repo, files_metadata=True).siblings}
    missing = [f.name for f in d.iterdir() if files.get(f.name) != f.stat().st_size]
    assert not missing, f"not on the Hub (or wrong size): {missing}"
    print(f"{repo} @ {c.oid}: {len(files)} files, sizes match")


@app.local_entrypoint()
def publish(name: str, repo: str, card: str, tag: str = "v1"):
    """modal run cloud/vlm.py::publish --name ft6 --repo julioalonzom/lector-4b-v1 --card cache/hf-ft6/README.md"""
    _publish.remote(name, repo, Path(card).read_text(), tag)
