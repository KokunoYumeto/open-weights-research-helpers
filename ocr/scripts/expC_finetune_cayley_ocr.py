"""Experiment C: ViT+LLM LoRA fine-tuning & evaluation for Cayley printed-math OCR.

Reuses the verified target_only_loss (logits_to_keep + chunked CE), dots.mocr rotary/SDPA
patches, and chandra-ocr-2 / Qwen3.5 Gated DeltaNet LoRA regex from train_lie_ocr_lora.py.

Trains on strictly alignment-verified, macro-expanded Cayley Vol. I pages (excluding bench10 & val12)
and evaluates on BOTH strictly held-out Vol. I bench10 AND unseen-volume Vol. II (pp. 1-12).
"""
import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
import types
from pathlib import Path

import torch
import torch.nn.functional as F_nn
from PIL import Image, ImageEnhance

sys.path.insert(0, r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\scripts")
from cayley_canon import canonicalize_for_scoring, extract_math_tokens, GREEK_PAT, lev_dist

BENCH10_PAGES = {1, 2, 3, 5, 8, 10, 13, 28, 32, 38}
VAL12_PAGES = {17, 35, 61, 74, 96, 129, 153, 196, 309, 395, 449, 525}

MODEL_PATHS = {
    "dots": r"F:\user\Documents\ag_reader\gemini\hf_models\dots-studio__dots.mocr",
    "chandra": r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\hf_models\datalab-to__chandra-ocr-2",
    "unimumer": r"F:\user\Documents\ag_reader\gemini\hf_models\phxember__Uni-MuMER-Qwen3.5-4B",
    "lighton3": r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\hf_models\lightonai__LightOnOCR-3-4B",
}

CAYLEY_PROMPT = (
    "Transcribe this 19th-century English mathematics book page (Arthur Cayley, "
    "Collected Mathematical Papers, Cambridge University Press) into faithful standard LaTeX.\n"
    "Rules:\n"
    "- Preserve all wording, spelling, punctuation, and italic emphasis faithfully.\n"
    "- Preserve every mathematical symbol exactly: Greek letters, primes (', '', '''), "
    "subscripts, superscripts, overlines (\\overline{...}), fractions (\\frac{...}{...}), "
    "determinants (\\begin{vmatrix}...\\end{vmatrix}), rectangular arrays/matrices, signs, and equation numbers.\n"
    "- Use standard LaTeX math (no custom undefined macros)."
)


def semantic_normalize(text: str) -> str:
    s = canonicalize_for_scoring(text)
    s = re.sub(r"_\{\s*([A-Za-z0-9']+)\s*\}", lambda m: f"_{m.group(1)}" if len(m.group(1)) == 1 else f"_{{{m.group(1)}}}", s)
    s = re.sub(r"\^\{\s*([A-Za-z0-9']+)\s*\}", lambda m: f"^{m.group(1)}" if len(m.group(1)) == 1 else f"^{{{m.group(1)}}}", s)
    s = s.replace("\\ ", " ")
    # Normalize common LaTeX accents to UTF-8 so \'e vs é is not penalized as an error
    accent_map = {r"\'e": "é", r"\`e": "è", r"\^e": "ê", r"\'a": "á", r"\`a": "à", r"\^o": "ô", r'\"o': "ö", r'\"u': "ü", r'\"a': "ä", r"\ae": "æ"}
    for k, v in accent_map.items():
        s = s.replace(k, v)

    def norm_math(m):
        delim = "$$" if m.group(0).startswith("$$") else "$"
        inner = m.group(1) if delim == "$$" else m.group(2)
        inner = re.sub(r"\s+", " ", inner).strip()
        inner = re.sub(r"\s*([=+\-*/,&^_(){}\[\]|;,:.])\s*", r"\1", inner)
        inner = re.sub(r"\s*\\\\\s*", r"\\\\", inner)
        inner = re.sub(r"(\\begin\{[^}]+\})\s+", r"\1", inner)
        inner = re.sub(r"\s+(\\end\{[^}]+\})", r"\1", inner)
        inner = re.sub(r"\\bar\{([^}]+)\}", r"\\overline{\1}", inner)
        return f"{delim}{inner}{delim}"

    s = re.sub(r"\$\$(.*?)\$\$|\$([^$]+)\$", norm_math, s)
    for _ in range(3):
        s = re.sub(r"(?<![\\A-Za-z_^])\{\s*([^{}]+?)\s*\}", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


def resize_image(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    if max(w, h) <= max_side:
        return img.convert("RGB")
    scale = max_side / float(max(w, h))
    return img.convert("RGB").resize((max(28, int(round(w * scale))), max(28, int(round(h * scale)))), Image.Resampling.LANCZOS)


def augment_image(img: Image.Image, rng: random.Random, max_side: int) -> Image.Image:
    lo = max(1120, max_side - 128)
    side = rng.choice([lo, max_side, max_side])
    img = resize_image(img, side)
    if rng.random() < 0.5:
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.95, 1.05))
    if rng.random() < 0.5:
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.95, 1.05))
    return img


def target_only_loss(model, inp: dict, labels: torch.Tensor, p_len: int) -> torch.Tensor:
    seq_len = int(labels.shape[1])
    t_len = seq_len - p_len
    assert t_len >= 1
    keep = t_len + 1
    out = model(**inp, use_cache=False, logits_to_keep=keep)
    shift_logits = out.logits[:, :-1, :].contiguous()
    shift_labels = labels[:, p_len:].contiguous()
    vocab = shift_logits.shape[-1]
    flat_l = shift_logits.view(-1, vocab)
    flat_y = shift_labels.view(-1)
    chunk = 256
    loss_sum = None
    for s in range(0, t_len, chunk):
        e = min(t_len, s + chunk)
        c_loss = F_nn.cross_entropy(flat_l[s:e].float(), flat_y[s:e], ignore_index=-100, reduction="sum")
        loss_sum = c_loss if loss_sum is None else (loss_sum + c_loss)
    n_valid = int((flat_y != -100).sum().item())
    return loss_sum / max(1, n_valid)


def load_base_model(kind: str, load_4bit: bool):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor, BitsAndBytesConfig

    bnb_cfg = None
    if load_4bit:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    mpath = MODEL_PATHS[kind]
    if kind == "dots":
        if "flash_attn" not in sys.modules:
            fa = types.ModuleType("flash_attn")
            fa.flash_attn_varlen_func = None
            sys.modules["flash_attn"] = fa
        cfg = AutoConfig.from_pretrained(mpath, trust_remote_code=True)
        cfg.attn_implementation = "sdpa"
        if hasattr(cfg, "vision_config") and cfg.vision_config is not None:
            cfg.vision_config.attn_implementation = "sdpa"
        processor = AutoProcessor.from_pretrained(mpath, trust_remote_code=True)
        kwargs = dict(config=cfg, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True, attn_implementation="sdpa")
        if bnb_cfg is not None:
            kwargs["quantization_config"] = bnb_cfg
        model = AutoModelForCausalLM.from_pretrained(mpath, **kwargs)

        v_head_dim = cfg.vision_config.embed_dim // cfg.vision_config.num_attention_heads
        rot_dim = v_head_dim // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rot_dim, 2, dtype=torch.float32, device=model.device) / rot_dim))
        model.vision_tower.rotary_pos_emb.inv_freq.copy_(inv_freq)

        def _fast_sdpa_fwd(self, hidden_states, cu_seqlens, rotary_pos_emb=None):
            seq_length = hidden_states.shape[0]
            q, k, v = self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
            mod = sys.modules[type(self).__module__]
            q = mod.apply_rotary_pos_emb_vision(q.unsqueeze(0), rotary_pos_emb).squeeze(0)
            k = mod.apply_rotary_pos_emb_vision(k.unsqueeze(0), rotary_pos_emb).squeeze(0)
            q, k, v = q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
            if len(cu_seqlens) == 2:
                out = F_nn.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0)
            else:
                mask = torch.zeros([1, 1, seq_length, seq_length], device=q.device, dtype=torch.bool)
                for i in range(1, len(cu_seqlens)):
                    mask[..., cu_seqlens[i - 1] : cu_seqlens[i], cu_seqlens[i - 1] : cu_seqlens[i]] = True
                out = F_nn.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)
            return self.proj(out.squeeze(0).transpose(0, 1).reshape(seq_length, -1))

        for blk in model.vision_tower.blocks:
            blk.attn.forward = types.MethodType(_fast_sdpa_fwd, blk.attn)
        return model, processor, mpath

    if kind in ("chandra", "unimumer", "lighton3"):
        from transformers import AutoModelForImageTextToText

        processor = AutoProcessor.from_pretrained(mpath)
        kwargs = dict(dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa", use_kernels=False)
        if bnb_cfg is not None:
            kwargs["quantization_config"] = bnb_cfg
        model = AutoModelForImageTextToText.from_pretrained(mpath, **kwargs)
        return model, processor, mpath

    raise ValueError(kind)


def get_lora_target_regex(kind: str, tune_vit_top: bool = True) -> str:
    if kind == "dots":
        if tune_vit_top:
            return r".*(?:model\.layers\.\d+\.(?:self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj)|vision_tower\.merger\.mlp\.[02]|vision_tower\.blocks\.(?:3[4-9]|4[01])\.(?:attn\.(?:qkv|proj)|mlp\.fc[123]))$"
        return r".*(?:model\.layers\.\d+\.(?:self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj)|vision_tower\.merger\.mlp\.[02])$"
    if kind in ("chandra", "unimumer", "lighton3"):
        if tune_vit_top:
            return r".*(?:language_model\.layers\.\d+\.(?:self_attn\.(?:q|k|v|o)_proj|linear_attn\.(?:in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)|mlp\.(?:gate|up|down)_proj)|visual\.merger\.linear_fc[12]|visual\.blocks\.(?:1[6-9]|2[0-3])\.(?:attn\.(?:qkv|proj)|mlp\.linear_fc[12]))$"
        return r".*(?:language_model\.layers\.\d+\.(?:self_attn\.(?:q|k|v|o)_proj|linear_attn\.(?:in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)|mlp\.(?:gate|up|down)_proj)|visual\.merger\.linear_fc[12])$"
    raise ValueError(kind)


def build_train_inputs(kind: str, processor, pil: Image.Image, prompt_text: str, target_text: str):
    user_msg = {"role": "user", "content": [{"type": "image", "image": pil}, {"type": "text", "text": prompt_text}]}
    if kind == "dots":
        from qwen_vl_utils import process_vision_info

        p_txt = processor.apply_chat_template([user_msg], tokenize=False, add_generation_prompt=True)
        f_txt = p_txt + target_text + "<|endofassistant|>"
        imgs, vids = process_vision_info([user_msg])
        p_inp = processor(text=[p_txt], images=imgs, videos=vids, padding=True, return_tensors="pt")
        f_inp = processor(text=[f_txt], images=imgs, videos=vids, padding=True, return_tensors="pt")
        f_inp.pop("mm_token_type_ids", None)
        p_len = int(p_inp["input_ids"].shape[1])
        labels = f_inp["input_ids"].clone()
        labels[:, :p_len] = -100
        return dict(f_inp), labels, p_len

    p_txt = processor.apply_chat_template([user_msg], tokenize=False, add_generation_prompt=True)
    f_txt = p_txt + target_text + "<|im_end|>\n"
    p_inp = processor(text=[p_txt], images=[pil], padding=True, return_tensors="pt")
    f_inp = processor(text=[f_txt], images=[pil], padding=True, return_tensors="pt")
    p_len = int(p_inp["input_ids"].shape[1])
    labels = f_inp["input_ids"].clone()
    labels[:, :p_len] = -100
    return dict(f_inp), labels, p_len


def generate_one(kind: str, model, processor, pil: Image.Image, prompt_text: str, max_new_tokens: int, max_time: float = 300.0):
    user_msg = {"role": "user", "content": [{"type": "image", "image": pil}, {"type": "text", "text": prompt_text}]}
    t0 = time.perf_counter()
    if kind == "dots":
        from qwen_vl_utils import process_vision_info

        txt = processor.apply_chat_template([user_msg], tokenize=False, add_generation_prompt=True)
        imgs, vids = process_vision_info([user_msg])
        inputs = processor(text=[txt], images=imgs, videos=vids, padding=True, return_tensors="pt")
        inputs.pop("mm_token_type_ids", None)
        inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        eos_ids = set()
        for cand in (
            getattr(processor.tokenizer, "eos_token_id", None),
            getattr(model.config, "eos_token_id", None),
            processor.tokenizer.convert_tokens_to_ids("<|endofassistant|>"),
            processor.tokenizer.convert_tokens_to_ids("<|endoftext|>"),
        ):
            if isinstance(cand, int) and cand >= 0:
                eos_ids.add(cand)
            elif isinstance(cand, (list, tuple)):
                eos_ids.update(int(x) for x in cand if isinstance(x, int) and x >= 0)
        gen_toks = []
        with torch.inference_mode():
            out = model(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                image_grid_thw=inputs["image_grid_thw"],
                attention_mask=inputs["attention_mask"],
                use_cache=True,
            )
            nxt = int(out.logits[0, -1].argmax())
            pkv = out.past_key_values
            for _ in range(max_new_tokens):
                if nxt in eos_ids:
                    break
                gen_toks.append(nxt)
                n_g = len(gen_toks)
                if n_g >= 48:
                    # Catch period-1..4 repeating token loops (e.g. \qquad, \ldots) immediately
                    looped = False
                    for per in (1, 2, 3, 4):
                        span = per * 16
                        if n_g >= span:
                            pat = gen_toks[-per:]
                            if gen_toks[-span:] == pat * 16:
                                looped = True
                                break
                    if looped:
                        break
                out = model(
                    input_ids=torch.tensor([[nxt]], device=model.device, dtype=torch.long),
                    past_key_values=pkv,
                    use_cache=True,
                )
                nxt = int(out.logits[0, -1].argmax())
                pkv = out.past_key_values
        dt = time.perf_counter() - t0
        raw = processor.tokenizer.decode(gen_toks, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        del inputs, out, pkv
        torch.cuda.empty_cache()
        return raw, dt, len(gen_toks)

    p_txt = processor.apply_chat_template([user_msg], tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[p_txt], images=[pil], padding=True, return_tensors="pt")
    inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
    in_len = int(inputs["input_ids"].shape[1])
    eos_ids = []
    for cand in (
        getattr(model.generation_config, "eos_token_id", None),
        getattr(processor.tokenizer, "eos_token_id", None),
        processor.tokenizer.convert_tokens_to_ids("<|im_end|>"),
        processor.tokenizer.convert_tokens_to_ids("<|endoftext|>"),
    ):
        if isinstance(cand, int) and cand >= 0 and cand not in eos_ids:
            eos_ids.append(cand)
        elif isinstance(cand, (list, tuple)):
            for x in cand:
                if isinstance(x, int) and x >= 0 and x not in eos_ids:
                    eos_ids.append(x)
    with torch.inference_mode():
        gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=eos_ids or None, max_time=max_time)
    dt = time.perf_counter() - t0
    new_ids = gen_ids[:, in_len:]
    raw = processor.batch_decode(new_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    n_tok = int(new_ids.shape[1])
    del inputs, gen_ids, new_ids
    torch.cuda.empty_cache()
    return raw, dt, n_tok


def eval_split(kind, model, processor, items, out_dir: Path, max_side: int, max_new_tokens: int):
    from collections import Counter

    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    per_page = []
    tot_ed = tot_len = tot_gref = tot_gerr = tot_wmatch = tot_wref = 0
    tot_deltas = Counter()

    for i, it in enumerate(items, 1):
        pil = resize_image(Image.open(it["image"]), max_side)
        raw, dt, n_tok = generate_one(kind, model, processor, pil, CAYLEY_PROMPT, max_new_tokens)
        key = f"v{it['vol']:02d}_p{it['page']:03d}"
        (out_dir / f"{key}.tex").write_text(raw.strip() + "\n", encoding="utf-8")

        gold_raw = Path(it["tex"]).read_text(encoding="utf-8")
        g = semantic_normalize(gold_raw)
        h = semantic_normalize(raw)
        ed = lev_dist(g, h)
        tot_ed += ed
        tot_len += len(g)

        gg = Counter(GREEK_PAT.findall(g))
        hg = Counter(GREEK_PAT.findall(h))
        g_ref = sum(gg.values())
        g_err = sum((gg - hg).values()) + sum((hg - gg).values())
        tot_gref += g_ref
        tot_gerr += g_err

        gm = extract_math_tokens(g)
        hm = extract_math_tokens(h)
        deltas = {k: abs(gm[k] - hm[k]) for k in gm}
        for k, v in deltas.items():
            tot_deltas[k] += v

        def words(s):
            return re.findall(r"[a-z]{2,}", re.sub(r"\\[A-Za-z]+", " ", s).lower())

        gw, hw = Counter(words(g)), Counter(words(h))
        wm = sum((gw & hw).values())
        tot_wmatch += wm
        tot_wref += sum(gw.values())

        rec = {
            "key": key, "vol": it["vol"], "page": it["page"],
            "sec": round(dt, 2), "tok": n_tok,
            "sem_cer": round(ed / max(1, len(g)), 4),
            "word_rec": round(wm / max(1, sum(gw.values())), 4),
            "greek_err": g_err, "greek_ref": g_ref,
            "deltas": deltas,
        }
        per_page.append(rec)
        print(f"  [EVAL {i:2d}/{len(items)}] {key} | {dt:5.1f}s {n_tok:4d}tok | sem_cer={rec['sem_cer']*100:5.2f}% | w_rec={rec['word_rec']*100:5.1f}% | greek={g_err}/{g_ref}", flush=True)

    summary = {
        "n_pages": len(items),
        "avg_sec_per_page": round(sum(r["sec"] for r in per_page) / max(1, len(per_page)), 2),
        "peak_vram_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "peak_vram_res_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
        "sem_cer": round(tot_ed / max(1, tot_len), 4),
        "word_rec": round(tot_wmatch / max(1, tot_wref), 4),
        "greek_err": tot_gerr,
        "greek_ref": tot_gref,
        "math_deltas": dict(tot_deltas),
        "per_page": per_page,
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== SPLIT SUMMARY ({out_dir.name}): sem_cer={summary['sem_cer']*100:.2f}% | w_rec={summary['word_rec']*100:.2f}% | greek={tot_gerr}/{tot_gref} | avg={summary['avg_sec_per_page']}s/pg ===", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-kind", required=True, choices=["dots", "chandra", "unimumer"])
    ap.add_argument("--data-root", default=r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\data\cayley_full_canon")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--max-train", type=int, default=300)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--vit-lr-scale", type=float, default=0.35)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--max-side", type=int, default=1536)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--tune-vit-top", action="store_true")
    ap.add_argument("--eval-only-adapter", default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    data_root = Path(args.data_root)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    train_all = json.loads((data_root / "v1_train_full.json").read_text(encoding="utf-8"))
    val_items = json.loads((data_root / "v1_val12.json").read_text(encoding="utf-8"))
    bench10 = json.loads((data_root / "v1_bench10.json").read_text(encoding="utf-8"))
    v2_test = json.loads((data_root / "v2_unseen_test.json").read_text(encoding="utf-8"))

    # Strict zero-leakage assertions!
    tr_pages = {(x["vol"], x["page"]) for x in train_all}
    for x in bench10 + val_items + v2_test:
        assert (x["vol"], x["page"]) not in tr_pages, f"LEAKAGE DETECTED: {x['vol']}:{x['page']}"

    # Filter out super-long (>4500 char) outlier pages if any to keep 16 GB VRAM rock-solid
    train_pool = []
    for x in train_all:
        txt = Path(x["tex"]).read_text(encoding="utf-8")
        if 150 <= len(txt) <= 4500:
            x["target"] = txt.strip()
            train_pool.append(x)
    for x in val_items:
        x["target"] = Path(x["tex"]).read_text(encoding="utf-8").strip()

    rng = random.Random(args.seed)
    rng.shuffle(train_pool)
    train_items = train_pool[: args.max_train]
    print(f"[DATA] train={len(train_items)} (pool={len(train_pool)}) | val12={len(val_items)} | bench10={len(bench10)} | v2_unseen={len(v2_test)}", flush=True)

    if args.eval_only_adapter:
        from peft import PeftModel
        model, processor, _ = load_base_model(args.model_kind, args.load_4bit)
        if args.eval_only_adapter != "NONE":
            model = PeftModel.from_pretrained(model, args.eval_only_adapter)
        eval_split(args.model_kind, model, processor, bench10, run_dir / "eval_bench10", args.max_side, args.max_new_tokens)
        if v2_test:
            eval_split(args.model_kind, model, processor, v2_test, run_dir / "eval_v2_unseen", args.max_side, args.max_new_tokens)
        return

    from peft import LoraConfig, PeftModel, get_peft_model

    model, processor, mpath = load_base_model(args.model_kind, args.load_4bit)
    for p in model.parameters():
        p.requires_grad_(False)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if args.model_kind == "dots" and args.tune_vit_top:
        model.vision_tower.gradient_checkpointing = True
    model.enable_input_require_grads()

    lcfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=get_lora_target_regex(args.model_kind, tune_vit_top=args.tune_vit_top),
    )
    model = get_peft_model(model, lcfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p = sum(p.numel() for p in model.parameters())
    print(f"[LORA] {args.model_kind}: trainable={trainable/1e6:.2f}M / {total_p/1e6:.1f}M ({100*trainable/total_p:.2f}%)", flush=True)

    vit_params = [p for n, p in model.named_parameters() if p.requires_grad and (".visual.blocks." in n or ".vision_tower.blocks." in n)]
    other_params = [p for n, p in model.named_parameters() if p.requires_grad and not (".visual.blocks." in n or ".vision_tower.blocks." in n)]
    if vit_params and args.vit_lr_scale != 1.0:
        opt = torch.optim.AdamW([{"params": other_params, "lr": args.lr}, {"params": vit_params, "lr": args.lr * args.vit_lr_scale}], weight_decay=0.01)
    else:
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)

    steps_per_ep = math.ceil(len(train_items) / args.grad_accum)
    total_steps = steps_per_ep * args.epochs
    warmup_steps = max(5, int(0.08 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warmup_steps if s < warmup_steps else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup_steps) / max(1, total_steps - warmup_steps)))),
    )

    def eval_val_loss():
        model.eval()
        losses = []
        with torch.inference_mode():
            for it in val_items:
                pil = resize_image(Image.open(it["image"]), args.max_side)
                inp, labels, p_len = build_train_inputs(args.model_kind, processor, pil, CAYLEY_PROMPT, it["target"])
                inp = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inp.items()}
                labels = labels.to(model.device)
                lv = target_only_loss(model, inp, labels, p_len)
                losses.append(float(lv.detach().cpu()))
                del inp, labels, lv
        torch.cuda.empty_cache()
        return sum(losses) / max(1, len(losses))

    torch.cuda.reset_peak_memory_stats()
    v0 = eval_val_loss()
    print(f"[EP 0] val_loss={v0:.4f} | vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
    best_val = v0
    best_dir = run_dir / "best"
    history = [{"epoch": 0, "val_loss": round(v0, 4)}]
    opt_step = 0
    t_start = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train_items)))
        rng.shuffle(order)
        opt.zero_grad(set_to_none=True)
        ep_losses = []
        ooms = 0
        t_ep = time.perf_counter()

        for idx_i, pos in enumerate(order, 1):
            it = train_items[pos]
            pil = augment_image(Image.open(it["image"]), rng, args.max_side)
            inp, labels, p_len = build_train_inputs(args.model_kind, processor, pil, CAYLEY_PROMPT, it["target"])
            loss = None
            try:
                inp = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inp.items()}
                labels = labels.to(model.device)
                raw_loss = target_only_loss(model, inp, labels, p_len)
                loss = raw_loss / args.grad_accum
                loss.backward()
                ep_losses.append(float(raw_loss.detach().cpu()))
                del raw_loss
            except torch.cuda.OutOfMemoryError:
                ooms += 1
                print(f"  [OOM] ep {ep} p.{it['page']} — skipping", flush=True)
                opt.zero_grad(set_to_none=True)
            finally:
                del inp, labels
                if loss is not None:
                    del loss
                gc.collect()
                torch.cuda.empty_cache()

            if (idx_i % args.grad_accum == 0) or (idx_i == len(order)):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1

            if idx_i % 30 == 0 or idx_i == len(order):
                avg_l = sum(ep_losses[-30:]) / max(1, len(ep_losses[-30:]))
                print(f"  [EP {ep}/{args.epochs}] {idx_i:3d}/{len(order)} | step={opt_step:3d} | lr={sched.get_last_lr()[0]:.2e} | loss={avg_l:.4f} | vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB | {time.perf_counter()-t_ep:.0f}s", flush=True)

        vl = eval_val_loss()
        dt_ep = time.perf_counter() - t_ep
        tr_l = sum(ep_losses) / max(1, len(ep_losses))
        history.append({"epoch": ep, "train_loss": round(tr_l, 4), "val_loss": round(vl, 4), "sec": round(dt_ep, 1), "ooms": ooms})
        print(f"[EP {ep} DONE] train={tr_l:.4f} | val={vl:.4f} | {dt_ep:.1f}s | ooms={ooms}", flush=True)
        if ep == 1 or vl < best_val:
            best_val = vl
            model.save_pretrained(str(best_dir))
            print(f"  -> Saved new best/ (val={best_val:.4f})", flush=True)

    summary = {
        "model_kind": args.model_kind,
        "model_path": mpath,
        "quantization": "4-bit NF4" if args.load_4bit else "bf16",
        "n_train": len(train_items),
        "n_val": len(val_items),
        "epochs": args.epochs,
        "lora_r": args.lora_r,
        "tune_vit_top": args.tune_vit_top,
        "best_val_loss": round(best_val, 4),
        "total_train_sec": round(time.perf_counter() - t_start, 1),
        "peak_vram_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "history": history,
    }
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Reload best and evaluate on strictly held-out Vol.1 bench10 AND unseen Vol.2!
    del model, opt, sched
    gc.collect()
    torch.cuda.empty_cache()

    base_m, processor, _ = load_base_model(args.model_kind, args.load_4bit)
    best_m = PeftModel.from_pretrained(base_m, str(best_dir))
    best_m.eval()
    b10_res = eval_split(args.model_kind, best_m, processor, bench10, run_dir / "eval_bench10", args.max_side, args.max_new_tokens)
    v2_res = eval_split(args.model_kind, best_m, processor, v2_test, run_dir / "eval_v2_unseen", args.max_side, args.max_new_tokens) if v2_test else None
    summary["eval_bench10"] = {k: v for k, v in b10_res.items() if k != "per_page"}
    if v2_res:
        summary["eval_v2_unseen"] = {k: v for k, v in v2_res.items() if k != "per_page"}
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[ALL COMPLETE] {run_dir}", flush=True)


if __name__ == "__main__":
    main()
