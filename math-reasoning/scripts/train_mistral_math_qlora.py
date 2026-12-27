#!/usr/bin/env python3
"""WDDM-Safe 4-bit NF4 Mixed CPT + Genuine-Think QLoRA Trainer & 5-Track Evaluator for Mistral 3 Reasoning Models.

Runs in `.venv_tf5` (transformers >= 5.0, Mistral3ForConditionalGeneration) on a single shared
16 GB WDDM display GPU (RTX 4080 SUPER) with mandatory WDDM safety rails:
  - hard worker VRAM cap (default <= 8,800 MiB via wddm_gpu_guard.py)
  - BELOW_NORMAL_PRIORITY_CLASS + periodic wddm_yield()
  - PagedAdamW8bit + gradient_checkpointing(use_reentrant=False)
  - logits_to_keep over target tokens only (saves ~1-2 GB VRAM per step)
  - fix_mistral_regex=True on AutoTokenizer (required for Ministral-3 ByteLevel tokenizer)

Supports v2 dual-mode records:
  - `mode == "cpt"`: Raw structured document `<s><prefix><target></s>` (NO `[INST]`/`[THINK]` chat tags!)
    so base weights deeply absorb OpenAI ATG/Synthetic Arithmetic Cohomology/Strong BSD, CC0 proofs, and
    Lean 4 WITHOUT lobotomizing Ministral-3's native `[THINK]...[/THINK]` reasoning policy.
  - `mode == "chat_think"`: Standard Ministral-3 chat template `[INST]...[/INST][THINK]<real analysis>[/THINK]<answer></s>`
    strictly on examples with real multi-step reasoning (clean M3 refutation audits + M5 multi-step chains).

Evaluates strictly zero-leakage Zero-Shot vs Ep 1 vs Ep 2 held-out token NLL & perplexity across all 5 tracks,
plus blind side-by-side Zero-Shot vs Fine-Tuned interactive `[INST]` generations (preserving visible `[THINK]`
and `[/THINK]` tags with Ministral-3's native sampling parameters and fixed seed).
"""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")

import argparse
import collections
import gc
import json
import math
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from wddm_gpu_guard import apply_wddm_guard, wddm_yield

import bitsandbytes as bnb
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoTokenizer, BitsAndBytesConfig, Mistral3ForConditionalGeneration


DOMAIN_PROBE_PROMPTS = [
    {
        "id": "probe::strong_bsd_sac",
        "track": "PROBE_domain_reasoning",
        "prompt": (
            "Explain the structural relationship between Synthetic Arithmetic Cohomology and the "
            "strong Birch--Swinnerton-Dyer leading-term formula for abelian varieties over number fields: "
            "what role do determinant / Weil-etale-style Euler characteristics, the Neron-Tate height pairing, "
            "and finiteness of the Tate-Shafarevich group play, and where do the main local-to-global "
            "comparison steps enter?"
        ),
    },
    {
        "id": "probe::atg_adelic_schanuel",
        "track": "PROBE_domain_reasoning",
        "prompt": (
            "In Arithmetic Tensor Geometry and simultaneous adelic comparison, explain how asymptotic tensor "
            "spectra, Strassen preorders, or adelic period comparisons constrain algebraic independence / "
            "transcendence (such as Schanuel-type statements) and what key positivity or spectral-point "
            "mechanism makes the comparison work."
        ),
    },
    {
        "id": "probe::f1_gct_p_vs_np",
        "track": "PROBE_domain_reasoning",
        "prompt": (
            "Analyze the conceptual connection between geometry over F_1 (or Lambda-rings / Borger's descent "
            "and absolute tensor geometry) and algebraic complexity barriers (Geometric Complexity Theory, "
            "VP vs VNP, and natural-proof / representation-theoretic multiplicity obstructions). What concrete "
            "obstruction blocks naive orbit-closure multiplicity approaches, and what kind of arithmetic or "
            "synthetic-cohomological invariant could bypass it?"
        ),
    },
]


def load_mistral3(model_dir: Path):
    tok = AutoTokenizer.from_pretrained(str(model_dir), fix_mistral_regex=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    qcfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = Mistral3ForConditionalGeneration.from_pretrained(
        str(model_dir),
        dtype=torch.bfloat16,
        device_map="cuda:0",
        quantization_config=qcfg,
        attn_implementation="sdpa",
        use_kernels=False,
    )
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.max_length = None
    return model, tok


def decode_preserving_think(tok, token_ids) -> str:
    """Decode generated tokens keeping [THINK] and [/THINK] tags visible, stripping only <s>/</s>/<pad>."""
    txt = tok.decode(token_ids, skip_special_tokens=False)
    for sp in ("<s>", "</s>", "<pad>"):
        txt = txt.replace(sp, "")
    return txt.strip()


def format_chat_prompt(tok, prompt_text: str, max_prompt_tokens: int = 480) -> str:
    body_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
    if len(body_ids) > max_prompt_tokens:
        prompt_text = tok.decode(body_ids[:max_prompt_tokens], skip_special_tokens=True)
    msgs = [{"role": "user", "content": prompt_text}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def encode_record(tok, item: dict, max_length: int = 1024, max_prompt_tokens: int = 480):
    mode = item.get("mode", "chat_think")
    bos = tok.bos_token or "<s>"
    eos = tok.eos_token or "</s>"

    if mode == "cpt":
        # Pure continued pretraining format: NO [SYSTEM_PROMPT]/[INST]/[THINK] override!
        p_ids = tok(bos + item["prompt"], add_special_tokens=False)["input_ids"]
        if len(p_ids) > max_prompt_tokens:
            p_ids = p_ids[:max_prompt_tokens]
        t_budget = max(128, max_length - len(p_ids))
        t_ids = tok(item["target"] + eos, add_special_tokens=False)["input_ids"][:t_budget]
        return p_ids + t_ids, len(p_ids)
    else:
        p_txt = format_chat_prompt(tok, item["prompt"], max_prompt_tokens=max_prompt_tokens)
        p_ids = tok(p_txt, add_special_tokens=False)["input_ids"]
        t_budget = max(160, max_length - len(p_ids))
        t_ids = tok(item["target"] + eos, add_special_tokens=False)["input_ids"][:t_budget]
        return p_ids + t_ids, len(p_ids)


@torch.inference_mode()
def eval_per_track_nll(model, tok, val_items: list[dict], tag: str, max_length: int = 1024, max_prompt_tokens: int = 480) -> dict:
    model.eval()
    prev_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = False
    t0 = time.perf_counter()

    by_tr_nll = collections.defaultdict(float)
    by_tr_tok = collections.defaultdict(int)
    by_tr_n = collections.Counter()
    tot_nll, tot_tok = 0.0, 0

    for idx, it in enumerate(val_items, 1):
        ids_list, p_len = encode_record(tok, it, max_length=max_length, max_prompt_tokens=max_prompt_tokens)
        if len(ids_list) <= p_len + 2:
            continue
        ids = torch.tensor([ids_list], dtype=torch.long, device="cuda:0")
        keep_n = int(ids.shape[1] - p_len) + 1
        out = model(input_ids=ids, use_cache=False, logits_to_keep=keep_n)
        shift_logits = out.logits[:, :-1, :].float()
        shift_labels = ids[:, -keep_n + 1 :]
        n_tok = int(shift_labels.numel())
        nll = float(torch.nn.functional.cross_entropy(
            shift_logits.reshape(-1, shift_logits.shape[-1]),
            shift_labels.reshape(-1),
            reduction="sum",
        ).cpu())
        tr = it["track"]
        by_tr_nll[tr] += nll
        by_tr_tok[tr] += n_tok
        by_tr_n[tr] += 1
        tot_nll += nll
        tot_tok += n_tok
        del ids, out, shift_logits, shift_labels
        if idx % 20 == 0:
            wddm_yield(0.05, empty_cache=True)

    torch.cuda.empty_cache()
    model.config.use_cache = prev_cache

    tracks = {}
    for tr in sorted(by_tr_tok.keys()):
        mean_nll = by_tr_nll[tr] / max(1, by_tr_tok[tr])
        tracks[tr] = {
            "n_records": by_tr_n[tr],
            "n_target_tokens": by_tr_tok[tr],
            "mean_nll": round(mean_nll, 4),
            "perplexity": round(math.exp(min(20.0, mean_nll)), 3),
        }
    ov_nll = tot_nll / max(1, tot_tok)
    mean_tr_nll = sum(v["mean_nll"] for v in tracks.values()) / max(1, len(tracks))
    res = {
        "overall_nll": round(ov_nll, 4),
        "overall_ppl": round(math.exp(min(20.0, ov_nll)), 3),
        "mean_track_nll": round(mean_tr_nll, 4),
        "mean_track_ppl": round(math.exp(min(20.0, mean_tr_nll)), 3),
        "total_target_tokens": tot_tok,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "by_track": tracks,
    }
    print(f"[{tag} EVAL] mean_track_nll={res['mean_track_nll']:.4f} (ppl={res['mean_track_ppl']:.3f}) | overall_nll={res['overall_nll']:.4f} (ppl={res['overall_ppl']:.3f}) | {res['elapsed_sec']}s", flush=True)
    for tr, sc in tracks.items():
        print(f"    {tr:28s} (n={sc['n_records']:3d}, tok={sc['n_target_tokens']:6d}): nll={sc['mean_nll']:.4f} ppl={sc['perplexity']:.3f}", flush=True)
    return res


@torch.inference_mode()
def generate_blind_samples(model, tok, sample_items: list[dict], max_new_tokens: int = 768, max_prompt_tokens: int = 480) -> list[dict]:
    """Generate interactive [INST] responses preserving [THINK]...[/THINK] using Ministral-3 native sampling."""
    model.eval()
    prev_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True
    out_rows = []
    for i, it in enumerate(sample_items):
        torch.manual_seed(20261227 + i)
        torch.cuda.manual_seed_all(20261227 + i)
        p_txt = format_chat_prompt(tok, it["prompt"], max_prompt_tokens=max_prompt_tokens)
        inp = tok(p_txt, return_tensors="pt", add_special_tokens=False).to("cuda:0")
        in_len = inp["input_ids"].shape[1]
        gen = model.generate(
            **inp,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.6,
            top_p=0.95,
            repetition_penalty=1.05,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        ans = decode_preserving_think(tok, gen[0][in_len:])
        has_open_think = "[THINK]" in ans
        has_closed_think = has_open_think and ("[/THINK]" in ans)
        think_chars = 0
        m = re.search(r"\[THINK\](.*?)\[/THINK\]", ans, re.S)
        if m:
            think_chars = len(m.group(1).strip())
        elif has_open_think:
            think_chars = len(ans.split("[THINK]", 1)[1].strip())
        out_rows.append({
            "id": it["id"],
            "track": it["track"],
            "prompt": it["prompt"][:700],
            "has_open_think": has_open_think,
            "has_closed_think": has_closed_think,
            "think_chars": think_chars,
            "total_chars": len(ans),
            "response": ans,
        })
        del inp, gen
        wddm_yield(0.08, empty_cache=True)
    model.config.use_cache = prev_cache
    return out_rows


def main():
    home = Path.home()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--data-dir", type=Path, required=True, help="Directory containing math_reasoning_v2 train.jsonl and val.jsonl")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--max-prompt-tokens", type=int, default=480)
    ap.add_argument("--max-train", type=int, default=0, help="0 = use all train records")
    ap.add_argument("--max-val", type=int, default=300, help="Balanced stratified val cap for per-epoch eval")
    ap.add_argument("--worker-cap-mib", type=int, default=8800)
    ap.add_argument("--cpt-only", action="store_true", help="Train strictly on mode=='cpt' records (ZERO [INST]/[THINK] tokens) to preserve native RL reasoning policy")
    ap.add_argument("--probe-max-tokens", type=int, default=1536, help="Max tokens for interactive [INST] blind probes")
    args = ap.parse_args()

    apply_wddm_guard(hard_worker_cap_mib=args.worker_cap_mib)
    rng = random.Random(20261227)
    torch.manual_seed(20261227)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_items = [json.loads(l) for l in (args.data_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_all = [json.loads(l) for l in (args.data_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert not ({x["group"] for x in train_items} & {x["group"] for x in val_all}), "Group leak!"

    if args.cpt_only:
        train_items = [x for x in train_items if x.get("mode") == "cpt"]

    if args.max_train > 0 and len(train_items) > args.max_train:
        if args.cpt_only:
            rng.shuffle(train_items)
            train_items = train_items[: args.max_train]
        else:
            # Preserve all chat_think items (M3 + M5) and proportionally sample CPT items so reasoning mix stays healthy
            ct_items = [x for x in train_items if x.get("mode") == "chat_think"]
            cpt_items = [x for x in train_items if x.get("mode") != "chat_think"]
            rng.shuffle(ct_items)
            rng.shuffle(cpt_items)
            keep_ct = ct_items[: min(len(ct_items), max(300, args.max_train // 4))]
            keep_cpt = cpt_items[: max(0, args.max_train - len(keep_ct))]
            train_items = keep_ct + keep_cpt
            rng.shuffle(train_items)

    # Stratified val slice across all tracks
    by_tr = collections.defaultdict(list)
    for r in val_all:
        by_tr[r["track"]].append(r)
    val_items = []
    per_tr = max(25, args.max_val // max(1, len(by_tr)))
    for tr, rows in sorted(by_tr.items()):
        rng.shuffle(rows)
        val_items.extend(rows[:per_tr])

    # Build 6 blind interactive [INST] probes: 3 concrete domain probes + 1 held-out M3 + 1 held-out M5 + 1 held-out M1
    blind_prompts = list(DOMAIN_PROBE_PROMPTS)
    for tr_key in ("M3_cc0_refutation_repair", "M5_real_reasoning_chains"):
        if by_tr.get(tr_key):
            blind_prompts.append(by_tr[tr_key][0])
    if by_tr.get("M1_openai_atg_sac_bsd"):
        m1_ex = next((x for x in by_tr["M1_openai_atg_sac_bsd"] if "Proof:" in x["prompt"]), by_tr["M1_openai_atg_sac_bsd"][0])
        blind_prompts.append({
            "id": m1_ex["id"],
            "track": m1_ex["track"],
            "prompt": "Prove the following mathematical statement carefully in LaTeX:\n\n" + m1_ex["prompt"],
        })

    print(
        f"[DATA] train={len(train_items)} (modes={dict(collections.Counter(x.get('mode') for x in train_items))}) | "
        f"val={len(val_items)} (tracks={dict(collections.Counter(x['track'] for x in val_items))})",
        flush=True,
    )
    model, tok = load_mistral3(args.model_dir)

    results = {
        "model_tag": args.model_tag,
        "n_train": len(train_items),
        "train_modes": dict(collections.Counter(x.get("mode") for x in train_items)),
        "n_val": len(val_items),
        "max_length": args.max_length,
        "lora_r": args.lora_r,
        "lr": args.lr,
    }

    # 1. Zero-shot baseline (per-track NLL/PPL + 6 blind interactive probes)
    results["zeroshot"] = eval_per_track_nll(model, tok, val_items, f"{args.model_tag} ZERO-SHOT", max_length=args.max_length, max_prompt_tokens=args.max_prompt_tokens)
    zs_samples = generate_blind_samples(model, tok, blind_prompts, max_new_tokens=args.probe_max_tokens, max_prompt_tokens=args.max_prompt_tokens)
    print(f"[ZERO-SHOT PROBES] open_think={sum(1 for x in zs_samples if x['has_open_think'])}/{len(zs_samples)} | closed_think={sum(1 for x in zs_samples if x['has_closed_think'])}/{len(zs_samples)} | mean_think_chars={sum(x['think_chars'] for x in zs_samples)//max(1,len(zs_samples))}", flush=True)

    # 2. Attach text-only LoRA (strictly excluding vision_tower AND avoiding prepare_model_for_kbit_training's +4.3 GB FP32 upcast of untied embed_tokens/lm_head!)
    for p in model.parameters():
        p.requires_grad = False
    model.enable_input_require_grads()
    lcfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=r".*language_model\.(?:model\.)?layers\.\d+\.(?:self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj)$",
    )
    model = get_peft_model(model, lcfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    tr_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    tot_p = sum(p.numel() for p in model.parameters())
    print(f"[LORA] {args.model_tag}: trainable={tr_p/1e6:.2f}M / {tot_p/1e6:.1f}M ({100*tr_p/tot_p:.2f}%)", flush=True)

    opt = bnb.optim.PagedAdamW8bit([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    steps_per_ep = math.ceil(len(train_items) / args.grad_accum)
    tot_steps = steps_per_ep * args.epochs
    warmup = max(10, int(0.06 * tot_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, tot_steps - warmup))))
    )

    best_nll = results["zeroshot"]["mean_track_nll"]
    best_dir = args.out_dir / "best"
    history = []
    t_tr = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    for ep in range(1, args.epochs + 1):
        model.train()
        model.config.use_cache = False
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        rng.shuffle(train_items)
        opt.zero_grad(set_to_none=True)
        losses, ooms = [], 0
        t_ep = time.perf_counter()
        for idx, it in enumerate(train_items, 1):
            ids_list, p_len = encode_record(tok, it, max_length=args.max_length, max_prompt_tokens=args.max_prompt_tokens)
            if len(ids_list) <= p_len + 2:
                continue
            ids = torch.tensor([ids_list], dtype=torch.long, device="cuda:0")
            keep_n = int(ids.shape[1] - p_len) + 1
            hit_oom = False
            try:
                out = model(input_ids=ids, use_cache=False, logits_to_keep=keep_n)
                shift_logits = out.logits[:, :-1, :].float()
                shift_labels = ids[:, -keep_n + 1 :]
                raw_loss = torch.nn.functional.cross_entropy(
                    shift_logits.reshape(-1, shift_logits.shape[-1]),
                    shift_labels.reshape(-1),
                )
                loss = raw_loss / args.grad_accum
                loss.backward()
                losses.append(float(raw_loss.detach().cpu()))
                del out, shift_logits, shift_labels, raw_loss, loss
            except torch.cuda.OutOfMemoryError:
                hit_oom = True
            del ids
            if hit_oom:
                ooms += 1
                opt.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                wddm_yield(0.15, empty_cache=True)
                continue
            if idx % args.grad_accum == 0 or idx == len(train_items):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            if idx % 200 == 0 or idx == len(train_items):
                al = sum(losses[-200:]) / max(1, len(losses[-200:]))
                print(f"  [EP {ep}/{args.epochs}] {idx:4d}/{len(train_items)} | loss={al:.4f} | ooms={ooms} | vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB | {time.perf_counter()-t_ep:.0f}s", flush=True)
            if idx % 6 == 0:
                wddm_yield(0.08, empty_cache=True)

        # Persist epoch checkpoint BEFORE evaluation!
        ep_dir = args.out_dir / f"ep{ep}"
        model.save_pretrained(str(ep_dir))
        print(f"  -> Saved checkpoint {ep_dir}", flush=True)
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        gc.collect()
        torch.cuda.empty_cache()

        sc_ep = eval_per_track_nll(model, tok, val_items, f"{args.model_tag} QLORA EP{ep}", max_length=args.max_length, max_prompt_tokens=args.max_prompt_tokens)
        history.append({"epoch": ep, "train_loss": round(sum(losses) / max(1, len(losses)), 4), "ooms": ooms, **sc_ep})
        if ep == 1 or sc_ep["mean_track_nll"] < best_nll:
            best_nll = sc_ep["mean_track_nll"]
            model.save_pretrained(str(best_dir))
            print(f"  -> Saved new best/ (mean_track_nll={best_nll:.4f}, ppl={math.exp(min(20.0, best_nll)):.3f})", flush=True)

    results["qlora_history"] = history
    results["train_sec"] = round(time.perf_counter() - t_tr, 1)
    results["peak_vram_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)

    # Generate blind side-by-side interactive [INST] samples preserving [THINK]...[/THINK]!
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    gc.collect()
    torch.cuda.empty_cache()
    ft_samples = generate_blind_samples(model, tok, blind_prompts, max_new_tokens=args.probe_max_tokens, max_prompt_tokens=args.max_prompt_tokens)
    results["probe_think_stats"] = {
        "zeroshot_open_think": sum(1 for x in zs_samples if x["has_open_think"]),
        "zeroshot_closed_think": sum(1 for x in zs_samples if x["has_closed_think"]),
        "zeroshot_mean_think_chars": sum(x["think_chars"] for x in zs_samples) // max(1, len(zs_samples)),
        "finetuned_open_think": sum(1 for x in ft_samples if x["has_open_think"]),
        "finetuned_closed_think": sum(1 for x in ft_samples if x["has_closed_think"]),
        "finetuned_mean_think_chars": sum(x["think_chars"] for x in ft_samples) // max(1, len(ft_samples)),
        "n_probes": len(ft_samples),
    }
    print(f"[FINETUNED PROBES] {results['probe_think_stats']}", flush=True)

    md_lines = [f"# Blind Side-by-Side Interactive Reasoning Probes: {args.model_tag} (Zero-Shot vs CPT+Think QLoRA)\n"]
    for z, f in zip(zs_samples, ft_samples):
        md_lines.append(f"## `{z['id']}` ({z['track']})\n")
        md_lines.append(f"**Prompt (excerpt):**\n```\n{z['prompt']}\n```\n")
        md_lines.append(f"### Zero-Shot (closed_think={z['has_closed_think']}, think_chars={z['think_chars']})\n{z['response']}\n")
        md_lines.append(f"### Fine-Tuned CPT+Think QLoRA (closed_think={f['has_closed_think']}, think_chars={f['think_chars']})\n{f['response']}\n---\n")
    (args.out_dir / "blind_generations.md").write_text("\n".join(md_lines), encoding="utf-8")

    audit_p = args.out_dir / "math_qlora_audit.json"
    audit_p.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[MATH QLORA COMPLETE] Saved -> {audit_p}", flush=True)


if __name__ == "__main__":
    main()
