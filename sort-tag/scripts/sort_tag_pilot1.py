#!/usr/bin/env python3
"""Sort/Tag Pilot #1: Zero-Shot vs QLoRA Benchmarking & Corpus Tagging (Apache-2.0 Qwen3-14B 4-bit NF4).

Strictly leak-free evaluation on Fable Hunch Lineages (1,608 verified CC0 records across 5 training views):
  - Strips ALL label/metadata fields (orthogonal_tags, verdict, check_tier, epistemic_label, view, task_type)
    from the input prompt so the model predicts orthogonal axes strictly from visible written mathematical
    context, argument narrative, and outcome text.
  - Strict entity-level split (85% train / 15% holdout by source hunch/claim/thread ID — zero leakage).
  - Benchmarks Zero-Shot vs Fine-Tuned 4-bit QLoRA (sort_tag_v1) on exact per-axis Micro-F1 and Macro-F1
    across 7 orthogonal semantic axes (domain, stage, role, epistemic, verdict, check, training).
  - Tags the Stage 0 audited public_cc0_safe starter corpus (public_cc0_safe.jsonl) using the fine-tuned
    Apache-2.0 model, enforcing conservative default rules (never fabricating verdict:* without primary evidence).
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
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

AXES = ("domain", "stage", "role", "epistemic", "verdict", "check", "training")
SINGLE_VAL_AXES = {"domain", "epistemic", "verdict", "check"}


def load_schema(schema_path: Path) -> dict[str, list[str]]:
    sc = json.loads(schema_path.read_text(encoding="utf-8"))
    return {ax: sc["axes"][ax] for ax in AXES}


def strip_label_text(rec: dict) -> str:
    """Build strictly label-free plain-text representation across all 5 Fable training_views schemas.
    Strictly excludes all target/label metadata (verdict, actual_verdict, epistemic_label,
    stated_epistemic_label, check_tier, check_type, is_real_independent_check, calibration_outcome,
    statement_status, orthogonal_tags, view, task_type).
    """
    parts = []
    ic = rec.get("input_context") or {}
    if isinstance(ic, dict):
        for k in (
            "title", "topic", "work_title", "work_context", "category", "kind",
            "statement", "old_statement", "original_claim", "target_claim", "proof_text",
            "competing_positions", "heuristic_why", "smallest_test", "refutation_criterion",
            "kill_criterion", "how", "check_type_description",
        ):
            v = ic.get(k)
            if v:
                s = json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v
                if s.strip():
                    parts.append(f"{k}: {s.strip()}")
    elif isinstance(ic, str):
        parts.append(f"context: {ic.strip()}")

    ra = rec.get("reasoning_or_action") or {}
    if isinstance(ra, dict):
        steps = ra.get("argument_steps")
        if isinstance(steps, list) and steps:
            for st in steps[:4]:
                if isinstance(st, dict):
                    hd = st.get("heading") or ""
                    nar = st.get("narrative") or ""
                    parts.append(f"step ({hd}): {nar}".strip())
        for k in ("audit_finding", "scope", "relation", "how", "consult_and_notes", "deciding_test", "recorded_result", "event_kind", "where", "downstream_runs"):
            v = ra.get(k)
            if v:
                s = json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v
                if s.strip():
                    parts.append(f"{k}: {s.strip()}")
    elif isinstance(ra, str):
        parts.append(f"reasoning: {ra.strip()}")

    ot = rec.get("outcome_or_target") or {}
    if isinstance(ot, dict):
        for k in ("plain_english_summary", "new_statement", "repair_or_counterexample_summary", "resolution", "resolution_summary", "outcome", "mitigation_or_outcome", "tomes_linked", "tome_labels"):
            v = ot.get(k)
            if v:
                s = json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v
                if s.strip():
                    parts.append(f"{k}: {s.strip()}")
    elif isinstance(ot, str):
        parts.append(f"outcome: {ot.strip()}")

    raw = "\n".join(parts).strip()
    # Scrub any explicit schema tag literals if present in narrative
    raw = re.sub(r"\b(?:stage|role|epistemic|verdict|check|domain|training|rights):[A-Za-z0-9_]+\b", "[TAG]", raw)
    return raw[:1400]


def extract_gold_axes(rec: dict, valid_vocab: dict[str, set[str]]) -> dict[str, list[str]]:
    out = {ax: [] for ax in AXES}
    for t in (rec.get("orthogonal_tags") or []):
        if ":" not in t:
            continue
        ax, _ = t.split(":", 1)
        if ax in valid_vocab and t in valid_vocab[ax] and t not in out[ax]:
            out[ax].append(t)
    for ax in AXES:
        out[ax].sort()
    return out


def entity_group_key(rec: dict) -> str:
    ic = rec.get("input_context") or {}
    if isinstance(ic, dict):
        for k in ("hunch_id", "old_id", "original_id", "target_id", "disagreement_id", "queue_id"):
            if ic.get(k):
                return str(ic[k])
    rid = str(rec.get("record_id") or "")
    m = re.match(r"TV\d+-(.+)", rid)
    return m.group(1) if m else rid


def build_prompt(text: str, schema_axes: dict[str, list[str]]) -> str:
    vocab_lines = []
    for ax in AXES:
        vals = ", ".join(v.split(":", 1)[1] for v in schema_axes[ax])
        vocab_lines.append(f"- {ax}: [{vals}]")
    vocab_block = "\n".join(vocab_lines)
    return (
        "Classify the following collaborative mathematical research record into orthogonal tags using ONLY the allowed values below.\n"
        "Return a single valid JSON object mapping each axis to a list of exact '<axis>:<value>' strings (1 value for domain, epistemic, verdict, check; 1-3 values for stage, role, training).\n"
        "Never guess an unsupported verification tier or proved verdict: if no explicit check or resolution appears in the text, use 'check:T0_unchecked' and 'verdict:routed_pending_claim_audit' (or 'verdict:not_applicable_ops_record' for pure status/inventory logs).\n\n"
        f"Allowed vocabulary:\n{vocab_block}\n\n"
        f"Record:\n{text}\n\nJSON:"
    )


def parse_pred_json(raw: str, valid_vocab: dict[str, set[str]]) -> dict[str, list[str]]:
    out = {ax: [] for ax in AXES}
    # Strip <think>...</think> blocks if model emitted any
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.S)
    if not m:
        return out
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return out
    if not isinstance(obj, dict):
        return out
    for ax in AXES:
        vals = obj.get(ax, [])
        if isinstance(vals, str):
            vals = [vals]
        if not isinstance(vals, list):
            continue
        for v in vals:
            if not isinstance(v, str):
                continue
            v = v.strip()
            if not v.startswith(ax + ":"):
                v = f"{ax}:{v}"
            if v in valid_vocab[ax] and v not in out[ax]:
                out[ax].append(v)
        out[ax].sort()
    return out


def score_predictions(golds: list[dict[str, list[str]]], preds: list[dict[str, list[str]]]) -> dict:
    per_axis = {}
    all_tp = all_fp = all_fn = 0
    for ax in AXES:
        tp = fp = fn = exact = 0
        by_lbl = collections.defaultdict(lambda: [0, 0, 0])  # tp, fp, fn
        n_nonempty = 0
        for g, p in zip(golds, preds):
            gs, ps = set(g[ax]), set(p[ax])
            if gs:
                n_nonempty += 1
            if gs == ps:
                exact += 1
            tp += len(gs & ps)
            fp += len(ps - gs)
            fn += len(gs - ps)
            for l in gs & ps:
                by_lbl[l][0] += 1
            for l in ps - gs:
                by_lbl[l][1] += 1
            for l in gs - ps:
                by_lbl[l][2] += 1
        all_tp += tp
        all_fp += fp
        all_fn += fn
        micro_f1 = (2 * tp) / max(1, 2 * tp + fp + fn)
        f1s = [(2 * v[0]) / max(1, 2 * v[0] + v[1] + v[2]) for v in by_lbl.values() if (v[0] + v[2]) > 0]
        macro_f1 = sum(f1s) / max(1, len(f1s))
        per_axis[ax] = {
            "micro_f1": round(micro_f1, 4),
            "macro_f1": round(macro_f1, 4),
            "exact_match": round(exact / max(1, len(golds)), 4),
            "tp": tp, "fp": fp, "fn": fn, "n_gold_nonempty": n_nonempty,
        }
    overall_micro = (2 * all_tp) / max(1, 2 * all_tp + all_fp + all_fn)
    overall_macro = sum(per_axis[ax]["micro_f1"] for ax in AXES) / len(AXES)
    return {
        "overall_micro_f1": round(overall_micro, 4),
        "mean_axis_micro_f1": round(overall_macro, 4),
        "per_axis": per_axis,
    }


def resolve_cached_snapshot(hub_dir: Path) -> str:
    if (hub_dir / "config.json").exists():
        return str(hub_dir)
    snaps = sorted((hub_dir / "snapshots").iterdir())
    return str(snaps[-1])


def load_lm(model_path: str, load_4bit: bool = True):
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs = dict(dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    if load_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    return model, tok


def generate_json_tags_batch(model, tok, prompts: list[str], max_new_tokens: int = 160) -> list[str]:
    txts = []
    for prompt in prompts:
        msgs = [{"role": "user", "content": prompt}]
        try:
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        txts.append(txt)
    orig_side = tok.padding_side
    tok.padding_side = "left"
    oom = False
    inp = None
    out = None
    try:
        inp = tok(txts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(model.device)
        tok.padding_side = orig_side
        in_len = inp["input_ids"].shape[1]
        with torch.inference_mode():
            out = model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.pad_token_id,
            )
        res = [tok.decode(out[i][in_len:], skip_special_tokens=True) for i in range(len(prompts))]
        del inp, out
        return res
    except torch.cuda.OutOfMemoryError:
        tok.padding_side = orig_side
        oom = True
        if inp is not None:
            del inp
        if out is not None:
            del out
    if oom:
        # Run strictly OUTSIDE the except frame so Python frees all failed CUDA tensors first!
        gc.collect()
        torch.cuda.empty_cache()
        if len(prompts) == 1:
            raise torch.cuda.OutOfMemoryError("OOM at batch_size=1 in generate_json_tags_batch")
        mid = len(prompts) // 2
        return (
            generate_json_tags_batch(model, tok, prompts[:mid], max_new_tokens=max_new_tokens)
            + generate_json_tags_batch(model, tok, prompts[mid:], max_new_tokens=max_new_tokens)
        )


def eval_model_on_val(model, tok, val_items: list[dict], schema_axes: dict[str, list[str]], valid_vocab: dict[str, set[str]], tag: str, batch_size: int = 2) -> tuple[dict, float]:
    model.eval()
    prev_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True
    t0 = time.perf_counter()
    ordered = sorted(val_items, key=lambda x: len(x["prompt"]))
    golds, preds = [], []
    parse_ok = 0
    for s in range(0, len(ordered), batch_size):
        chunk = ordered[s : s + batch_size]
        raws = generate_json_tags_batch(model, tok, [it["prompt"] for it in chunk])
        for it, raw in zip(chunk, raws):
            pr = parse_pred_json(raw, valid_vocab)
            if any(pr.values()):
                parse_ok += 1
            golds.append(it["gold"])
            preds.append(pr)
        done = min(len(ordered), s + batch_size)
        if done % 60 < batch_size or done == len(ordered):
            print(f"  [{tag}] {done}/{len(ordered)} | parse_ok={parse_ok}/{done} | {time.perf_counter()-t0:.0f}s", flush=True)
        if done % 8 < batch_size:
            wddm_yield(0.08, empty_cache=True)
    torch.cuda.empty_cache()
    sc = score_predictions(golds, preds)
    sc["parse_ok_rate"] = round(parse_ok / max(1, len(val_items)), 4)
    sc["sec_per_record"] = round((time.perf_counter() - t0) / max(1, len(val_items)), 2)
    print(f"[{tag} RESULT] overall_micro_f1={sc['overall_micro_f1']} | mean_axis_f1={sc['mean_axis_micro_f1']} | parse_ok={sc['parse_ok_rate']} | {sc['sec_per_record']}s/rec", flush=True)
    for ax in AXES:
        a = sc["per_axis"][ax]
        print(f"    {ax:10s}: micro={a['micro_f1']:.3f} macro={a['macro_f1']:.3f} exact={a['exact_match']:.3f}", flush=True)
    model.config.use_cache = prev_cache
    return sc, time.perf_counter() - t0


def main():
    home = Path.home()
    ap = argparse.ArgumentParser()
    ap.add_argument("--fable-views-dir", type=Path, default=Path(r"F:\training_data_fable_hunch_lineages_20261225\training_views"))
    ap.add_argument("--schema", type=Path, default=home / "Documents/open-weights-research-helpers/sort-tag/tags_schema_v2.1.json")
    ap.add_argument("--stage0-public", type=Path, default=home / "Documents/local_math_ocr_lab_20261225/data/sort_tag_stage0_v1/public_cc0_safe.jsonl")
    ap.add_argument("--out-dir", type=Path, default=home / "Documents/local_math_ocr_lab_20261225/runs/sort_tag_pilot1_qwen3_4b_qlora")
    ap.add_argument("--base-model", type=Path, default=Path(r"F:\user\Documents\ag_reader\gemini\hf_models\Qwen__Qwen3-4B"))
    ap.add_argument("--model-tag", default="QWEN3-4B")
    ap.add_argument("--actor-tag", default="actor:local_qwen3_4b_tagger")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--tag-limit", type=int, default=400, help="Number of Stage 0 public_cc0_safe chunks to tag in Pilot #1")
    ap.add_argument("--worker-cap-mib", type=int, default=9000, help="Hard WDDM per-process VRAM cap in MiB")
    args = ap.parse_args()

    wddm_info = apply_wddm_guard(hard_worker_cap_mib=args.worker_cap_mib)

    rng = random.Random(20261226)
    torch.manual_seed(20261226)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    schema_axes = load_schema(args.schema)
    valid_vocab = {ax: set(vals) for ax, vals in schema_axes.items()}

    # 1. Load & split Fable Hunch Lineages strictly by entity group (zero entity overlap!)
    raw_recs = []
    for fp in sorted(args.fable_views_dir.glob("*.jsonl")):
        for line in fp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                raw_recs.append(json.loads(line))

    by_grp = collections.defaultdict(list)
    for r in raw_recs:
        txt = strip_label_text(r)
        if len(txt) < 30:
            continue
        gold = extract_gold_axes(r, valid_vocab)
        item = {
            "id": r.get("record_id"),
            "view": r.get("view"),
            "group": entity_group_key(r),
            "prompt": build_prompt(txt, schema_axes),
            "gold": gold,
            "target_json": json.dumps(gold, ensure_ascii=False),
        }
        by_grp[item["group"]].append(item)

    grps = sorted(by_grp.keys())
    rng.shuffle(grps)
    n_val_g = max(20, int(round(0.15 * len(grps))))
    val_grps = set(grps[:n_val_g])

    train_items, val_items = [], []
    for g, items in by_grp.items():
        (val_items if g in val_grps else train_items).extend(items)
    rng.shuffle(train_items)
    rng.shuffle(val_items)
    assert not ({x["group"] for x in train_items} & {x["group"] for x in val_items}), "Group leakage!"
    print(f"[DATA] total={len(train_items)+len(val_items)} | train={len(train_items)} ({len(grps)-n_val_g} groups) | val={len(val_items)} ({n_val_g} groups)", flush=True)

    results = {"n_train": len(train_items), "n_val": len(val_items), "n_val_groups": n_val_g}

    # 2. Load Base Model (Apache-2.0) 4-bit NF4 -> Zero-Shot Baseline
    base_path = resolve_cached_snapshot(args.base_model)
    print(f"[LOAD] {args.model_tag} (4-bit NF4) from {base_path}", flush=True)
    m4, tok4 = load_lm(base_path, load_4bit=True)
    results["zeroshot"], _ = eval_model_on_val(m4, tok4, val_items, schema_axes, valid_vocab, f"{args.model_tag} ZERO-SHOT")

    # 3. Fine-tune 4-bit QLoRA (r=16) on train_items with WDDM-safe PagedAdamW8bit & use_reentrant=False
    m4 = prepare_model_for_kbit_training(
        m4, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    lcfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=r".*layers\.\d+\.(?:self_attn\.(?:q|k|v|o)_proj|linear_attn\.(?:in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)|mlp\.(?:gate|up|down)_proj)$",
    )
    m4 = get_peft_model(m4, lcfg)
    tr_p = sum(p.numel() for p in m4.parameters() if p.requires_grad)
    tot_p = sum(p.numel() for p in m4.parameters())
    print(f"[LORA] {args.model_tag} Sort/Tag: trainable={tr_p/1e6:.2f}M / {tot_p/1e6:.1f}M ({100*tr_p/tot_p:.2f}%)", flush=True)

    opt = bnb.optim.PagedAdamW8bit([p for p in m4.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    steps_per_ep = math.ceil(len(train_items) / args.grad_accum)
    tot_steps = steps_per_ep * args.epochs
    warmup = max(8, int(0.08 * tot_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, tot_steps - warmup))))
    )

    best_f1 = results["zeroshot"]["overall_micro_f1"]
    best_dir = args.out_dir / "best"
    history = []
    t_tr = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    for ep in range(1, args.epochs + 1):
        m4.train()
        m4.config.use_cache = False
        rng.shuffle(train_items)
        opt.zero_grad(set_to_none=True)
        losses, ooms = [], 0
        t_ep = time.perf_counter()
        for idx, it in enumerate(train_items, 1):
            msgs = [{"role": "user", "content": it["prompt"]}]
            try:
                p_txt = tok4.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                p_txt = tok4.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            f_txt = p_txt + it["target_json"] + (tok4.eos_token or "<|im_end|>")
            p_ids = tok4(p_txt, add_special_tokens=False)["input_ids"]
            f_enc = tok4(f_txt, add_special_tokens=False, truncation=True, max_length=1024, return_tensors="pt")
            ids = f_enc["input_ids"].to("cuda:0")
            labels = ids.clone()
            labels[:, : min(len(p_ids), ids.shape[1])] = -100
            p_len = min(len(p_ids), ids.shape[1] - 1)
            keep_n = int(ids.shape[1] - p_len) + 1
            try:
                out = m4(input_ids=ids, use_cache=False, logits_to_keep=keep_n)
                # Shift logits & targets over target tokens only (saves ~1 GB VRAM per step!)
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
                ooms += 1
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
            del ids, labels
            if idx % args.grad_accum == 0 or idx == len(train_items):
                torch.nn.utils.clip_grad_norm_([p for p in m4.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            if idx % 200 == 0 or idx == len(train_items):
                al = sum(losses[-200:]) / max(1, len(losses[-200:]))
                print(f"  [EP {ep}/{args.epochs}] {idx:4d}/{len(train_items)} | loss={al:.4f} | vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB | {time.perf_counter()-t_ep:.0f}s", flush=True)
            if idx % 8 == 0:
                wddm_yield(0.08, empty_cache=True)

        sc_ep, _ = eval_model_on_val(m4, tok4, val_items, schema_axes, valid_vocab, f"{args.model_tag} QLORA EP{ep}")
        history.append({"epoch": ep, "train_loss": round(sum(losses) / max(1, len(losses)), 4), "ooms": ooms, **sc_ep})
        if ep == 1 or sc_ep["overall_micro_f1"] > best_f1:
            best_f1 = sc_ep["overall_micro_f1"]
            m4.save_pretrained(str(best_dir))
            print(f"  -> Saved new best/ (overall_micro_f1={best_f1:.4f})", flush=True)

    results["base_model"] = args.model_tag
    results["qlora_history"] = history
    results["train_sec"] = round(time.perf_counter() - t_tr, 1)
    results["peak_vram_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)

    # 4. Tag starter public_cc0_safe.jsonl chunks with best fine-tuned tagger!
    del m4, opt, sched
    gc.collect()
    torch.cuda.empty_cache()

    if args.stage0_public.exists() and best_dir.exists():
        base4, tok4 = load_lm(base_path, load_4bit=True)
        tagger = PeftModel.from_pretrained(base4, str(best_dir)).eval()
        pub_chunks = [json.loads(l) for l in args.stage0_public.read_text(encoding="utf-8").splitlines() if l.strip()]
        take_n = min(len(pub_chunks), args.tag_limit) if args.tag_limit > 0 else len(pub_chunks)
        tagged_out = args.stage0_public.parent / "tagged_public_cc0_v1.jsonl"
        ax_dist = collections.defaultdict(collections.Counter)
        t_tag = time.perf_counter()
        with tagged_out.open("w", encoding="utf-8") as fout:
            batch_sz = 2
            sel = sorted(pub_chunks[:take_n], key=lambda c: len(c["text"]))
            for s in range(0, len(sel), batch_sz):
                chunk = sel[s : min(len(sel), s + batch_sz)]
                prs = [build_prompt(ch["text"][:1400], schema_axes) for ch in chunk]
                raws = generate_json_tags_batch(tagger, tok4, prs)
                for ch, raw in zip(chunk, raws):
                    pred = parse_pred_json(raw, valid_vocab)
                    for ax, vs in pred.items():
                        for v in vs:
                            ax_dist[ax][v] += 1
                    fout.write(json.dumps({
                        "id": ch["id"], "bucket": ch["bucket"], "source_rel": ch["source_rel"],
                        "chunk_key": ch["chunk_key"], "rights_source": ch["rights_source"],
                        "visibility": ch["visibility"], "predicted_tags": pred,
                        "tagger_actor": args.actor_tag,
                    }, ensure_ascii=False) + "\n")
                done = min(len(sel), s + batch_sz)
                if done % 100 < batch_sz or done == len(sel):
                    print(f"  [TAG PUBLIC] {done}/{len(sel)} | {time.perf_counter()-t_tag:.0f}s", flush=True)
                if done % 8 < batch_sz:
                    wddm_yield(0.08, empty_cache=True)
        results["public_tagging_pilot"] = {
            "n_tagged": take_n,
            "total_available": len(pub_chunks),
            "elapsed_sec": round(time.perf_counter() - t_tag, 1),
            "sec_per_chunk": round((time.perf_counter() - t_tag) / max(1, take_n), 2),
            "out_file": str(tagged_out),
            "axis_distributions": {k: dict(v.most_common(10)) for k, v in ax_dist.items()},
        }
        del tagger, base4
        gc.collect()
        torch.cuda.empty_cache()

    res_p = args.out_dir / "sort_tag_pilot1_audit.json"
    res_p.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SORT/TAG PILOT #1 COMPLETE] Saved -> {res_p}", flush=True)


if __name__ == "__main__":
    main()
