#!/usr/bin/env python3
"""Sort/Tag Pilot #2: Multi-Track Apache-2.0 Qwen3-4B QLoRA Tagger (In-Domain + OOD Ops/Inventory + Linear Conferences + External Audits).

Upgrades over Pilot #1:
  1. Trains on strictly file/entity/repo-disjoint 4-track dataset (build_pilot2_dataset.py):
       - Track A  (track_a_fable):            Exact Pilot #1 223-record entity-disjoint Fable holdout (apples-to-apples).
       - Track B1 (track_b1_ops_inventory):   Unseen ops/inventory/governance/editions/OCR files (incl. GEMINI_G1 & GLOBAL_01).
       - Track B2 (track_b2_conference):      Unseen verbatim multi-AI linear conference_thread_turn files.
       - Track B3 (track_b3_external_audits): Unseen repo-disjoint high-effort audit rows (verdict/epistemic stripped).
  2. Directly benchmarks Pilot #1 checkpoint vs Pilot #2 on all 4 tracks for exact before/after measurement.
  3. Fixes Pilot #1 generation bottlenecks: max_new_tokens=256 (eliminates JSON truncation) & use_cache=True during eval/inference.
  4. Enforces shared Windows WDDM display-GPU safety rails (<= 9.0 GiB worker cap, PagedAdamW8bit, BELOW_NORMAL, yields).
  5. Tags the full Stage 0 v2 public_cc0_safe + conference_threads corpora once trained, logging per-bucket distributions.
"""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")

import argparse
import collections
import gc
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wddm_gpu_guard import apply_wddm_guard, wddm_yield
import sort_tag_pilot1 as p1

import bitsandbytes as bnb
import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training


def eval_multitrack(
    model,
    tok,
    val_items: list[dict],
    valid_vocab: dict[str, set[str]],
    tag: str,
    batch_size: int = 2,
    max_new_tokens: int = 256,
) -> dict:
    model.eval()
    prev_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True
    t0 = time.perf_counter()

    ordered = sorted(val_items, key=lambda x: len(x["prompt"]))
    by_track_g = collections.defaultdict(list)
    by_track_p = collections.defaultdict(list)
    by_track_ok = collections.Counter()
    by_track_n = collections.Counter()
    all_g, all_p = [], []
    parse_ok = 0

    for s in range(0, len(ordered), batch_size):
        chunk = ordered[s : s + batch_size]
        raws = p1.generate_json_tags_batch(model, tok, [it["prompt"] for it in chunk], max_new_tokens=max_new_tokens)
        for it, raw in zip(chunk, raws):
            pr = p1.parse_pred_json(raw, valid_vocab)
            tr = it["track"]
            by_track_n[tr] += 1
            if any(pr.values()):
                parse_ok += 1
                by_track_ok[tr] += 1
            by_track_g[tr].append(it["gold"])
            by_track_p[tr].append(pr)
            all_g.append(it["gold"])
            all_p.append(pr)
        done = min(len(ordered), s + batch_size)
        if done % 80 < batch_size or done == len(ordered):
            print(f"  [{tag}] {done}/{len(ordered)} | parse_ok={parse_ok}/{done} | {time.perf_counter()-t0:.0f}s", flush=True)
        wddm_yield(0.06, empty_cache=True)

    torch.cuda.empty_cache()
    model.config.use_cache = prev_cache

    overall = p1.score_predictions(all_g, all_p)
    overall["parse_ok_rate"] = round(parse_ok / max(1, len(val_items)), 4)
    overall["sec_per_record"] = round((time.perf_counter() - t0) / max(1, len(val_items)), 2)

    tracks = {}
    for tr in sorted(by_track_g.keys()):
        sc = p1.score_predictions(by_track_g[tr], by_track_p[tr])
        sc["n"] = by_track_n[tr]
        sc["parse_ok_rate"] = round(by_track_ok[tr] / max(1, by_track_n[tr]), 4)
        tracks[tr] = sc

    mean_track_f1 = round(sum(t["overall_micro_f1"] for t in tracks.values()) / max(1, len(tracks)), 4)
    out = {
        "overall": overall,
        "mean_track_micro_f1": mean_track_f1,
        "by_track": tracks,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print(f"[{tag} RESULT] mean_track_f1={mean_track_f1} | overall_micro_f1={overall['overall_micro_f1']} | parse_ok={overall['parse_ok_rate']} | {overall['sec_per_record']}s/rec", flush=True)
    for tr, sc in tracks.items():
        print(f"    {tr:26s} (n={sc['n']:3d}): micro={sc['overall_micro_f1']:.4f} mean_ax={sc['mean_axis_micro_f1']:.4f} parse_ok={sc['parse_ok_rate']:.3f}", flush=True)
    return out


def tag_jsonl_corpus(
    tagger,
    tok,
    in_path: Path,
    out_path: Path,
    schema_axes: dict[str, list[str]],
    valid_vocab: dict[str, set[str]],
    actor_tag: str,
    batch_size: int = 2,
    max_new_tokens: int = 256,
    limit: int = 0,
) -> dict:
    rows = [json.loads(l) for l in in_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if limit > 0:
        rows = rows[:limit]
    rows_sorted = sorted(rows, key=lambda r: len(r["text"]))

    tagger.eval()
    tagger.config.use_cache = True
    by_bucket_ax = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    parse_ok = 0
    t0 = time.perf_counter()

    with out_path.open("w", encoding="utf-8") as fout:
        for s in range(0, len(rows_sorted), batch_size):
            chunk = rows_sorted[s : min(len(rows_sorted), s + batch_size)]
            prs = []
            for ch in chunk:
                prefix = ""
                if ch.get("record_type") == "conference_thread_turn":
                    prefix = f"thread_id: {ch.get('thread_id','')} | turn_order: {ch.get('turn_order',0)} | timestamp_utc: {ch.get('timestamp_utc','')}\n"
                prs.append(p1.build_prompt((prefix + ch["text"])[:1400], schema_axes))
            raws = p1.generate_json_tags_batch(tagger, tok, prs, max_new_tokens=max_new_tokens)
            for ch, raw in zip(chunk, raws):
                pred = p1.parse_pred_json(raw, valid_vocab)
                if any(pred.values()):
                    parse_ok += 1
                b = ch.get("bucket", "unknown")
                for ax, vs in pred.items():
                    for v in vs:
                        by_bucket_ax[b][ax][v] += 1
                rec_out = {
                    "id": ch["id"],
                    "record_type": ch.get("record_type", "corpus_doc_chunk"),
                    "bucket": b,
                    "source_rel": ch["source_rel"],
                    "chunk_key": ch["chunk_key"],
                    "rights_source": ch["rights_source"],
                    "visibility": ch["visibility"],
                    "predicted_tags": pred,
                    "tagger_actor": actor_tag,
                }
                if ch.get("record_type") == "conference_thread_turn":
                    for k in ("thread_id", "timestamp_utc", "turn_order", "end_product_ref", "postmortem"):
                        if k in ch:
                            rec_out[k] = ch[k]
                fout.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
            done = min(len(rows_sorted), s + batch_size)
            if done % 200 < batch_size or done == len(rows_sorted):
                print(f"  [TAG {in_path.name}] {done}/{len(rows_sorted)} | parse_ok={parse_ok}/{done} | {time.perf_counter()-t0:.0f}s", flush=True)
            wddm_yield(0.06, empty_cache=True)

    return {
        "in_file": str(in_path),
        "out_file": str(out_path),
        "n_tagged": len(rows_sorted),
        "parse_ok_rate": round(parse_ok / max(1, len(rows_sorted)), 4),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "sec_per_chunk": round((time.perf_counter() - t0) / max(1, len(rows_sorted)), 2),
        "by_bucket_axis_top5": {
            b: {ax: dict(cnt.most_common(5)) for ax, cnt in axm.items()}
            for b, axm in by_bucket_ax.items()
        },
    }


def main():
    home = Path.home()
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", type=Path, default=home / "Documents/local_math_ocr_lab_20261225/data/sort_tag_pilot2_dataset")
    ap.add_argument("--stage0-dir", type=Path, default=home / "Documents/local_math_ocr_lab_20261225/data/sort_tag_stage0_v2")
    ap.add_argument("--schema", type=Path, default=home / "Documents/open-weights-research-helpers/sort-tag/tags_schema_v2.1.json")
    ap.add_argument("--pilot1-adapter", type=Path, default=home / "Documents/local_math_ocr_lab_20261225/runs/sort_tag_pilot1_qwen3_4b_qlora/best")
    ap.add_argument("--out-dir", type=Path, default=home / "Documents/local_math_ocr_lab_20261225/runs/sort_tag_pilot2_qwen3_4b_qlora")
    ap.add_argument("--base-model", type=Path, default=Path(r"F:\user\Documents\ag_reader\gemini\hf_models\Qwen__Qwen3-4B"))
    ap.add_argument("--model-tag", default="QWEN3-4B")
    ap.add_argument("--actor-tag", default="actor:local_qwen3_4b_tagger")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--skip-pilot1-baseline", action="store_true", default=False)
    ap.add_argument("--worker-cap-mib", type=int, default=9000)
    ap.add_argument("--tag-stage0", action="store_true", default=True)
    ap.add_argument("--no-tag-stage0", dest="tag_stage0", action="store_false")
    ap.add_argument("--tag-limit", type=int, default=0, help="0 = tag ALL Stage 0 v2 public chunks")
    args = ap.parse_args()

    apply_wddm_guard(hard_worker_cap_mib=args.worker_cap_mib)
    rng = random.Random(20261227)
    torch.manual_seed(20261227)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    schema_axes = p1.load_schema(args.schema)
    valid_vocab = {ax: set(vals) for ax, vals in schema_axes.items()}

    base_path = p1.resolve_cached_snapshot(args.base_model)
    tok_prep = p1.AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)

    def cap_body(text: str, max_body_tokens: int = 520) -> str:
        ids = tok_prep(text, add_special_tokens=False)["input_ids"]
        return text if len(ids) <= max_body_tokens else tok_prep.decode(ids[:max_body_tokens], skip_special_tokens=True)

    def load_split(fp: Path, max_body_tokens: int) -> list[dict]:
        items = []
        for l in fp.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            r["prompt"] = p1.build_prompt(cap_body(r["text"], max_body_tokens=max_body_tokens), schema_axes)
            r["target_json"] = json.dumps(r["gold"], ensure_ascii=False)
            items.append(r)
        return items

    train_items = load_split(args.dataset_dir / "train.jsonl", max_body_tokens=400)
    val_items = load_split(args.dataset_dir / "val.jsonl", max_body_tokens=520)
    assert not ({x["group"] for x in train_items} & {x["group"] for x in val_items}), "Group leakage!"
    print(f"[DATA] train={len(train_items)} | val={len(val_items)} | val_tracks={dict(collections.Counter(x['track'] for x in val_items))}", flush=True)

    results = {
        "base_model": args.model_tag,
        "max_new_tokens": args.max_new_tokens,
        "n_train": len(train_items),
        "n_val": len(val_items),
        "val_track_counts": dict(collections.Counter(x["track"] for x in val_items)),
    }

    # 1. Measure Pilot #1 adapter directly on ALL 4 tracks (cached to disk so never lost!)
    p1_cache = args.out_dir / "pilot1_baseline_cache.json"
    if args.skip_pilot1_baseline and p1_cache.exists():
        results["pilot1_baseline_on_4tracks"] = json.loads(p1_cache.read_text(encoding="utf-8"))
        print(f"[BASELINE] Loaded cached Pilot #1 4-track baseline from {p1_cache}", flush=True)
    elif not args.skip_pilot1_baseline and args.pilot1_adapter.exists():
        print(f"[BASELINE] Evaluating Pilot #1 adapter on all 4 Pilot #2 tracks: {args.pilot1_adapter}", flush=True)
        b_m, b_tok = p1.load_lm(base_path, load_4bit=True)
        p1_m = PeftModel.from_pretrained(b_m, str(args.pilot1_adapter)).eval()
        results["pilot1_baseline_on_4tracks"] = eval_multitrack(
            p1_m, b_tok, val_items, valid_vocab, "PILOT1-BASELINE",
            batch_size=args.eval_batch_size, max_new_tokens=args.max_new_tokens,
        )
        p1_cache.write_text(json.dumps(results["pilot1_baseline_on_4tracks"], indent=2), encoding="utf-8")
        del p1_m, b_m
        gc.collect()
        torch.cuda.empty_cache()

    # 2. Train Pilot #2 QLoRA from clean Apache-2.0 base model
    print(f"[LOAD] {args.model_tag} (4-bit NF4) from {base_path}", flush=True)
    m4, tok4 = p1.load_lm(base_path, load_4bit=True)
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
    print(f"[LORA] {args.model_tag} Pilot #2: trainable={tr_p/1e6:.2f}M / {tot_p/1e6:.1f}M ({100*tr_p/tot_p:.2f}%)", flush=True)

    opt = bnb.optim.PagedAdamW8bit([p for p in m4.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    steps_per_ep = math.ceil(len(train_items) / args.grad_accum)
    tot_steps = steps_per_ep * args.epochs
    warmup = max(8, int(0.08 * tot_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, tot_steps - warmup))))
    )

    best_score = -1.0
    best_dir = args.out_dir / "best"
    history = []
    t_tr = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    for ep in range(1, args.epochs + 1):
        m4.train()
        m4.config.use_cache = False
        if hasattr(m4, "gradient_checkpointing_enable"):
            m4.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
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
            p_len = min(len(p_ids), ids.shape[1] - 1)
            keep_n = int(ids.shape[1] - p_len) + 1
            try:
                out = m4(input_ids=ids, use_cache=False, logits_to_keep=keep_n)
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
            del ids
            if idx % args.grad_accum == 0 or idx == len(train_items):
                torch.nn.utils.clip_grad_norm_([p for p in m4.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            if idx % 250 == 0 or idx == len(train_items):
                al = sum(losses[-250:]) / max(1, len(losses[-250:]))
                print(f"  [EP {ep}/{args.epochs}] {idx:4d}/{len(train_items)} | loss={al:.4f} | vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB | {time.perf_counter()-t_ep:.0f}s", flush=True)
            if idx % 8 == 0:
                wddm_yield(0.06, empty_cache=True)

        # Always persist epoch checkpoint BEFORE evaluation so trained weights are never lost!
        ep_dir = args.out_dir / f"ep{ep}"
        m4.save_pretrained(str(ep_dir))
        print(f"  -> Saved checkpoint {ep_dir}", flush=True)
        if hasattr(m4, "gradient_checkpointing_disable"):
            m4.gradient_checkpointing_disable()
        gc.collect()
        torch.cuda.empty_cache()

        sc_ep = eval_multitrack(
            m4, tok4, val_items, valid_vocab, f"PILOT2 EP{ep}",
            batch_size=args.eval_batch_size, max_new_tokens=args.max_new_tokens,
        )
        history.append({"epoch": ep, "train_loss": round(sum(losses) / max(1, len(losses)), 4), "ooms": ooms, **sc_ep})
        if sc_ep["mean_track_micro_f1"] > best_score:
            best_score = sc_ep["mean_track_micro_f1"]
            m4.save_pretrained(str(best_dir))
            print(f"  -> Saved new best/ (mean_track_f1={best_score:.4f})", flush=True)

    results["qlora_history"] = history
    results["train_sec"] = round(time.perf_counter() - t_tr, 1)
    results["peak_vram_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)

    del m4, opt, sched
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Tag ALL Stage 0 v2 public_cc0_safe + conference_threads corpora using Pilot #2 best/
    if args.tag_stage0 and best_dir.exists():
        base4, tok4 = p1.load_lm(base_path, load_4bit=True)
        tagger = PeftModel.from_pretrained(base4, str(best_dir)).eval()
        tag_reports = {}
        for in_name, out_name in (
            ("public_cc0_safe.jsonl", "tagged_public_cc0_v2.jsonl"),
            ("conference_threads_public_cc0.jsonl", "tagged_conference_threads_v2.jsonl"),
            ("codex_gemini_conference_turns.jsonl", "tagged_codex_gemini_turns_v2.jsonl"),
        ):
            in_p = args.stage0_dir / in_name
            if in_p.exists():
                tag_reports[in_name] = tag_jsonl_corpus(
                    tagger, tok4, in_p, args.stage0_dir / out_name,
                    schema_axes, valid_vocab, args.actor_tag,
                    batch_size=args.eval_batch_size,
                    max_new_tokens=args.max_new_tokens, limit=args.tag_limit,
                )
        results["stage0_v2_tagging"] = tag_reports
        del tagger, base4
        gc.collect()
        torch.cuda.empty_cache()

    res_p = args.out_dir / "sort_tag_pilot2_audit.json"
    res_p.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SORT/TAG PILOT #2 COMPLETE] Saved -> {res_p}", flush=True)


if __name__ == "__main__":
    main()
