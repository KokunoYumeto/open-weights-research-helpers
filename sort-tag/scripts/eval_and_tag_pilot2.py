#!/usr/bin/env python3
"""Clean, zero-prompt-clipping evaluator & full Stage 0 v2 corpus tagger for Sort/Tag adapters.

Fixes the subtle prompt-truncation bug where `truncation=True, max_length=1024` on the full
chat-templated prompt clipped `\\n\\nJSON:<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n`
on dense TSV/markdown records (>1024 tokens). Here we strictly cap ONLY the record body to
`--max-record-tokens` (default 620) BEFORE constructing the prompt & chat template, guaranteeing
total prompt length <= 1024 tokens with 0% clipped assistant headers.
"""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")

import argparse
import collections
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wddm_gpu_guard import apply_wddm_guard, wddm_yield
import sort_tag_pilot1 as p1
import sort_tag_pilot2 as p2

import torch
from peft import PeftModel


def build_safe_prompt(text: str, schema_axes: dict[str, list[str]], tok, max_total_tokens: int = 1000) -> str:
    empty_pr = p1.build_prompt("", schema_axes)
    empty_chat = tok.apply_chat_template([{"role": "user", "content": empty_pr}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    header_tok = len(tok(empty_chat, add_special_tokens=False)["input_ids"])
    budget = max(128, max_total_tokens - header_tok - 4)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) > budget:
        text = tok.decode(ids[:budget], skip_special_tokens=True)
    pr = p1.build_prompt(text, schema_axes)
    # Guard against BPE merge boundary adding 1-2 tokens
    while True:
        chk = tok.apply_chat_template([{"role": "user", "content": pr}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        n_tok = len(tok(chk, add_special_tokens=False)["input_ids"])
        if n_tok <= max_total_tokens:
            return pr
        budget = max(64, budget - max(8, n_tok - max_total_tokens + 4))
        text = tok.decode(ids[:budget], skip_special_tokens=True)
        pr = p1.build_prompt(text, schema_axes)


def eval_adapter_clean(
    base_path: str,
    adapter_dir: Path,
    val_raw: list[dict],
    schema_axes: dict[str, list[str]],
    valid_vocab: dict[str, set[str]],
    tag: str,
    batch_size: int = 12,
    max_record_tokens: int = 620,
    max_new_tokens: int = 256,
) -> dict:
    base, tok = p1.load_lm(base_path, load_4bit=True)
    model = PeftModel.from_pretrained(base, str(adapter_dir)).eval()
    val_items = []
    max_ptok = 0
    for r in val_raw:
        pr = build_safe_prompt(r["text"], schema_axes, tok, max_total_tokens=1000)
        chk = tok.apply_chat_template([{"role": "user", "content": pr}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        n_tok = len(tok(chk, add_special_tokens=False)["input_ids"])
        if n_tok > max_ptok:
            max_ptok = n_tok
        assert n_tok <= 1024, f"Prompt exceeded 1024 tokens ({n_tok}) even after body cap!"
        val_items.append({**r, "prompt": pr})
    print(f"[{tag}] Verified 0 clipped prompts (max_prompt_tokens={max_ptok} <= 1024)", flush=True)
    res = p2.eval_multitrack(
        model, tok, val_items, valid_vocab, tag,
        batch_size=batch_size, max_new_tokens=max_new_tokens,
    )
    res["max_prompt_tokens"] = max_ptok
    res["clipped_prompts"] = 0
    del model, base
    gc.collect()
    torch.cuda.empty_cache()
    return res


def tag_corpus_clean(
    base_path: str,
    adapter_dir: Path,
    stage0_dir: Path,
    schema_axes: dict[str, list[str]],
    valid_vocab: dict[str, set[str]],
    actor_tag: str,
    batch_size: int = 12,
    max_record_tokens: int = 620,
    max_new_tokens: int = 256,
    limit: int = 0,
    resume: bool = False,
) -> dict:
    base, tok = p1.load_lm(base_path, load_4bit=True)
    tagger = PeftModel.from_pretrained(base, str(adapter_dir)).eval()
    tagger.config.use_cache = True
    reports = {}

    for in_name, out_name in (
        ("public_cc0_safe.jsonl", "tagged_public_cc0_v2.jsonl"),
        ("conference_threads_public_cc0.jsonl", "tagged_conference_threads_v2.jsonl"),
        ("codex_gemini_conference_turns.jsonl", "tagged_codex_gemini_turns_v2.jsonl"),
    ):
        in_p = stage0_dir / in_name
        if not in_p.exists():
            continue
        rows = [json.loads(l) for l in in_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        if limit > 0:
            rows = rows[:limit]
        # Sort by body length for tight left-padded batches
        rows_sorted = sorted(rows, key=lambda r: len(r["text"]))
        by_bucket_ax = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
        parse_ok = 0
        t0 = time.perf_counter()
        out_p = stage0_dir / out_name
        done_ids: set[str] = set()
        valid_existing_lines: list[str] = []

        if resume and out_p.exists():
            for raw_line in out_p.read_text(encoding="utf-8").splitlines():
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                try:
                    prev = json.loads(raw_line)
                except Exception:
                    continue
                pid = prev.get("id")
                if not pid or pid in done_ids:
                    continue
                done_ids.add(pid)
                valid_existing_lines.append(json.dumps(prev, ensure_ascii=False))
                pred = prev.get("predicted_tags") or {}
                if any(pred.values()):
                    parse_ok += 1
                b = prev.get("bucket", "unknown")
                for ax, vs in pred.items():
                    for v in vs:
                        by_bucket_ax[b][ax][v] += 1
            if valid_existing_lines:
                out_p.write_text("\n".join(valid_existing_lines) + "\n", encoding="utf-8")
                print(f"  [RESUME {in_name}] Kept {len(done_ids)} valid existing rows; remaining={len(rows_sorted) - len(done_ids)}", flush=True)

        todo = [r for r in rows_sorted if r["id"] not in done_ids]
        mode = "a" if (resume and valid_existing_lines) else "w"
        already_n = len(done_ids) if (resume and valid_existing_lines) else 0

        with out_p.open(mode, encoding="utf-8") as fout:
            for s in range(0, len(todo), batch_size):
                chunk = todo[s : min(len(todo), s + batch_size)]
                prs = []
                for ch in chunk:
                    prefix = ""
                    if ch.get("record_type") == "conference_thread_turn":
                        prefix = f"thread_id: {ch.get('thread_id','')} | turn_order: {ch.get('turn_order',0)} | timestamp_utc: {ch.get('timestamp_utc','')}\n"
                    prs.append(build_safe_prompt(prefix + ch["text"], schema_axes, tok, max_total_tokens=1000))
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
                        "chunk_key": ch.get("chunk_key", ch.get("record_id", "")),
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
                fout.flush()
                done_new = min(len(todo), s + batch_size)
                done_total = already_n + done_new
                if done_new % 120 < batch_size or done_new == len(todo):
                    rate = (time.perf_counter() - t0) / max(1, done_new)
                    print(f"  [TAG {in_name}] {done_total}/{len(rows_sorted)} (+{done_new}) | parse_ok={parse_ok}/{done_total} | {time.perf_counter()-t0:.0f}s ({rate:.2f}s/ch)", flush=True)
                wddm_yield(0.06, empty_cache=True)

        reports[in_name] = {
            "out_file": str(out_p),
            "n_tagged": len(rows_sorted),
            "n_resumed": already_n,
            "n_new": len(todo),
            "parse_ok_rate": round(parse_ok / max(1, len(rows_sorted)), 4),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "sec_per_new_chunk": round((time.perf_counter() - t0) / max(1, len(todo)), 2),
            "by_bucket_axis_top5": {
                b: {ax: dict(cnt.most_common(5)) for ax, cnt in axm.items()}
                for b, axm in by_bucket_ax.items()
            },
        }
        print(f"[TAG DONE {in_name}] n={len(rows_sorted)} | parse_ok={reports[in_name]['parse_ok_rate']} | {reports[in_name]['elapsed_sec']}s", flush=True)

    del tagger, base
    gc.collect()
    torch.cuda.empty_cache()
    return reports


def main():
    home = Path.home()
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", type=Path, default=home / "Documents/local_math_ocr_lab_20261225/data/sort_tag_pilot2_dataset")
    ap.add_argument("--stage0-dir", type=Path, default=home / "Documents/local_math_ocr_lab_20261225/data/sort_tag_stage0_v2")
    ap.add_argument("--schema", type=Path, default=home / "Documents/open-weights-research-helpers/sort-tag/tags_schema_v2.1.json")
    ap.add_argument("--base-model", type=str, default=os.environ.get("QWEN3_4B_PATH", "Qwen/Qwen3-4B"))
    ap.add_argument("--pilot1-adapter", type=Path, default=home / "Documents/local_math_ocr_lab_20261225/runs/sort_tag_pilot1_qwen3_4b_qlora/best")
    ap.add_argument("--pilot2-dir", type=Path, default=home / "Documents/local_math_ocr_lab_20261225/runs/sort_tag_pilot2_qwen3_4b_qlora")
    ap.add_argument("--out-json", type=Path, default=home / "Documents/local_math_ocr_lab_20261225/runs/sort_tag_pilot2_qwen3_4b_qlora/clean_4track_eval_and_tag.json")
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--max-record-tokens", type=int, default=580)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--worker-cap-mib", type=int, default=9000)
    ap.add_argument("--tag-stage0", action="store_true", default=False)
    ap.add_argument("--tag-only", action="store_true", default=False, help="Skip val re-eval and run tag_corpus_clean directly using pilot2_dir/best")
    ap.add_argument("--resume", action="store_true", default=False, help="Resume tagging from existing valid JSONL output rows")
    ap.add_argument("--tag-limit", type=int, default=0)
    args = ap.parse_args()

    apply_wddm_guard(hard_worker_cap_mib=args.worker_cap_mib)
    schema_axes = p1.load_schema(args.schema)
    valid_vocab = {ax: set(vals) for ax, vals in schema_axes.items()}
    bm_path = Path(args.base_model)
    base_path = p1.resolve_cached_snapshot(bm_path) if bm_path.exists() else args.base_model

    if args.tag_only:
        best_dir = args.pilot2_dir / "best"
        rep = tag_corpus_clean(
            base_path, best_dir, args.stage0_dir, schema_axes, valid_vocab,
            actor_tag="actor:local_qwen3_4b_tagger",
            batch_size=args.batch_size, max_record_tokens=args.max_record_tokens,
            max_new_tokens=args.max_new_tokens, limit=args.tag_limit, resume=args.resume,
        )
        args.out_json.write_text(json.dumps({"adapter": str(best_dir), "stage0_v2_tagging": rep}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[TAG ONLY COMPLETE] Saved -> {args.out_json}", flush=True)
        return

    val_raw = [json.loads(l) for l in (args.dataset_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    out = {
        "max_record_tokens": args.max_record_tokens,
        "max_new_tokens": args.max_new_tokens,
        "n_val": len(val_raw),
        "evals": {},
    }
    candidates = [
        ("pilot1_v040_clean", args.pilot1_adapter),
        ("pilot2_ep1_clean", args.pilot2_dir / "ep1"),
        ("pilot2_ep2_clean", args.pilot2_dir / "ep2"),
    ]
    best_p2_name, best_p2_dir, best_p2_score = None, None, -1.0
    for nm, adir in candidates:
        if not adir.exists():
            continue
        res = eval_adapter_clean(
            base_path, adir, val_raw, schema_axes, valid_vocab, nm,
            batch_size=args.batch_size, max_record_tokens=args.max_record_tokens,
            max_new_tokens=args.max_new_tokens,
        )
        out["evals"][nm] = res
        if nm.startswith("pilot2_") and res["mean_track_micro_f1"] > best_p2_score:
            best_p2_score = res["mean_track_micro_f1"]
            best_p2_name = nm
            best_p2_dir = adir

    out["selected_best_pilot2"] = {"name": best_p2_name, "dir": str(best_p2_dir), "mean_track_micro_f1": best_p2_score}
    if args.tag_stage0 and best_p2_dir is not None:
        out["stage0_v2_tagging"] = tag_corpus_clean(
            base_path, best_p2_dir, args.stage0_dir, schema_axes, valid_vocab,
            actor_tag="actor:local_qwen3_4b_tagger",
            batch_size=args.batch_size, max_record_tokens=args.max_record_tokens,
            max_new_tokens=args.max_new_tokens, limit=args.tag_limit, resume=args.resume,
        )

    args.out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[CLEAN EVAL COMPLETE] Saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
