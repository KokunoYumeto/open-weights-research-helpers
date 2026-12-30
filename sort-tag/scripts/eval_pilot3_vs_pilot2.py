#!/usr/bin/env python3
"""Zero-prompt-clipping apples-to-apples evaluator comparing Sort/Tag Pilot #2 (v0.6.0) vs Pilot #3 (v0.7.0).

Evaluates each adapter on:
  1. Frozen 4-track Pilot #2 Val (`val.jsonl`, n=425: Tracks A, B1, B2, B3) — exact 1:1 progression.
  2. Held-out Track B4 (`val_b4_markdown_audit.jsonl`, n=19: 13 Val-overlap markdown math-audit turns
     + 6 preamble-stripped CODEX_FOLLOWUP_08/09 turns) — directly measuring ops-over-collapse recovery.
  3. Detailed ops-collapse diagnostics on Track B4 (gold vs pred `epistemic:status_or_inventory_record`
     count, `counterexample_refutation` / `repaired_statement` / `calibration_failure` recall, and
     `check:T4_checked_in_use` over-prediction rate).
"""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")

import argparse
import collections
import gc
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wddm_gpu_guard import apply_wddm_guard
import sort_tag_pilot1 as p1
import eval_and_tag_pilot2 as e2

import torch
from peft import PeftModel


def eval_b4_diagnostics(
    base_path: str,
    adapter_dir: Path,
    b4_raw: list[dict],
    schema_axes: dict[str, list[str]],
    valid_vocab: dict[str, set[str]],
    tag: str,
    batch_size: int = 12,
    max_new_tokens: int = 200,
) -> dict:
    base, tok = p1.load_lm(base_path, load_4bit=True)
    model = PeftModel.from_pretrained(base, str(adapter_dir)).eval()
    model.config.use_cache = True
    prs = [e2.build_safe_prompt(r["text"], schema_axes, tok, max_total_tokens=1000) for r in b4_raw]
    raws = []
    for s in range(0, len(prs), batch_size):
        raws.extend(p1.generate_json_tags_batch(model, tok, prs[s : s + batch_size], max_new_tokens=max_new_tokens))
    preds = [p1.parse_pred_json(raw, valid_vocab) for raw in raws]
    golds = [r["gold"] for r in b4_raw]
    sc = p1.score_predictions(golds, preds)
    sc["n"] = len(b4_raw)
    sc["parse_ok_rate"] = round(sum(1 for pr in preds if any(pr.values())) / max(1, len(preds)), 4)

    g_ep = collections.Counter(v for g in golds for v in g["epistemic"])
    p_ep = collections.Counter(v for p in preds for v in p["epistemic"])
    g_chk = collections.Counter(v for g in golds for v in g["check"])
    p_chk = collections.Counter(v for p in preds for v in p["check"])
    ep_v_mismatch = sum(
        1 for g, p in zip(golds, preds)
        if (sorted(g["epistemic"]), sorted(g["verdict"])) != (sorted(p["epistemic"]), sorted(p["verdict"]))
    )
    sc["ops_collapse_diagnostics"] = {
        "epistemic_verdict_mismatches": f"{ep_v_mismatch}/{len(b4_raw)}",
        "gold_ops_status_count": g_ep["epistemic:status_or_inventory_record"],
        "pred_ops_status_count": p_ep["epistemic:status_or_inventory_record"],
        "gold_epistemic": dict(g_ep),
        "pred_epistemic": dict(p_ep),
        "gold_check": dict(g_chk),
        "pred_check": dict(p_chk),
    }
    print(f"[{tag} B4 HELD-OUT] micro_f1={sc['overall_micro_f1']:.4f} | ep|v_mismatch={ep_v_mismatch}/{len(b4_raw)} | ops_pred={p_ep['epistemic:status_or_inventory_record']} vs gold={g_ep['epistemic:status_or_inventory_record']}", flush=True)
    del model, base
    gc.collect()
    torch.cuda.empty_cache()
    return sc


def main():
    home = Path.home()
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", type=Path, default=home / "Documents/local_math_ocr_lab_20261225/data/sort_tag_pilot3_dataset")
    ap.add_argument("--schema", type=Path, default=home / "Documents/open-weights-research-helpers/sort-tag/tags_schema_v2.1.json")
    ap.add_argument("--base-model", type=str, default=os.environ.get("QWEN3_4B_PATH", "Qwen/Qwen3-4B"))
    ap.add_argument("--pilot2-adapter", type=Path, default=home / "Documents/local_math_ocr_lab_20261225/runs/sort_tag_pilot2_qwen3_4b_qlora/best")
    ap.add_argument("--pilot3-dir", type=Path, default=home / "Documents/local_math_ocr_lab_20261225/runs/sort_tag_pilot3_qwen3_4b_qlora")
    ap.add_argument("--out-json", type=Path, default=home / "Documents/local_math_ocr_lab_20261225/runs/sort_tag_pilot3_qwen3_4b_qlora/clean_5track_eval_vs_pilot2.json")
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--worker-cap-mib", type=int, default=8500)
    args = ap.parse_args()

    apply_wddm_guard(hard_worker_cap_mib=args.worker_cap_mib)
    schema_axes = p1.load_schema(args.schema)
    valid_vocab = {ax: set(vals) for ax, vals in schema_axes.items()}
    bm_path = Path(args.base_model)
    base_path = p1.resolve_cached_snapshot(bm_path) if bm_path.exists() else args.base_model

    val_raw = [json.loads(l) for l in (args.dataset_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    b4_raw = [json.loads(l) for l in (args.dataset_dir / "val_b4_markdown_audit.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    out = {"n_val_4track": len(val_raw), "n_val_b4": len(b4_raw), "evals": {}}
    candidates = [
        ("pilot2_v060_clean", args.pilot2_adapter),
        ("pilot3_ep1_clean", args.pilot3_dir / "ep1"),
        ("pilot3_ep2_clean", args.pilot3_dir / "ep2"),
    ]
    for nm, adir in candidates:
        if not adir.exists():
            continue
        res4 = e2.eval_adapter_clean(
            base_path, adir, val_raw, schema_axes, valid_vocab, nm,
            batch_size=args.batch_size, max_new_tokens=args.max_new_tokens,
        )
        res_b4 = eval_b4_diagnostics(
            base_path, adir, b4_raw, schema_axes, valid_vocab, nm,
            batch_size=args.batch_size, max_new_tokens=args.max_new_tokens,
        )
        mean5 = round((sum(t["overall_micro_f1"] for t in res4["by_track"].values()) + res_b4["overall_micro_f1"]) / 5.0, 4)
        out["evals"][nm] = {"four_track": res4, "track_b4_markdown_audit": res_b4, "mean_5track_micro_f1": mean5}
        print(f"==> [{nm}] mean_4track={res4['mean_track_micro_f1']:.4f} | B4={res_b4['overall_micro_f1']:.4f} | mean_5track={mean5:.4f}", flush=True)

    args.out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[PILOT3 VS PILOT2 EVAL COMPLETE] Saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
