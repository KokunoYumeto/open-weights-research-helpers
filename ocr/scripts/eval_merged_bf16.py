"""Evaluate BF16-merged LoRA adapters (dots_i1 and chandra_i2) at full-page high resolution
with zero 4-bit overhead, zero PEFT wrapper overhead, zero 150s timeouts, and zero 2bands footnote splitting.

Usage:
  # For chandra_i2 (in .venv_tf5):
  .venv_tf5/Scripts/python.exe -u scripts/eval_merged_bf16.py --model-kind chandra --adapter runs/expI2_chandra2_multiauthor_19c_qlora/best --out-dir runs/expI2_chandra2_multiauthor_19c_qlora/eval_bench18_1x_bf16_1600 --max-side 1600 --max-time 300 --cauchy-smoke

  # For dots_i1 (in ocr_consolidate):
  python.exe -u scripts/eval_merged_bf16.py --model-kind dots --adapter runs/expI1_dots_multiauthor_19c_lora/best --out-dir runs/expI1_dots_multiauthor_19c_lora/eval_bench18_1x_bf16_1800 --max-side 1800
"""
import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from PIL import Image

LAB = Path(r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225")
PILOT = Path(r"C:\Users\Floris\Documents_bulk\gemini_transcription_pilot_20261225")
sys.path.insert(0, str(LAB / "scripts"))
sys.path.insert(0, str(PILOT))

from expC_finetune_cayley_ocr import generate_one, load_base_model, resize_image
from expI_train_multiauthor_lora import MULTIAUTHOR_PROMPT
from run_witness_b_18p import list_18_scans, slice_disjoint_bands, trim_margins
from corpus_worker import VolumeReader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-kind", required=True, choices=["dots", "chandra"])
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=["1x", "2bands"], default="1x")
    ap.add_argument("--max-side", type=int, default=1600)
    ap.add_argument("--max-new-tokens", type=int, default=2560)
    ap.add_argument("--max-time", type=float, default=300.0)
    ap.add_argument("--cauchy-smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    base_m, processor, mpath = load_base_model(args.model_kind, load_4bit=False)
    model = PeftModel.from_pretrained(base_m, args.adapter)
    model = model.merge_and_unload()
    model.eval()
    torch.cuda.empty_cache()
    print(f"[MERGED BF16] {args.model_kind} loaded+merged in {time.perf_counter()-t0:.1f}s | alloc={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    scans = list_18_scans()
    torch.cuda.reset_peak_memory_stats()
    pages_meta = []
    for idx, (stem, spath) in enumerate(scans, 1):
        out_p = args.out_dir / f"{stem}.tex"
        orig = Image.open(spath)
        t_pg = time.perf_counter()
        if args.mode == "2bands":
            bands = slice_disjoint_bands(orig, target_bands=2)
            parts, nt = [], 0
            for b in bands:
                bpil = resize_image(b, args.max_side)
                r, _, btok = generate_one(args.model_kind, model, processor, bpil, MULTIAUTHOR_PROMPT, max_new_tokens=2048, max_time=args.max_time)
                parts.append(r.strip())
                nt += btok
            txt = "\n\n".join(parts).strip() + "\n"
            dt = time.perf_counter() - t_pg
            sz = [b.size for b in bands]
        else:
            pil = resize_image(trim_margins(orig, pad=24), args.max_side)
            raw, dt, nt = generate_one(args.model_kind, model, processor, pil, MULTIAUTHOR_PROMPT, max_new_tokens=args.max_new_tokens, max_time=args.max_time)
            txt = raw.strip() + "\n"
            sz = list(pil.size)
        out_p.write_text(txt, encoding="utf-8")
        pages_meta.append({"page": stem, "sec": round(dt, 2), "tok": nt, "chars": len(txt), "wh": sz})
        print(f"  [B18-{args.mode}-BF16-{args.max_side} {idx:2d}/18] {stem:8s} | {dt:5.1f}s | {nt:4d} tok | {len(txt):4d} chars", flush=True)

    meta = {
        "model": f"{args.model_kind}_multiauthor_lora_{args.mode}_bf16_{args.max_side}",
        "avg_sec_per_page": round(sum(p["sec"] for p in pages_meta) / len(pages_meta), 2),
        "peak_vram_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "peak_vram_res_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
        "pages": pages_meta,
    }
    (args.out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    py_eval = r"C:\Users\Floris\miniconda3\envs\ocr_consolidate\python.exe"
    res = subprocess.run([py_eval, str(PILOT / "eval_local_witness_b.py"), str(args.out_dir), "--label", meta["model"]], capture_output=True, text=True, encoding="utf-8")
    print(res.stdout, flush=True)
    (args.out_dir / "eval_raw.txt").write_text(res.stdout, encoding="utf-8")

    if args.cauchy_smoke:
        csrc = Path(r"C:\Users\Floris\Documents_bulk\high_dpi_multicopy_scans\Cauchy_Oeuvres\oeuvresdaugusti101caucrich\oeuvresdaugusti101caucrich_jp2.zip")
        cout = LAB / f"results/corpus_ocr/Cauchy_Oeuvres/S1_V01/{args.model_kind}_i2_1x_bf16_smoke" / "pages"
        cout.mkdir(parents=True, exist_ok=True)
        vr = VolumeReader(csrc)
        for pnum in range(30, 35):
            sname, orig = vr.get_page(pnum - 1)
            pil = resize_image(trim_margins(orig, pad=24), args.max_side)
            raw, dt, nt = generate_one(args.model_kind, model, processor, pil, MULTIAUTHOR_PROMPT, max_new_tokens=args.max_new_tokens, max_time=args.max_time)
            (cout / f"p{pnum:04d}.tex").write_text(raw.strip() + "\n", encoding="utf-8")
            print(f"  [CAUCHY-SMOKE p{pnum:04d}] {sname} | {dt:5.1f}s | {nt:4d} tok | {len(raw):4d} chars", flush=True)
        vr.close()

    del model
    gc.collect()
    torch.cuda.empty_cache()
    print("[DONE]", flush=True)


if __name__ == "__main__":
    main()
