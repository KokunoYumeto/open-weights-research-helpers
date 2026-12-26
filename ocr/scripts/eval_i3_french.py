"""Evaluate 4-language Experiment I3 adapter on held-out French Abel (val_abel30)
and unseen 1882 French Cauchy S1 Vol. 1 (pp. 25-45) to verify French generalization.
"""
import argparse
import gc
import json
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

import eval_local_witness_b as ev
from expC_finetune_cayley_ocr import generate_one, load_base_model, resize_image
from expI_train_multiauthor_lora import MULTIAUTHOR_PROMPT
from run_witness_b_18p import slice_disjoint_bands, trim_margins
from corpus_worker import VolumeReader, is_blank_page


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-kind", required=True, choices=["dots", "chandra"])
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-side", type=int, default=1600)
    args = ap.parse_args()

    model, processor, _ = load_base_model(args.model_kind, load_4bit=False)
    model = PeftModel.from_pretrained(model, args.adapter)
    model = model.merge_and_unload()
    model.eval()
    print(f"[LOADED MERGED BF16] {args.model_kind} | alloc={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    # 1. Held-out French Abel val_abel30 (1x at 1600px, matches Abel whole-page training!)
    abel_val = json.loads((LAB / "data/multiauthor_19c_v2_4lang/val_abel30.json").read_text(encoding="utf-8"))
    ab_out = args.out_dir / "val_abel30"
    ab_out.mkdir(parents=True, exist_ok=True)
    tot_d, zero_d = 0, 0
    ab_rows = []
    for i, it in enumerate(abel_val, 1):
        pil = resize_image(trim_margins(Image.open(it["image"]), pad=24), args.max_side)
        raw, dt, nt = generate_one(args.model_kind, model, processor, pil, MULTIAUTHOR_PROMPT, max_new_tokens=2560)
        (ab_out / f"{it['id']}.tex").write_text(raw.strip() + "\n", encoding="utf-8")
        gt = Path(it["tex"]).read_text(encoding="utf-8")
        nd = len(ev.math_safe_diff(gt, raw))
        tot_d += nd
        if nd == 0:
            zero_d += 1
        ab_rows.append({"id": it["id"], "sec": round(dt, 2), "tok": nt, "diffs": nd})
        print(f"  [ABEL30 {i:2d}/30] {it['id']:16s} | {dt:5.1f}s | diffs={nd:2d}", flush=True)
    ab_summ = {"n": len(abel_val), "total_diffs": tot_d, "avg_diffs_per_pg": round(tot_d / len(abel_val), 2), "zero_diff_pages": zero_d, "rows": ab_rows}
    (ab_out / "abel30_eval.json").write_text(json.dumps(ab_summ, indent=2), encoding="utf-8")
    print(f"=== HELD-OUT FRENCH ABEL30: total={tot_d} ({tot_d/len(abel_val):.2f} diffs/pg) | 0-diff={zero_d}/30 ===", flush=True)

    # 2. Unseen 1882 French Cauchy S1 Vol. 1 pp. 25-45 (2bands with blank-band guard!)
    csrc = Path(r"C:\Users\Floris\Documents_bulk\high_dpi_multicopy_scans\Cauchy_Oeuvres\oeuvresdaugusti101caucrich\oeuvresdaugusti101caucrich_jp2.zip")
    c_out = args.out_dir / "cauchy_p25_45_2bands"
    c_out.mkdir(parents=True, exist_ok=True)
    vr = VolumeReader(csrc)
    for pnum in range(25, 46):
        sname, orig = vr.get_page(pnum - 1)
        t0 = time.perf_counter()
        bands = slice_disjoint_bands(orig, target_bands=2)
        parts, tot_tok = [], 0
        for b in bands:
            bb, _ = is_blank_page(b)
            if bb:
                continue
            bpil = resize_image(b, args.max_side)
            r, _, nt = generate_one(args.model_kind, model, processor, bpil, MULTIAUTHOR_PROMPT, max_new_tokens=2048)
            parts.append(r.strip())
            tot_tok += nt
        txt = "\n\n".join(parts).strip() + "\n"
        dt = time.perf_counter() - t0
        (c_out / f"p{pnum:04d}.tex").write_text(txt, encoding="utf-8")
        print(f"  [CAUCHY p{pnum:04d}] {dt:5.1f}s | {tot_tok:4d}tok | {len(txt):4d}ch", flush=True)
    vr.close()

    del model
    gc.collect()
    torch.cuda.empty_cache()
    print("[FRENCH EVAL DONE]", flush=True)


if __name__ == "__main__":
    main()
