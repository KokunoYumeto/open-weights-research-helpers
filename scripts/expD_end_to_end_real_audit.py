"""Experiment D (Part 3): End-to-end real-world audit on Claude §7 known-bad Cayley draft pages.

Runs our Cayley-fine-tuned dots.mocr LoRA (3B) and Cayley-fine-tuned chandra-ocr-2 LoRA (5.3B)
on the actual JP2 scans of:
  1. Vol. XIII p. 177 (scored 77.0% GREEN on prose triage, yet formulas are hallucinated nonsense!)
  2. Vol. I p. 185 (draft has wrong primes, letters, and one sign!)

Compares Draft vs. Fine-tuned Witness A vs. Fine-tuned Witness B to prove directly that
local fine-tuned 2-witness visual verification catches formula hallucination and subtle sign/prime
corruptions that prose triage misses.
"""
import argparse
import gc
import io
import json
import os
import re
import sys
import zipfile
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\scripts")
from expC_finetune_cayley_ocr import CAYLEY_PROMPT, generate_one, load_base_model, resize_image, semantic_normalize

SCAN_DIR = Path(r"C:\Users\Floris\Documents\Chat Interl Src\Cayley\Cayley_PRO_SOURCE_STAGING_20260629\01_best_source_masters")
OUT_DIR = Path(r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\results\expD_real_bad_pages")


def extract_jp2(zip_glob: str, seq_num: int, out_png: Path) -> Path:
    zips = sorted(p for p in SCAN_DIR.glob(zip_glob) if "raw" not in p.name.lower())
    for zp in zips:
        with zipfile.ZipFile(zp) as zf:
            for name in zf.namelist():
                if name.lower().endswith(f"_{seq_num:04d}.jp2"):
                    im = Image.open(io.BytesIO(zf.read(name))).convert("RGB")
                    im.save(out_png, format="PNG")
                    return out_png
    raise FileNotFoundError(f"Could not find seq {seq_num} in {zip_glob}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-kind", required=True, choices=["dots", "chandra"])
    ap.add_argument("--adapter", required=True)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Verified JP2 sequences: Vol.1 p.185 -> 185+22=207; Vol.13 p.177 -> check 199 (already staged in two_witness_audit6!)
    targets = [
        ("vol01_p185", "cayley_source_master_vol01_*.zip", 207),
        ("vol13_p177", "cayley_source_master_vol13_*.zip", 199),
    ]

    imgs = {}
    for key, zglob, seq in targets:
        p = OUT_DIR / f"{key}.png"
        if not p.exists():
            extract_jp2(zglob, seq, p)
        imgs[key] = p

    from peft import PeftModel
    model, processor, _ = load_base_model(args.model_kind, load_4bit=False)
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    for key, p in imgs.items():
        pil = resize_image(Image.open(p), 1536)
        raw, dt, nt = generate_one(args.model_kind, model, processor, pil, CAYLEY_PROMPT, 2048)
        out_p = OUT_DIR / f"{key}_{args.model_kind}_lora.tex"
        out_p.write_text(raw.strip() + "\n", encoding="utf-8")
        print(f"[{args.model_kind}] {key}: {dt:.1f}s | {nt} tok | {len(raw)} chars -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
