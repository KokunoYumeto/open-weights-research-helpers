r"""Resumable unattended RTX 4080 SUPER production OCR worker for historical math corpora.

Supports native *_jp2.zip archives, IIIF image folders (e-rara / MDZ), and verified PDFs.
Enforces strict quarantine rules (blocks defective/misnamed files and Euler).

Usage (dots.mocr + Multi-Author LoRA in ocr_consolidate):
  python corpus_worker.py \
    --source C:\Users\Floris\Documents_bulk\high_dpi_multicopy_scans\Cauchy_Oeuvres\oeuvresdaugusti101caucrich\oeuvresdaugusti101caucrich_jp2.zip \
    --out-dir C:\Users\Floris\Documents\local_math_ocr_lab_20261225\results\corpus_ocr\Cauchy_Oeuvres\S1_V01\dots_i1_1x \
    --model-kind dots --adapter C:\Users\Floris\Documents\local_math_ocr_lab_20261225\runs\expI1_dots_multiauthor_19c_lora\best \
    --mode 1x --lang fr
"""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")

import argparse
import gc
import io
import json
import re
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

LAB = Path(r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225")
sys.path.insert(0, str(LAB / "scripts"))
from wddm_gpu_guard import apply_wddm_guard, wddm_yield

QUARANTINE_SUBSTRINGS = (
    "jacobsteinersge01steigoog",
    "w1_jp2.zip",
    "syl2_michigan_text.pdf",
    "fourier1822chaleur.pdf",
    "lagranges mathematische werke",
    "euler",
    "germain",
)


def assert_not_quarantined(src: Path):
    low = str(src).lower()
    for bad in QUARANTINE_SUBSTRINGS:
        if bad in low:
            raise ValueError(f"BLOCKED BY QUARANTINE / EXCLUSION RULE ({bad!r}): {src}")


class VolumeReader:
    """Unified random-access page reader for *_jp2.zip, IIIF folders, and PDFs."""

    def __init__(self, src: Path, pdf_dpi: int = 300):
        self.src = src
        self.pdf_dpi = pdf_dpi
        self.kind = None
        self.zf = None
        self.doc = None
        self.entries = []

        if src.is_dir():
            self.kind = "dir"
            self.entries = sorted(
                p for p in src.iterdir()
                if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".jp2", ".tif", ".tiff")
            )
        elif src.suffix.lower() == ".zip":
            self.kind = "zip"
            self.zf = zipfile.ZipFile(src, "r")
            self.entries = sorted(
                m for m in self.zf.namelist()
                if m.lower().endswith((".jp2", ".jpg", ".jpeg", ".png", ".tif", ".tiff"))
                and not m.startswith("__MACOSX")
                and not Path(m).name.startswith(".")
            )
        elif src.suffix.lower() == ".pdf":
            import fitz
            self.kind = "pdf"
            self.doc = fitz.open(str(src))
            self.entries = list(range(len(self.doc)))
        else:
            raise ValueError(f"Unsupported source: {src}")

    def __len__(self):
        return len(self.entries)

    def get_page(self, idx0: int) -> tuple[str, Image.Image]:
        if self.kind == "dir":
            p = self.entries[idx0]
            return p.name, Image.open(p).convert("RGB")
        if self.kind == "zip":
            name = self.entries[idx0]
            data = self.zf.read(name)
            return Path(name).name, Image.open(io.BytesIO(data)).convert("RGB")
        if self.kind == "pdf":
            pg = self.doc[idx0]
            pix = pg.get_pixmap(dpi=self.pdf_dpi)
            im = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            return f"pdf_p{idx0+1:04d}", im
        raise RuntimeError(self.kind)

    def close(self):
        if self.zf is not None:
            self.zf.close()
        if self.doc is not None:
            self.doc.close()


def is_blank_page(pil: Image.Image) -> tuple[bool, float]:
    """Fast CPU check for blank endpapers/flyleaves (avoids wasting GPU cycles on empty pages)."""
    gray = np.asarray(pil.convert("L"))
    h, w = gray.shape
    # Ignore outermost 6% scanner edge borders
    y0, y1 = int(0.06 * h), int(0.94 * h)
    x0, x1 = int(0.06 * w), int(0.94 * w)
    crop = gray[y0:y1, x0:x1]
    # Adaptive local darkness vs page background (handles yellowed paper cleanly)
    med = float(np.median(crop))
    dark = crop < max(40, med - 45)
    ink_frac = float(dark.mean())
    return (ink_frac < 0.0018), round(ink_frac, 5)


def detect_repetition_loop(text: str, tok_count: int, max_tok: int) -> bool:
    if tok_count >= max_tok - 5:
        return True
    s = re.sub(r"\s+", " ", text).strip()
    if len(s) < 300:
        return False
    tail = s[-240:]
    # Check if a 30-char substring repeats >= 4 times in tail
    for k in (20, 35, 50):
        chunk = tail[-k:]
        if chunk.strip() and tail.count(chunk) >= 4:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-kind", required=True, choices=["dots", "chandra"])
    ap.add_argument("--adapter", default="NONE", help="LoRA adapter path or NONE for base zero-shot")
    ap.add_argument("--mode", choices=["1x", "2bands"], default="1x")
    ap.add_argument("--max-side", type=int, default=1536)
    ap.add_argument("--max-new-tokens", type=int, default=2560)
    ap.add_argument("--start-page", type=int, default=1, help="1-indexed inclusive")
    ap.add_argument("--end-page", type=int, default=0, help="1-indexed inclusive (0 = all)")
    ap.add_argument("--lang", choices=["auto", "fr", "de", "it", "en"], default="auto")
    ap.add_argument("--apply-cv-sperr", action="store_true", help="Apply pure-CPU CV Sperrdruck pass on German pages")
    args = ap.parse_args()

    assert_not_quarantined(args.source)
    reader = VolumeReader(args.source)
    n_total = len(reader)
    p_start = max(1, args.start_page)
    p_end = n_total if args.end_page <= 0 else min(n_total, args.end_page)

    out_dir = args.out_dir
    pages_dir = out_dir / "pages"
    raw_dir = out_dir / "raw"
    pages_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = out_dir / "manifest.jsonl"
    status_p = out_dir / "STATUS.json"

    from expC_finetune_cayley_ocr import generate_one, load_base_model, resize_image
    from expI_train_multiauthor_lora import MULTIAUTHOR_PROMPT
    from run_witness_b_18p import clean_chandra, clean_dots, CHANDRA_PROMPT, DOTS_PROMPT, slice_disjoint_bands, trim_margins
    from norm_witness_b import normalize_tex

    apply_wddm_guard(hard_worker_cap_mib=9500)
    use_adapter = args.adapter and args.adapter != "NONE"
    t_load = time.perf_counter()
    model, processor, mpath = load_base_model(args.model_kind, load_4bit=False)
    if use_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        model = model.merge_and_unload()
    model.eval()
    print(f"[WORKER] Loaded {args.model_kind} (adapter={args.adapter}) in {time.perf_counter()-t_load:.1f}s | {n_total} pages in {args.source.name}", flush=True)

    prompt = MULTIAUTHOR_PROMPT if use_adapter else (DOTS_PROMPT if args.model_kind == "dots" else CHANDRA_PROMPT)

    if args.apply_cv_sperr:
        from cv_sperrdruck_detector import annotate_tex_with_sperr, detect_sperrdruck_crops
        import tempfile, os

    done_times = []
    anomalies = 0
    blanks = 0
    processed = 0
    t_run = time.perf_counter()

    for pnum in range(p_start, p_end + 1):
        stem = f"p{pnum:04d}"
        tex_p = pages_dir / f"{stem}.tex"
        raw_p = raw_dir / f"{stem}.raw.txt"
        if tex_p.exists() and tex_p.stat().st_size > 10:
            processed += 1
            continue

        src_name, orig = reader.get_page(pnum - 1)
        is_blank, ink_frac = is_blank_page(orig)
        if is_blank:
            blanks += 1
            tex_p.write_text("% BLANK_PAGE\n", encoding="utf-8")
            raw_p.write_text("% BLANK_PAGE\n", encoding="utf-8")
            rec = {"page": pnum, "src_name": src_name, "wh": list(orig.size), "blank": True, "ink_frac": ink_frac, "sec": 0.0, "tok": 0, "chars": 0, "anomalies": []}
            with open(manifest_p, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")
            processed += 1
            continue

        t0 = time.perf_counter()
        if args.mode == "2bands":
            bands = slice_disjoint_bands(orig, target_bands=2)
            raw_parts, clean_parts, tot_tok = [], [], 0
            for b in bands:
                b_blank, _ = is_blank_page(b)
                if b_blank:
                    raw_parts.append("% BLANK_BAND")
                    continue
                bpil = resize_image(b, args.max_side)
                r, _, nt = generate_one(args.model_kind, model, processor, bpil, prompt, max_new_tokens=2048)
                raw_parts.append(r.strip())
                if use_adapter:
                    c = r.strip()
                else:
                    c = clean_dots(r) if args.model_kind == "dots" else clean_chandra(r)
                clean_parts.append(c.strip())
                tot_tok += nt
            raw_txt = "\n\n---BAND---\n\n".join(raw_parts)
            clean_txt = "\n\n".join(p for p in clean_parts if p) + "\n"
            max_cap = 2048 * len(bands)
        else:
            pil = resize_image(trim_margins(orig, pad=24), args.max_side)
            raw_txt, _, tot_tok = generate_one(args.model_kind, model, processor, pil, prompt, max_new_tokens=args.max_new_tokens)
            if use_adapter:
                clean_txt = raw_txt.strip() + "\n"
            else:
                clean_txt = (clean_dots(raw_txt) if args.model_kind == "dots" else clean_chandra(raw_txt))
                clean_txt = normalize_tex(clean_txt, strip_header=True, tag_norm=True, ita_trig=(args.lang == "it"))
            max_cap = args.max_new_tokens
        dt = time.perf_counter() - t0

        flags = []
        if detect_repetition_loop(clean_txt, tot_tok, max_cap):
            flags.append("LOOP_OR_MAXTOK")
        if len(clean_txt.strip()) < 40 and ink_frac > 0.015:
            flags.append("SHORT_ON_INK")
        if flags:
            anomalies += 1

        sperr_n = 0
        if args.apply_cv_sperr and args.lang in ("de", "auto"):
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                tmp_png = tf.name
            try:
                orig.save(tmp_png)
                dets = detect_sperrdruck_crops(tmp_png)
                clean_txt, applied = annotate_tex_with_sperr(clean_txt, dets, force_all_langs=(args.lang == "de"))
                sperr_n = len(applied)
            finally:
                try:
                    os.remove(tmp_png)
                except OSError:
                    pass

        raw_p.write_text(raw_txt, encoding="utf-8")
        tex_p.write_text(clean_txt, encoding="utf-8")
        done_times.append(dt)
        processed += 1
        wddm_yield(0.06, empty_cache=(processed % 5 == 0))

        rec = {
            "page": pnum, "src_name": src_name, "wh": list(orig.size), "blank": False,
            "ink_frac": ink_frac, "sec": round(dt, 2), "tok": tot_tok, "chars": len(clean_txt),
            "sperr_cv": sperr_n, "anomalies": flags,
        }
        with open(manifest_p, "a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")

        avg_s = sum(done_times) / max(1, len(done_times))
        rem = (p_end - pnum)
        eta_min = (rem * avg_s) / 60.0
        print(
            f"  [{pnum:4d}/{p_end}] {src_name:24s} | {dt:5.1f}s | {tot_tok:4d}tok | {len(clean_txt):4d}ch | ink={ink_frac:.3f} | flags={flags} | ETA={eta_min:.0f}m",
            flush=True,
        )

        if processed % 10 == 0 or pnum == p_end:
            st = {
                "source": str(args.source),
                "model_kind": args.model_kind,
                "adapter": args.adapter,
                "mode": args.mode,
                "range": [p_start, p_end],
                "done_pages": processed,
                "total_in_range": p_end - p_start + 1,
                "blanks": blanks,
                "anomalies": anomalies,
                "avg_sec_per_nonblank": round(avg_s, 2),
                "peak_vram_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                "elapsed_min": round((time.perf_counter() - t_run) / 60.0, 1),
                "eta_min": round(eta_min, 1),
            }
            status_p.write_text(json.dumps(st, indent=2), encoding="utf-8")

    avg_s = sum(done_times) / max(1, len(done_times))
    st_final = {
        "source": str(args.source),
        "model_kind": args.model_kind,
        "adapter": args.adapter,
        "mode": args.mode,
        "range": [p_start, p_end],
        "done_pages": processed,
        "total_in_range": p_end - p_start + 1,
        "blanks": blanks,
        "anomalies": anomalies,
        "avg_sec_per_nonblank": round(avg_s, 2),
        "peak_vram_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "elapsed_min": round((time.perf_counter() - t_run) / 60.0, 1),
        "eta_min": 0.0,
        "completed": True,
    }
    status_p.write_text(json.dumps(st_final, indent=2), encoding="utf-8")

    reader.close()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[WORKER COMPLETE] {out_dir} | processed={processed} | blanks={blanks} | anomalies={anomalies}", flush=True)


if __name__ == "__main__":
    main()
