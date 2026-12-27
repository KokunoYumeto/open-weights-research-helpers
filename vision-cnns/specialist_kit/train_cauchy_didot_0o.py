"""Foundry-Specific Self-Supervised Specialist: 1882 Gauthier-Villars Oldstyle `0` vs `o` (`cauchy_didot_0o_v1`).

Motivated directly by our honest cross-foundry audit on unseen Cauchy S1 V01 `p0028`:
  - Cross-publisher `digits_confusables_v1` (trained on tall cap-height lining `0` from
    Abel/Bianchi/Cayley/German) misclassified Gauthier-Villars oldstyle x-height `0` (24x25 px)
    as `letter_o` (p=0.86) — the exact same failure `dots.mocr` and `Qwen3-VL-8B` made (0/6).
  - Yet direct pixel measurement on Cauchy `p0028` showed Gauthier-Villars oldstyle `0` (24x25 px)
    is ~22% shorter and rounder than Roman prose `o` (25x32 px) — physically separable!
  - Here we apply Claude Opus 5.6's exact self-supervised foundry-adaptation recipe directly to
    Cauchy S1 V01 `pp. 46..265` (ZERO human gold labels — bootstrapped purely from our local
    `dots.mocr` draft `.tex` + multi-digit/equation numbers `(10)`, `(20)`, `= 0` vs French prose `o`),
    holding out `pp. 1..45` COMPLETELY UNSEEN for final live evaluation on `p0028`!

License: CC0 1.0 Universal (Public Domain Dedication).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import random
import re
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

KIT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(KIT_DIR))
import extract as E
import oof_trainer as T

import os
CAUCHY_ZIP = Path(os.environ.get("CAUCHY_S1V01_JP2_ZIP", "./scans/Cauchy_S1_V01_jp2.zip"))
CAUCHY_TEX_DIR = Path(os.environ.get("CAUCHY_S1V01_TEX_DIR", "./ocr/Cauchy_S1_V01/pages"))
CACHE_PATH = Path(os.environ.get("CAUCHY_0O_CACHE_NPZ", "./data/specialist_cnns_v1_cache/cauchy_s1v01_0o_p46_536.npz"))
MODELS_ROOT = KIT_DIR.parent / "models"


def _harvest_cauchy_page(args: tuple[int, str, str]) -> list[dict]:
    T.set_below_normal_priority()
    pg_num, jp2_name, tex_path = args
    try:
        with zipfile.ZipFile(CAUCHY_ZIP) as zf:
            raw = zf.read(jp2_name)
        pil = Image.open(io.BytesIO(raw)).convert("L")
        gray = np.asarray(pil)
    except Exception:
        return []
    tex = Path(tex_path).read_text(encoding="utf-8", errors="ignore")
    H, W = gray.shape
    bw = E.binarize_page(gray)
    tsv_lines = E.run_tesseract_tsv(gray, lang="eng")
    if not tsv_lines:
        return []
    med_h = E.estimate_med_h(bw, tsv_lines)

    # Gold-draft numbers containing `0` (multi-digit like 10, 20, 100 OR `= 0` / `(10)`)
    draft_nums_with_0 = set(re.findall(r"(?<!\d)(\d*0\d*)(?!\d)", tex))
    prose_words = E.extract_prose_words_gold(tex)
    pid = f"cauchy_s1v01_p{pg_num:04d}"

    samps = []
    seen = set()
    for ln in tsv_lines:
        ly0, ly1 = ln["y0"], ln["y1"]
        ws = ln["words"]
        for i, w in enumerate(ws):
            if w["conf"] < 55:
                continue
            raw_t = w["text"].strip()

            # 1. Harvest Gauthier-Villars oldstyle `0` from:
            #    (a) Multi-digit numbers containing `0` matching draft .tex (e.g. (10), 20, 100, 30)
            #    (b) Standalone `0` immediately after `=` (e.g. `= 0`, `= 0,`)
            m_num = re.fullmatch(r"(\(?)(\d*0\d*)([).,;:]?)", raw_t)
            if m_num:
                num_s = m_num.group(2)
                is_after_eq = (i > 0 and ws[i - 1]["text"].strip() == "=")
                is_multi = (len(num_s) >= 2 and num_s in draft_nums_with_0)
                if is_multi or (num_s == "0" and is_after_eq):
                    x0, x1 = max(0, w["x0"] - 4), min(W, w["x1"] + 4)
                    y0, y1 = max(0, w["y0"] - int(0.40 * med_h)), min(H, w["y1"] + int(0.35 * med_h))
                    ccs = E.merge_vertical_components(bw[y0:y1, x0:x1], x0, y0, med_h)
                    # Filter tiny commas/periods so `0,` leaves just `0`!
                    ccs = [c for c in ccs if c["h"] >= 0.45 * med_h and c["w"] >= 0.16 * med_h]
                    has_lp = 1 if m_num.group(1) == "(" else 0
                    has_rp = 1 if m_num.group(3) == ")" else 0
                    if len(ccs) == len(num_s) + has_lp + has_rp:
                        d_ccs = ccs[has_lp : len(ccs) - has_rp if has_rp else len(ccs)]
                        for ch, cc in zip(num_s, d_ccs):
                            if ch == "0":
                                bk = (cc["x"], cc["y"], cc["w"], cc["h"])
                                if bk not in seen:
                                    seen.add(bk)
                                    p2, g6 = E.make_2ch_patch(gray, cc, med_h, ly0, ly1)
                                    samps.append({"page_id": pid, "label": "oldstyle_0", "patch": p2, "geo": g6})
                continue

            # 2. Harvest Gauthier-Villars Roman prose `o` from clean French words (len >= 4)
            clean_w = re.sub(r"^[^A-Za-zÀ-ÖØ-öø-ÿ]+|[^A-Za-zÀ-ÖØ-öø-ÿ]+$", "", raw_t)
            if len(clean_w) >= 4 and "o" in clean_w and not any(lig in clean_w.lower() for lig in ("fi", "fl", "ff")):
                fk = E.fold_for_anchor(clean_w)
                cands = prose_words.get(fk)
                if cands and len(cands) == 1:
                    gw = next(iter(cands))
                    if len(gw) == len(clean_w) and "o" in gw:
                        x0, x1 = max(0, w["x0"] - 3), min(W, w["x1"] + 3)
                        y0, y1 = max(0, w["y0"] - int(0.45 * med_h)), min(H, w["y1"] + int(0.30 * med_h))
                        ccs = E.merge_vertical_components(bw[y0:y1, x0:x1], x0, y0, med_h)
                        ccs = [c for c in ccs if c["h"] >= 0.45 * med_h and c["w"] >= 0.14 * med_h]
                        if len(ccs) == len(gw):
                            for ch, cc in zip(gw, ccs):
                                if ch == "o":
                                    bk = (cc["x"], cc["y"], cc["w"], cc["h"])
                                    if bk not in seen:
                                        seen.add(bk)
                                        p2, g6 = E.make_2ch_patch(gray, cc, med_h, ly0, ly1)
                                        samps.append({"page_id": pid, "label": "letter_o", "patch": p2, "geo": g6})
    return samps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harvest-only", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    T.set_below_normal_priority()
    if CACHE_PATH.exists():
        z = np.load(CACHE_PATH, allow_pickle=True)
        X, G, labels, page_ids = z["X"], z["G"], z["labels"], z["page_ids"]
        print(f"Loaded Cauchy 0/o cache: {len(X)} crops from {CACHE_PATH}", flush=True)
    else:
        with zipfile.ZipFile(CAUCHY_ZIP) as zf:
            jp2s = sorted(n for n in zf.namelist() if n.lower().endswith(".jp2"))
        # Strictly pages 46..536 (ZERO overlap with held-out unseen test range pp. 1..45!)
        jobs = []
        for pg in range(46, len(jp2s) + 1):
            tp = CAUCHY_TEX_DIR / f"p{pg:04d}.tex"
            if tp.exists():
                jobs.append((pg, jp2s[pg - 1], str(tp)))
        t0 = time.time()
        all_s = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for i, res in enumerate(ex.map(_harvest_cauchy_page, jobs, chunksize=4), 1):
                all_s.extend(res)
                if i % 50 == 0 or i == len(jobs):
                    print(f"  Cauchy S1 V01 harvest {i}/{len(jobs)} pp -> {len(all_s)} crops ({time.time()-t0:.1f}s)", flush=True)
        zeros = [s for s in all_s if s["label"] == "oldstyle_0"]
        os_all = [s for s in all_s if s["label"] == "letter_o"]
        rng = random.Random(42)
        if len(os_all) > max(2000, 4 * len(zeros)):
            os_all = rng.sample(os_all, max(2000, 4 * len(zeros)))
        kept = zeros + os_all
        rng.shuffle(kept)
        print(f"Cauchy S1 V01 (pp. 46-536): oldstyle_0={len(zeros)}, letter_o={len(os_all)} (raw o={sum(1 for s in all_s if s['label']=='letter_o')})", flush=True)
        X = np.stack([s["patch"] for s in kept], axis=0).astype(np.uint8)
        G = np.stack([s["geo"] for s in kept], axis=0).astype(np.float32)
        labels = np.array([s["label"] for s in kept], dtype=object)
        page_ids = np.array([s["page_id"] for s in kept], dtype=object)
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(CACHE_PATH, X=X, G=G, labels=labels, page_ids=page_ids)

        # Save visual contact sheet of Cauchy oldstyle 0 vs Roman o
        vis = []
        for lbl in ("oldstyle_0", "letter_o"):
            idx = np.flatnonzero(labels == lbl)[:10]
            strip = np.full((46, 130 + 10 * 92), 245, dtype=np.uint8)
            cv2.putText(strip, f"{lbl} ({int((labels==lbl).sum())})", (4, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.40, 0, 1, cv2.LINE_AA)
            for ci, ii in enumerate(idx):
                x0 = 130 + ci * 92
                strip[3:43, x0 + 2 : x0 + 42] = 255 - X[ii, 0]
                strip[3:43, x0 + 46 : x0 + 86] = 255 - X[ii, 1]
                cv2.rectangle(strip, (x0 + 1, 2), (x0 + 42, 43), 180, 1)
                cv2.rectangle(strip, (x0 + 45, 2), (x0 + 86, 43), 120, 1)
            vis.append(strip)
        cv2.imwrite(str(CACHE_PATH.parent / "cauchy_0o_contact_sheet.png"), np.vstack(vis))

    if args.harvest_only:
        return

    # Train 1-channel isolated-ink (plus 6 DPI-independent geometry ratios: w/med_h, h/med_h, aspect!)
    # Using 1-ch isolated ink prevents cheating from surrounding French prose letters vs commas/digits!
    class_names = ["oldstyle_0", "letter_o"]
    y = np.array([0 if l == "oldstyle_0" else 1 for l in labels], dtype=np.int64)
    T.run_2round_oof(
        X[:, 0:1, :, :], G, y, [str(p) for p in page_ids], class_names,
        MODELS_ROOT / "cauchy_didot_0o_iso_v1",
        epochs_r1=10, epochs_r2=12, batch_size=128, clean_thresh=0.15, device="cpu", n_threads=6,
    )


if __name__ == "__main__":
    main()
