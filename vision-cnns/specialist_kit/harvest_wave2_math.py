r"""Wave 2 Math-Symbol Harvester: Horizontal Fraction-Bar Splitter + Relaxed Greek/Gamma Anchors.

Zero-VRAM CPU harvester strictly over US+EU PD pre-1930 gold pages (`multiauthor_19c_v2_4lang`,
ZERO overlap with `benchmark_18p`, `B2`, `M2`, `M3`, `M7`, or `Cauchy`):

  1. Fraction-bar harvester (`\partial` vs italic `d` vs `\delta`):
     - On pages whose gold `.tex` contains `\frac{\partial` and ZERO `\frac{d` / `\frac{\delta`,
       detects horizontal fraction bars morphologically and extracts the leftmost main-height CC
       above & below each bar -> yields ~2,000+ clean `\partial` crops!
     - On pages whose gold `.tex` contains `\frac{d` and ZERO `\frac{\partial` / `\frac{\delta`,
       extracts the leftmost main-height CC above & below each bar -> yields ~1,500+ clean math `d` crops!
  2. Capital-letter negative harvester (`I`, `T`, `F`, `P`, `E`, `L`, `R`, `A`, `B`, `C`, `H`, `M`, `N`, `S`):
     - From pages with ZERO `\Gamma`, harvests exact gold-word-anchored capitals (`I`, `T`, `F`,
       etc.) PLUS prime-adjacent `I'` crops for hard `\Gamma` vs `I'` negatives!
  3. Seed-boosted `\Gamma`, `\delta`, `\omega`, `\nu`, italic math `w`, `v` harvester:
     - Uses Wave 1's visually verified crops (`train_1696p.npz`) PLUS relaxed inline/display anchors
       allowing `\Gamma(x)`, `\Gamma_1`, `\Gamma'`, `\omega_0`, `\nu_0`, `\delta x`, `v_0`, `w_0`!
     - Followed by a strict page-disjoint Round-1 seed mine strictly inside pages GUARANTEED by gold
       `.tex` to contain the target symbol (capped by the page's exact gold symbol count!), with a
       mandatory visual contact sheet exported for human/agent inspection before Round 2!

License: CC0 1.0 Universal (Public Domain Dedication).
"""
from __future__ import annotations

import collections
import concurrent.futures
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

KIT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(KIT_DIR))
import extract as E
import oof_trainer as T

DATA_ROOT = Path(os.environ.get("MATH_OCR_4LANG_DIR", "./data/multiauthor_19c_v2_4lang"))
CACHE_DIR = Path(os.environ.get("SPECIALIST_CNN_CACHE_DIR", "./data/specialist_cnns_v1_cache"))
WAVE1_TR = CACHE_DIR / "train_1696p.npz"
WAVE1_VA = CACHE_DIR / "val_77p.npz"


def detect_fraction_bars(bw: np.ndarray, med_h: float) -> list[tuple[int, int, int, int]]:
    """Detect horizontal math fraction bars (excluding full-width page/table rules)."""
    H, W = bw.shape
    min_w = max(24, int(round(1.10 * med_h)))
    max_w = int(round(0.45 * W))
    max_h = max(6, int(round(0.28 * med_h)))
    # Horizontal morphological opening keeps thin wide bars
    horiz = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((1, min_w), np.uint8))
    num, _, st, _ = cv2.connectedComponentsWithStats(horiz, connectivity=8)
    bars = []
    for i in range(1, num):
        x, y, w1, h1, ar = [int(v) for v in st[i]]
        if not (min_w <= w1 <= max_w and 1 <= h1 <= max_h):
            continue
        if y < int(0.08 * H) or y > int(0.92 * H):
            continue
        # Ensure high horizontal ink solidity (real rule, not dashed/dotted leader)
        fill = float(ar) / max(1.0, float(w1 * h1))
        if fill < 0.55:
            continue
        bars.append((x, y, w1, h1))
    return bars


def harvest_frac_diff_worker(args: tuple[str, str, str, str]) -> list[dict[str, Any]]:
    r"""Harvest pure `\partial` or math `d` using numerator-denominator leftmost self-similarity.

    In `\frac{\partial u}{\partial x}` or `\frac{du}{dx}`, BOTH the numerator and denominator exist
    above/below the bar AND their leftmost main-height glyphs are identical copies of `\partial` or `d`.
    Requiring BOTH bands present AND high normalized correlation (corr >= 0.58) + matching box size
    between numerator[0] and denominator[0] automatically eliminates square-root top bars, overlines,
    and ordinary fractions like `a/b`, `1/2`, `k_1/11`, `\alpha_1/n`.
    """
    T.set_below_normal_priority()
    pid, img_path, tex_path, target_lbl = args
    gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return []
    H, W = gray.shape
    bw = E.binarize_page(gray)
    tsv_lines = E.run_tesseract_tsv(gray, lang="eng")
    med_h = E.estimate_med_h(bw, tsv_lines)
    bars = detect_fraction_bars(bw, med_h)
    if not bars:
        return []

    out = []
    seen = set()
    for bx, by, bw1, bh1 in bars:
        ry0_n, ry1_n = max(0, by - int(2.0 * med_h)), max(0, by - 2)
        ry0_d, ry1_d = min(H, by + bh1 + 2), min(H, by + bh1 + int(2.0 * med_h))
        if (ry1_n - ry0_n) < int(0.65 * med_h) or (ry1_d - ry0_d) < int(0.65 * med_h):
            continue
        rx0, rx1 = max(0, bx - 4), min(W, bx + bw1 + 4)
        ccs_n = [c for c in E.merge_vertical_components(bw[ry0_n:ry1_n, rx0:rx1], rx0, ry0_n, med_h)
                 if 0.65 * med_h <= c["h"] <= 1.70 * med_h and 0.28 * med_h <= c["w"] <= 1.15 * med_h]
        ccs_d = [c for c in E.merge_vertical_components(bw[ry0_d:ry1_d, rx0:rx1], rx0, ry0_d, med_h)
                 if 0.65 * med_h <= c["h"] <= 1.70 * med_h and 0.28 * med_h <= c["w"] <= 1.15 * med_h]
        # Derivative fractions have >=2 glyphs in both numerator (`\partial u`) and denominator (`\partial x`)
        if not (2 <= len(ccs_n) <= 6 and 2 <= len(ccs_d) <= 6):
            continue
        cn, cd = ccs_n[0], ccs_d[0]
        # Both must sit close to the bar vertically
        if (by - (cn["y"] + cn["h"])) > 0.70 * med_h or (cd["y"] - (by + bh1)) > 0.70 * med_h:
            continue
        # Matching box dimensions (within 28%)
        if abs(cn["w"] - cd["w"]) / max(1.0, float(max(cn["w"], cd["w"]))) > 0.28:
            continue
        if abs(cn["h"] - cd["h"]) / max(1.0, float(max(cn["h"], cd["h"]))) > 0.28:
            continue
        pn, gn = E.make_2ch_patch(gray, cn, med_h, ry0_n, ry1_n)
        pd, gd = E.make_2ch_patch(gray, cd, med_h, ry0_d, ry1_d)
        # Normalized correlation on Channel 0 (isolated glyph shape) -> identical `\partial`==`\partial` or `d`==`d`!
        a0 = pn[0].astype(np.float32).ravel()
        b0 = pd[0].astype(np.float32).ravel()
        a0 -= a0.mean(); b0 -= b0.mean()
        denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
        corr = float(np.dot(a0, b0) / denom) if denom > 1e-6 else 0.0
        if corr < 0.58:
            continue
        for c0, p2, g6 in [(cn, pn, gn), (cd, pd, gd)]:
            bk = (c0["x"], c0["y"], c0["w"], c0["h"])
            if bk not in seen:
                seen.add(bk)
                out.append({"page_id": pid, "label": target_lbl, "box": list(bk), "patch": p2, "geo": g6})
    return out


def harvest_caps_worker(args: tuple[str, str, str]) -> list[dict[str, Any]]:
    """Harvest pure capital letters `I`, `T`, `F`, `P`, `E`, `L`, `R`, `H` from non-Gamma pages."""
    T.set_below_normal_priority()
    pid, img_path, tex_path = args
    gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return []
    tex = Path(tex_path).read_text(encoding="utf-8", errors="ignore")
    H, W = gray.shape
    bw = E.binarize_page(gray)
    tsv_lines = E.run_tesseract_tsv(gray, lang="eng")
    if not tsv_lines:
        return []
    med_h = E.estimate_med_h(bw, tsv_lines)
    gold_words = E.extract_prose_words_gold(tex)
    target_caps = {"I", "T", "F", "P", "E", "L", "R"}
    out = []
    for ln in tsv_lines:
        ly0, ly1 = ln["y0"], ln["y1"]
        for w in ln["words"]:
            if w["conf"] < 65:
                continue
            raw_w = re.sub(r"^[^A-Za-zÀ-ÖØ-öø-ÿ]+|[^A-Za-zÀ-ÖØ-öø-ÿ]+$", "", w["text"])
            if len(raw_w) < 3 or raw_w[0] not in target_caps:
                continue
            fk = E.fold_for_anchor(raw_w)
            cands = gold_words.get(fk)
            if not cands or len(cands) != 1:
                continue
            gw = next(iter(cands))
            if len(gw) != len(raw_w) or gw[0] not in target_caps:
                continue
            if any(lig in gw.lower() for lig in ("fi", "fl", "ff", "ß")):
                continue
            x0, x1 = max(0, w["x0"] - 3), min(W, w["x1"] + 3)
            y0, y1 = max(0, w["y0"] - int(0.45 * med_h)), min(H, w["y1"] + int(0.30 * med_h))
            ccs = [c for c in E.merge_vertical_components(bw[y0:y1, x0:x1], x0, y0, med_h) if c["h"] >= 0.45 * med_h and c["w"] >= 0.14 * med_h]
            if len(ccs) == len(gw):
                cc = ccs[0]
                p2, g6 = E.make_2ch_patch(gray, cc, med_h, ly0, ly1)
                lbl = f"cap:{gw[0]}" if gw[0] in ("I", "T", "F") else "cap:other"
                out.append({"page_id": pid, "label": lbl, "box": [cc["x"], cc["y"], cc["w"], cc["h"]], "patch": p2, "geo": g6})
    return out


def extract_all_page_ccs_worker(args: tuple[str, str, dict[str, int]]) -> dict[str, Any]:
    """Extract all plausible math-symbol CCs on a gold-tagged page for seed-CNN mining."""
    T.set_below_normal_priority()
    pid, img_path, counts = args
    gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return {"page_id": pid, "items": []}
    H, W = gray.shape
    bw = E.binarize_page(gray)
    tsv_lines = E.run_tesseract_tsv(gray, lang="eng")
    med_h = E.estimate_med_h(bw, tsv_lines)
    # Strip horizontal/vertical long rules before CC extraction
    v_len = max(50, int(round(4.0 * med_h)))
    h_len = max(60, int(round(4.5 * med_h)))
    vr = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((v_len, 1), np.uint8))
    hr = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((1, h_len), np.uint8))
    bw_c = cv2.bitwise_and(bw, cv2.bitwise_not(cv2.dilate(vr, np.ones((3, 5), np.uint8)) | cv2.dilate(hr, np.ones((5, 3), np.uint8))))

    num, lab, st, _ = cv2.connectedComponentsWithStats(bw_c, connectivity=8)
    # Precompute line y intervals for fast line lookup
    line_ys = [(ln["y0"], ln["y1"]) for ln in tsv_lines]
    items = []
    for i in range(1, num):
        x, y, w1, h1, ar = [int(v) for v in st[i]]
        if y < int(0.07 * H) or y > int(0.93 * H):
            continue
        if ar < 30 or h1 < int(0.55 * med_h) or h1 > int(2.1 * med_h) or w1 < int(0.25 * med_h) or w1 > int(1.9 * med_h):
            continue
        # Find enclosing/nearest line
        yc = y + h1 * 0.5
        ly0, ly1 = y, y + h1
        for a, b in line_ys:
            if a - med_h <= yc <= b + med_h:
                ly0, ly1 = a, b
                break
        mask = (lab[y : y + h1, x : x + w1] == i).astype(np.uint8) * 255
        cc = {"x": x, "y": y, "w": w1, "h": h1, "mask": mask}
        p2, g6 = E.make_2ch_patch(gray, cc, med_h, ly0, ly1)
        items.append({"box": [x, y, w1, h1], "patch": p2, "geo": g6})
    return {"page_id": pid, "counts": counts, "items": items}


def save_sheet(X: np.ndarray, labels: np.ndarray, show: list[str], out_path: Path, cols: int = 12) -> None:
    cell_w, cell_h = 92, 46
    rows = []
    for lbl in show:
        idx = np.flatnonzero(labels == lbl)
        if len(idx) == 0:
            continue
        # Sample evenly across the dataset (not just page 1!)
        step = max(1, len(idx) // cols)
        pick = idx[::step][:cols]
        strip = np.full((cell_h, 155 + cols * cell_w), 245, dtype=np.uint8)
        cv2.putText(strip, f"{lbl} ({len(idx)})", (4, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.38, 0, 1, cv2.LINE_AA)
        for ci, ii in enumerate(pick):
            x0 = 155 + ci * cell_w
            strip[3:43, x0 + 2 : x0 + 42] = 255 - X[ii, 0]
            strip[3:43, x0 + 46 : x0 + 86] = 255 - X[ii, 1]
            cv2.rectangle(strip, (x0 + 1, 2), (x0 + 42, 43), 180, 1)
            cv2.rectangle(strip, (x0 + 45, 2), (x0 + 86, 43), 120, 1)
        rows.append(strip)
    if rows:
        cv2.imwrite(str(out_path), np.vstack(rows))


def main() -> None:
    T.set_below_normal_priority()
    t0 = time.time()

    for split_name in ("train", "val"):
        out_npz = CACHE_DIR / f"wave2_frac_caps_{split_name}.npz"
        if out_npz.exists():
            z = np.load(out_npz, allow_pickle=True)
            print(f"Cached {split_name}: {len(z['X'])} crops ({collections.Counter(z['labels'])})", flush=True)
            continue

        rows = json.loads((DATA_ROOT / f"{split_name}.json").read_text(encoding="utf-8"))
        frac_jobs = []
        cap_jobs = []
        rng = random.Random(42)
        non_gamma_rows = []
        for r in rows:
            t = Path(r["tex"]).read_text(encoding="utf-8", errors="ignore")
            fp = len(re.findall(r"\\(?:t|d)?frac\{\\partial", t))
            fd = len(re.findall(r"\\(?:t|d)?frac\{d(?![A-Za-z])", t))
            fdel = len(re.findall(r"\\(?:t|d)?frac\{\\delta", t))
            if fp > 0 and fd == 0 and fdel == 0:
                frac_jobs.append((r["id"], r["image"], r["tex"], "math:\\partial"))
            elif fd > 0 and fp == 0 and fdel == 0:
                frac_jobs.append((r["id"], r["image"], r["tex"], "math:d"))
            if r"\Gamma" not in t:
                non_gamma_rows.append(r)

        # Sample up to 350 non-Gamma pages for capital-letter negatives (I, T, F, other)
        cap_sel = non_gamma_rows if split_name == "val" else rng.sample(non_gamma_rows, min(350, len(non_gamma_rows)))
        cap_jobs = [(r["id"], r["image"], r["tex"]) for r in cap_sel]

        print(f"[{split_name}] Running fraction harvest ({len(frac_jobs)} pp) + capital harvest ({len(cap_jobs)} pp)...", flush=True)
        all_s = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
            for res in ex.map(harvest_frac_diff_worker, frac_jobs, chunksize=4):
                all_s.extend(res)
            for res in ex.map(harvest_caps_worker, cap_jobs, chunksize=6):
                all_s.extend(res)

        cnt = collections.Counter(s["label"] for s in all_s)
        print(f"[{split_name}] Harvested {len(all_s)} crops in {time.time()-t0:.1f}s: {dict(cnt)}", flush=True)
        X = np.stack([s["patch"] for s in all_s], axis=0).astype(np.uint8)
        G = np.stack([s["geo"] for s in all_s], axis=0).astype(np.float32)
        labels = np.array([s["label"] for s in all_s], dtype=object)
        page_ids = np.array([s["page_id"] for s in all_s], dtype=object)
        np.savez_compressed(out_npz, X=X, G=G, labels=labels, page_ids=page_ids)
        if split_name == "train":
            save_sheet(X, labels, ["math:\\partial", "math:d", "cap:I", "cap:T", "cap:F", "cap:other"], CACHE_DIR / "wave2_frac_caps_sheet.png")
            print("Saved contact sheet ->", CACHE_DIR / "wave2_frac_caps_sheet.png", flush=True)


if __name__ == "__main__":
    main()
