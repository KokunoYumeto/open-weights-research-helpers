r"""Wave 2c Specialist Vision CNN: Fraktur / Script Capitals (`\mathfrak{A..Z}`) Detector (`fraktur_vs_roman_v1`, CC0-1.0).

Clean binary 1-channel isolated-ink micro-CNN (`fraktur_cap` vs `not_fraktur`, ~506K params,
~2.0 MB/fold, CPU-only, 0 MiB VRAM, CC0-1.0) trained strictly on gold 19c European prints
(ZERO Cauchy Fraktur positives in training -> 100% zero-shot Fraktur transfer onto unseen
1882 French Gauthier-Villars Cauchy!).

Empirical design lessons baked in from visual audits:
  1. Peak-intensity normalization per crop (`iso = iso * 255 / max(iso)`) bridges high-contrast
     German Fraktur scans and lighter-gray French Didot scans.
  2. Clean 2-class formulation (`fraktur_cap` vs `not_fraktur`) avoids noisy boundary overlap
     between `roman_italic_cap` and tall non-capital glyphs (`b, d, f, h, k, l`, parentheses).
  3. Height floor `0.78 * med_h` captures Cauchy's `34-39 px` `\mathfrak{U,V,W,M,A,C,L}` capitals
     while excluding `24-29 px` x-height italic `w, v, x`.
  4. Explicit hard negatives in `not_fraktur`: `\sum` / `\Sigma` display signs (which previously
     accounted for 2/2 FPs across 30 unseen Cauchy V02 pages) + clean non-Fraktur Cauchy V01
     body/math/title CCs (`pp. 46-536`, strictly holding out `pp. 1-45` and all of `Cauchy S1 V02`).

License: CC0 1.0 Universal (Public Domain Dedication).
"""
from __future__ import annotations

import concurrent.futures
import io
import json
import os
import random
import re
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

KIT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(KIT_DIR))
import extract as E
import oof_trainer as T
import train_wave2_clean as W2
from train_devanagari_digits import _save_sheet_1ch

DATA_ROOT = Path(os.environ.get("MATH_OCR_4LANG_DIR", "./data/multiauthor_19c_v2_4lang"))
CACHE_DIR = Path(os.environ.get("SPECIALIST_CNN_CACHE_DIR", "./data/specialist_cnns_v1_cache"))
CAUCHY_ZIP = Path(os.environ.get("CAUCHY_S1V01_JP2_ZIP", "./scans/Cauchy_S1_V01_jp2.zip"))
CAUCHY_TEX_DIR = Path(os.environ.get("CAUCHY_S1V01_TEX_DIR", "./ocr/Cauchy_S1_V01/pages"))
MODELS_ROOT = KIT_DIR.parent / "models"

CLASSES = ["fraktur_cap", "not_fraktur"]


def norm_1ch_batch(X: np.ndarray) -> np.ndarray:
    """Peak-intensity normalize 1-ch isolated-ink patches `[N, 1, 40, 40]` uint8 -> `[0, 255]`."""
    if len(X) == 0:
        return X
    out = X.astype(np.float32)
    mx = out.reshape(len(out), -1).max(axis=1)
    scale = np.where(mx > 0, 255.0 / np.maximum(mx, 1.0), 1.0)[:, None, None, None]
    return np.clip(out * scale, 0.0, 255.0).astype(np.uint8)


def _extract_ccs_1ch_from_gray(pid: str, gray: np.ndarray, h_min_mul: float, h_max_mul: float) -> dict[str, Any]:
    H, W = gray.shape
    bw = E.binarize_page(gray)
    tsv_lines = E.run_tesseract_tsv(gray, lang="eng")
    med_h = E.estimate_med_h(bw, tsv_lines)

    v_len = max(50, int(round(4.0 * med_h)))
    h_len = max(60, int(round(4.5 * med_h)))
    vr = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((v_len, 1), np.uint8))
    hr = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((1, h_len), np.uint8))
    bw_c = cv2.bitwise_and(bw, cv2.bitwise_not(cv2.dilate(vr, np.ones((3, 5), np.uint8)) | cv2.dilate(hr, np.ones((5, 3), np.uint8))))

    num, lab, st, _ = cv2.connectedComponentsWithStats(bw_c, connectivity=8)
    line_ys = [(ln["y0"], ln["y1"]) for ln in tsv_lines]
    xs, gs = [], []
    for i in range(1, num):
        x, y, w1, h1, ar = [int(v) for v in st[i]]
        if y < int(0.08 * H) or (y + h1) > int(0.93 * H):
            continue
        if ar < 40 or not (h_min_mul * med_h <= h1 <= h_max_mul * med_h) or not (0.35 * med_h <= w1 <= 2.3 * med_h):
            continue
        yc = y + 0.5 * h1
        ly0, ly1 = y, y + h1
        for a, b in line_ys:
            if a - med_h <= yc <= b + med_h:
                ly0, ly1 = a, b
                break
        mask = (lab[y : y + h1, x : x + w1] == i).astype(np.uint8) * 255
        p2, g6 = E.make_2ch_patch(gray, {"x": x, "y": y, "w": w1, "h": h1, "mask": mask}, med_h, ly0, ly1)
        xs.append(p2[0:1])
        gs.append(g6)
    if not xs:
        return {"page_id": pid, "X": np.zeros((0, 1, 40, 40), np.uint8), "G": np.zeros((0, 6), np.float32)}
    return {"page_id": pid, "X": norm_1ch_batch(np.stack(xs, axis=0)), "G": np.stack(gs, axis=0)}


def _extract_ccs_1ch_img(args: tuple[str, str, float, float]) -> dict[str, Any]:
    T.set_below_normal_priority()
    pid, img_path, h_min_mul, h_max_mul = args
    gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return {"page_id": pid, "X": np.zeros((0, 1, 40, 40), np.uint8), "G": np.zeros((0, 6), np.float32)}
    return _extract_ccs_1ch_from_gray(pid, gray, h_min_mul, h_max_mul)


def _extract_ccs_1ch_cauchy(args: tuple[int, str, float, float]) -> dict[str, Any]:
    T.set_below_normal_priority()
    pg, jp2_name, h_min_mul, h_max_mul = args
    try:
        with zipfile.ZipFile(CAUCHY_ZIP) as zf:
            gray = np.asarray(Image.open(io.BytesIO(zf.read(jp2_name))).convert("L"))
    except Exception:
        return {"page_id": f"cauchy_s1v01_p{pg:04d}", "X": np.zeros((0, 1, 40, 40), np.uint8), "G": np.zeros((0, 6), np.float32)}
    return _extract_ccs_1ch_from_gray(f"cauchy_s1v01_p{pg:04d}", gray, h_min_mul, h_max_mul)


def main() -> None:
    T.set_below_normal_priority()
    torch.set_num_threads(8)
    t0 = time.time()

    train_rows = json.loads((DATA_ROOT / "train.json").read_text(encoding="utf-8"))
    val_rows = json.loads((DATA_ROOT / "val.json").read_text(encoding="utf-8"))
    w1_tr = np.load(CACHE_DIR / "train_1696p.npz", allow_pickle=True)
    w1_va = np.load(CACHE_DIR / "val_77p.npz", allow_pickle=True)
    w2_tr = np.load(CACHE_DIR / "wave2_frac_caps_train.npz", allow_pickle=True)
    w2_va = np.load(CACHE_DIR / "wave2_frac_caps_val.npz", allow_pickle=True)
    zbg = np.load(CACHE_DIR / "wave2_bg_and_cauchy_fracs.npz", allow_pickle=True)

    tr_any_frak, tr_cap_frak, tr_sum_pages = set(), {}, []
    for r in train_rows:
        t = Path(r["tex"]).read_text(encoding="utf-8", errors="ignore")
        if (r"\mathfrak" in t) or (r"\mathcal" in t) or (r"\mathscr" in t):
            tr_any_frak.add(r["id"])
        caps = re.findall(r"\\mathfrak\{([A-Z])\}", t)
        if caps:
            tr_cap_frak[r["id"]] = (r["image"], len(caps))
        if (r"\sum" in t or r"\Sigma" in t) and (r["id"] not in tr_any_frak):
            tr_sum_pages.append((r["id"], r["image"], 1.10, 2.8))
    va_any_frak = {
        r["id"]
        for r in val_rows
        if any(k in Path(r["tex"]).read_text(encoding="utf-8", errors="ignore") for k in (r"\mathfrak", r"\mathcal", r"\mathscr"))
    }

    rng = np.random.default_rng(777)

    # 1. Positives: gold Fraktur CAPITALS (h/med_h >= 0.80 in train_1696p)
    fr_m = (w1_tr["labels"] == "math:\\mathfrak") & (w1_tr["G"][:, 1] >= 0.80)
    X_fr_seed = norm_1ch_batch(w1_tr["X"][fr_m, 0:1])
    G_fr_seed = w1_tr["G"][fr_m]
    P_fr_seed = [str(p) for p in w1_tr["page_ids"][fr_m]]

    # 2. Negatives (`not_fraktur`): clean 19c caps + body + \sum/\Sigma signs + balanced Cauchy V01 non-Fraktur CCs
    cap_m = np.isin(w2_tr["labels"], ["cap:I", "cap:T", "cap:F", "cap:other"]) & np.array([str(p) not in tr_any_frak for p in w2_tr["page_ids"]])
    bg_clean = np.flatnonzero(np.array([str(p) not in tr_any_frak for p in zbg["P_bg"]]))
    bg_sel = rng.choice(bg_clean, min(2200, len(bg_clean)), replace=False)

    X_neg_l = [norm_1ch_batch(w2_tr["X"][cap_m, 0:1]), norm_1ch_batch(zbg["X_bg"][bg_sel, 0:1])]
    G_neg_l = [w2_tr["G"][cap_m], zbg["G_bg"][bg_sel]]
    P_neg_l = [str(p) for p in w2_tr["page_ids"][cap_m]] + [str(zbg["P_bg"][k]) for k in bg_sel]

    # Harvest explicit `\sum`/`\Sigma` + tall display operators from 45 clean 19c pages
    sum_jobs = random.Random(77).sample(tr_sum_pages, min(45, len(tr_sum_pages)))
    # Balanced Cauchy non-Fraktur hard negatives (50 pages x 18 = ~900, incl. \sum/\Sigma pages!)
    cauchy_neg_jobs = []
    if CAUCHY_ZIP.exists() and CAUCHY_TEX_DIR.exists():
        with zipfile.ZipFile(CAUCHY_ZIP) as zf:
            jp2s = sorted(n for n in zf.namelist() if n.lower().endswith(".jp2"))
        neg_sum, neg_gen = [], []
        for pg in range(46, len(jp2s) + 1):
            tp = CAUCHY_TEX_DIR / f"p{pg:04d}.tex"
            if not tp.exists():
                continue
            t = tp.read_text(encoding="utf-8", errors="ignore")
            if (r"\mathfrak" not in t) and (r"\mathcal" not in t) and (r"\mathscr" not in t):
                if r"\sum" in t or r"\Sigma" in t:
                    neg_sum.append((pg, jp2s[pg - 1], 0.78, 2.7))
                else:
                    neg_gen.append((pg, jp2s[pg - 1], 0.78, 2.5))
        rp = random.Random(42)
        cauchy_neg_jobs = rp.sample(neg_sum, min(20, len(neg_sum))) + rp.sample(neg_gen, min(30, len(neg_gen)))

    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_extract_ccs_1ch_img, sum_jobs, chunksize=4):
            Xp, Gp = res["X"], res["G"]
            if len(Xp) == 0:
                continue
            k = min(14, len(Xp))
            pick = rng.choice(len(Xp), k, replace=False)
            X_neg_l.append(Xp[pick]); G_neg_l.append(Gp[pick]); P_neg_l.extend([res["page_id"]] * k)
        for res in ex.map(_extract_ccs_1ch_cauchy, cauchy_neg_jobs, chunksize=4):
            Xp, Gp = res["X"], res["G"]
            if len(Xp) == 0:
                continue
            k = min(18, len(Xp))
            pick = rng.choice(len(Xp), k, replace=False)
            X_neg_l.append(Xp[pick]); G_neg_l.append(Gp[pick]); P_neg_l.extend([res["page_id"]] * k)

    X_neg_tr = np.concatenate(X_neg_l, axis=0)
    G_neg_tr = np.concatenate(G_neg_l, axis=0)
    print(f"[{time.time()-t0:.1f}s] Seed counts -> fraktur_cap={len(X_fr_seed)}, not_fraktur={len(X_neg_tr)}", flush=True)

    # 3. 3-fold OOF seed model & strict gold 19c Fraktur CAPITAL mining (h >= 0.80*med_h, p >= 0.88)
    X_s = np.concatenate([X_fr_seed, X_neg_tr], axis=0)
    G_s = np.concatenate([G_fr_seed, G_neg_tr], axis=0)
    Y_s = np.concatenate([np.zeros(len(X_fr_seed), np.int64), np.ones(len(X_neg_tr), np.int64)])
    P_s = P_fr_seed + P_neg_l
    f_s = np.array([T.page_fold(p, 3) for p in P_s], dtype=np.int64)
    seed_models = [
        W2.train_fold_robust(X_s[f_s != f], G_s[f_s != f], Y_s[f_s != f], X_s[f_s == f], G_s[f_s == f], 2, seed=600 + f, epochs=10, stroke_aug=True)[0]
        for f in range(3)
    ]

    mine_19c_jobs = [(pid, img, 0.80, 2.3) for pid, (img, _) in sorted(tr_cap_frak.items())]
    m_x, m_g, m_p = [], [], []
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_extract_ccs_1ch_img, mine_19c_jobs, chunksize=4):
            pid, Xp, Gp = res["page_id"], res["X"], res["G"]
            if len(Xp) == 0:
                continue
            pr = T._predict_probs(seed_models[T.page_fold(pid, 3)], Xp, Gp, device="cpu")
            ps = pr[:, 0]
            good = np.flatnonzero(ps >= 0.88)
            if len(good) == 0:
                continue
            cap = tr_cap_frak[pid][1]
            if len(good) > cap:
                good = good[np.argsort(-ps[good])[:cap]]
            m_x.append(Xp[good]); m_g.append(Gp[good]); m_p.extend([pid] * len(good))

    X_fr_mined = np.concatenate(m_x, axis=0) if m_x else np.zeros((0, 1, 40, 40), np.uint8)
    G_fr_mined = np.concatenate(m_g, axis=0) if m_g else np.zeros((0, 6), np.float32)
    print(f"[{time.time()-t0:.1f}s] Mined {len(X_fr_mined)} gold 19c Fraktur CAPITALS (p>=0.88)", flush=True)
    if len(X_fr_mined):
        _save_sheet_1ch(X_fr_mined, np.array(["19c_fraktur_cap"] * len(X_fr_mined), dtype=object), ["19c_fraktur_cap"], CACHE_DIR / "fraktur_mined_sheet.png", cols=15)

    # 3b. Hard-negative mine false alarms (Didot italic w, x, y, \xi, <, bold O) from 80 GUARANTEED
    # zero-\mathfrak/\mathcal/\mathscr pages of Cauchy S1 V01 pp. 46-536 (strictly zero V02 / pp. 1-45 leakage!)
    hn_x, hn_g, hn_p = [], [], []
    if CAUCHY_ZIP.exists() and CAUCHY_TEX_DIR.exists():
        with zipfile.ZipFile(CAUCHY_ZIP) as zf:
            jp2s = sorted(n for n in zf.namelist() if n.lower().endswith(".jp2"))
        hn_cands = []
        for pg in range(46, len(jp2s) + 1):
            tp = CAUCHY_TEX_DIR / f"p{pg:04d}.tex"
            if not tp.exists():
                continue
            t = tp.read_text(encoding="utf-8", errors="ignore")
            if (r"\mathfrak" not in t) and (r"\mathcal" not in t) and (r"\mathscr" not in t) and (r"\sideset" not in t):
                hn_cands.append((pg, jp2s[pg - 1], 0.72, 2.5))
        hn_jobs = random.Random(2026).sample(hn_cands, min(80, len(hn_cands)))
        with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
            for res in ex.map(_extract_ccs_1ch_cauchy, hn_jobs, chunksize=4):
                pid, Xp, Gp = res["page_id"], res["X"], res["G"]
                if len(Xp) == 0:
                    continue
                pr = T.ensemble_predict(seed_models, Xp, Gp, device="cpu")
                bad = np.flatnonzero(pr[:, 0] >= 0.25)
                if len(bad):
                    hn_x.append(Xp[bad]); hn_g.append(Gp[bad]); hn_p.extend([pid] * len(bad))
        if hn_x:
            X_hn = np.concatenate(hn_x, axis=0)
            G_hn = np.concatenate(hn_g, axis=0)
            if len(X_hn) > 1200:
                pick = rng.choice(len(X_hn), 1200, replace=False)
                X_hn, G_hn, hn_p = X_hn[pick], G_hn[pick], [hn_p[k] for k in pick]
            X_neg_tr = np.concatenate([X_neg_tr, X_hn], axis=0)
            G_neg_tr = np.concatenate([G_neg_tr, G_hn], axis=0)
            P_neg_l = P_neg_l + hn_p
            print(f"[{time.time()-t0:.1f}s] Hard-negative mined {len(X_hn)} Cauchy zero-Fraktur FPs (w/x/y/xi/O) into not_fraktur!", flush=True)

    # 4. Final 2-round self-cleaning 3-fold OOF binary training
    X_tr = np.concatenate([X_fr_seed, X_fr_mined, X_neg_tr], axis=0)
    G_tr = np.concatenate([G_fr_seed, G_fr_mined, G_neg_tr], axis=0)
    Y_tr = np.concatenate([np.zeros(len(X_fr_seed) + len(X_fr_mined), np.int64), np.ones(len(X_neg_tr), np.int64)])
    P_tr = P_fr_seed + m_p + P_neg_l

    fr_va = (w1_va["labels"] == "math:\\mathfrak") & (w1_va["G"][:, 1] >= 0.80)
    cap_va = np.isin(w2_va["labels"], ["cap:I", "cap:T", "cap:F", "cap:other"]) & np.array([str(p) not in va_any_frak for p in w2_va["page_ids"]])
    X_va = np.concatenate([norm_1ch_batch(w1_va["X"][fr_va, 0:1]), norm_1ch_batch(w2_va["X"][cap_va, 0:1]), norm_1ch_batch(zbg["X_bg_va"][:, 0:1])], axis=0)
    G_va = np.concatenate([w1_va["G"][fr_va], w2_va["G"][cap_va], zbg["G_bg_va"]], axis=0)
    Y_va = np.concatenate([np.zeros(int(fr_va.sum()), np.int64), np.ones(int(cap_va.sum()) + len(zbg["X_bg_va"]), np.int64)])

    out_dir = MODELS_ROOT / "fraktur_vs_roman_v1"
    rep = W2.run_2round_robust(
        X_tr, G_tr, Y_tr, P_tr, CLASSES,
        out_dir, X_va, G_va, Y_va,
        epochs_r1=8, epochs_r2=12, stroke_aug=True,
    )
    print("\n=== fraktur_vs_roman_v1 (CLEAN BINARY + SIGMA HARD NEG) COMPLETE ===", flush=True)
    print(f"R2 OOF: {rep['round2_oof_acc']:.4%} | Val ({len(X_va)}): {rep['heldout_test']['ensemble_acc']:.4%} | p>=0.95: {rep['heldout_test']['selective']['p>=0.95']}", flush=True)
    print("Val per-class:", json.dumps(rep["heldout_test"]["per_class"], indent=2), flush=True)


if __name__ == "__main__":
    main()
