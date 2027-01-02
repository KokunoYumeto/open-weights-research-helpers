r"""Wave 2.2 Upgrade: `partial_delta_d_v22` (CC0-1.0, CPU-only, 0 MiB VRAM).

Targeted zero-leakage upgrade over `partial_delta_d_v21` (`v0.5.2`) fixing the ONLY false-positive
mode observed across 22 completed unseen volumes (`4,745` tri-lingual fraction bars across FR/EN/DE):
  - Across all 4,745 bars, all 12/12 CNN FPs (`0.25%`) were Didot italic `f` or `l` in functional/log
    ratios (`\frac{f(x)}{f'(x)}`, `\frac{f(a)}{f'(a)}`, `\frac{l(x)}{lA}`) misread as `math_d`.

Zero-leakage fix (strictly ZERO Cauchy S2, Cauchy S1 V02-V12, Sylvester, Mobius, Steiner, or val_77p pages!):
  1. Mines ALL zero-derivative-fraction pages containing `\frac{f...}` / `\frac{l...}` from `train.json`
     (`99` pages, incl. French Didot `fr:ABEL_I/II`) and `Cauchy S1 V01 pp. 46-536` (`14` pages), extracting
     leftmost numerator/denominator fraction-bar crops with the exact `--math-deriv` geometry.
  2. Combines those `f`/`l` fraction-bar crops with hard-negative mining (`p_v21(math_d) >= 0.20`, 2x
     focus on `>= 0.50`) over the existing `wave21_nonderiv_frac_bars.npz` cache (3,479 crops) and the
     newly harvested `f`/`l` bars — strictly excluding any crop where `v21` detects `\partial`/`\delta`
     leakage, and rendering a visual audit contact sheet (`wave22_fl_hn_top96.png`) before training.

License: CC0 1.0 Universal (Public Domain Dedication).
"""
from __future__ import annotations

import argparse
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
import audit_transcribed_volume as A
import extract as E
import harvest_wave2_math as H2
import oof_trainer as T
import train_partial_delta_d_v21 as V21
import train_wave2_clean as W2

DATA_ROOT = Path(os.environ.get("MATH_OCR_4LANG_DIR", "./data/multiauthor_19c_v2_4lang"))
CACHE_DIR = Path(os.environ.get("SPECIALIST_CNN_CACHE_DIR", "./data/specialist_cnns_v1_cache"))
CAUCHY_ZIP = Path(os.environ.get("CAUCHY_S1V01_JP2_ZIP", "./scans/Cauchy_S1_V01_jp2.zip"))
CAUCHY_TEX_DIR = Path(os.environ.get("CAUCHY_S1V01_TEX_DIR", "./ocr/Cauchy_S1_V01/pages"))
MODELS_ROOT = KIT_DIR.parent / "models"

PAT_FL_FRAC = re.compile(
    r"\\(?:t|d)?frac\s*\{\s*[fl](?![a-zA-Z])|\\(?:t|d)?frac\s*\{[^{}]*\}\s*\{\s*[fl](?![a-zA-Z])"
)

# Page IDs excluded after 1:1 visual audit of `wave22_fl_hn_top100.png` (unpaired differential numerators
# `\frac{dx}{f(x)}`, `\frac{dy}{\sqrt{...}}`, `\frac{d\mu}{...}`, `\frac{da}{...}` leaked into non-deriv bars):
EXCLUDE_HN_PIDS: set[str] = {
    "fr_ABEL_I_418", "fr_ABEL_I_458", "fr_ABEL_I_524",
    "cauchy_s1v01_p0308", "cauchy_s1v01_p0314",
    "de_F75_p378",
}


def _is_zero_deriv_fl_page(tex: str) -> bool:
    """True iff page has an f/l fraction AND zero derivative/differential fractions in `.tex`."""
    if not PAT_FL_FRAC.search(tex):
        return False
    if r"\partial" in tex or r"\delta" in tex:
        return False
    cnt, _ = A._count_tex_deriv_fracs(tex)
    if cnt["math_d"] > 0 or cnt["partial"] > 0 or cnt["delta"] > 0:
        return False
    # Reject ANY differential `d<letter>` or `d\<greek>` inside numerator OR denominator of any `\frac`
    if re.search(r"\\(?:t|d)?frac\s*\{[^{}]*(?:^|[^a-zA-Z])d(?:[a-zA-Z](?![a-zA-Z])|\\)", tex):
        return False
    if re.search(r"\\(?:t|d)?frac\s*\{[^{}]*\}\s*\{[^{}]*(?:^|[^a-zA-Z])d(?:[a-zA-Z](?![a-zA-Z])|\\)", tex):
        return False
    return True


def _extract_fl_frac_crops(gray: np.ndarray, pid: str) -> list[dict[str, Any]]:
    """Extract ALL leftmost num/den glyphs from fraction bars (matching audit_transcribed_volume.py geometry)."""
    return V21._extract_nonderiv_frac_crops(gray, pid, max_per_page=40)


def _worker_img(args: tuple[str, str]) -> list[dict[str, Any]]:
    T.set_below_normal_priority()
    pid, img_path = args
    gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return []
    return _extract_fl_frac_crops(gray, pid)


def _worker_cauchy(args: tuple[int, str]) -> list[dict[str, Any]]:
    T.set_below_normal_priority()
    pg, jp2_name = args
    try:
        with zipfile.ZipFile(CAUCHY_ZIP) as zf:
            gray = np.asarray(Image.open(io.BytesIO(zf.read(jp2_name))).convert("L"))
    except Exception:
        return []
    return _extract_fl_frac_crops(gray, f"cauchy_s1v01_p{pg:04d}")


def _render_2ch_grid(items: list[tuple[np.ndarray, str]], out_path: Path, cols: int = 10) -> None:
    if not items:
        return
    cw, ch = 104, 64
    rows = (len(items) + cols - 1) // cols
    canvas = np.full((rows * ch, cols * cw), 245, dtype=np.uint8)
    for idx, (p2, lbl) in enumerate(items):
        r, c = divmod(idx, cols)
        y0, x0 = r * ch, c * cw
        canvas[y0 + 4 : y0 + 44, x0 + 8 : x0 + 48] = 255 - p2[0]
        canvas[y0 + 4 : y0 + 44, x0 + 52 : x0 + 92] = 255 - p2[1]
        cv2.rectangle(canvas, (x0 + 7, y0 + 3), (x0 + 48, y0 + 44), 160, 1)
        cv2.rectangle(canvas, (x0 + 51, y0 + 3), (x0 + 92, y0 + 44), 100, 1)
        cv2.putText(canvas, lbl[:16], (x0 + 4, y0 + 58), cv2.FONT_HERSHEY_SIMPLEX, 0.30, 0, 1, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def _mine_fl_bars(fl_cache: Path, sheet_dir: Path, workers: int) -> None:
    t0 = time.time()
    train_rows = json.loads((DATA_ROOT / "train.json").read_text(encoding="utf-8"))
    img_jobs = []
    for r in train_rows:
        t = Path(r["tex"]).read_text(encoding="utf-8", errors="ignore")
        if _is_zero_deriv_fl_page(t):
            img_jobs.append((r["id"], r["image"]))

    cauchy_jobs = []
    if CAUCHY_ZIP.exists() and CAUCHY_TEX_DIR.exists():
        with zipfile.ZipFile(CAUCHY_ZIP) as zf:
            jp2s = sorted(n for n in zf.namelist() if n.lower().endswith(".jp2"))
        for pg in range(46, len(jp2s) + 1):
            tp = CAUCHY_TEX_DIR / f"p{pg:04d}.tex"
            if not tp.exists():
                continue
            t = tp.read_text(encoding="utf-8", errors="ignore")
            if _is_zero_deriv_fl_page(t):
                cauchy_jobs.append((pg, jp2s[pg - 1]))

    print(f"[{time.time()-t0:.1f}s] Harvesting zero-deriv f/l frac-bar crops: train.json={len(img_jobs)} pp, cauchy_s1v01={len(cauchy_jobs)} pp", flush=True)
    all_s: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_worker_img, img_jobs, chunksize=4):
            all_s.extend(res)
        for res in ex.map(_worker_cauchy, cauchy_jobs, chunksize=4):
            all_s.extend(res)

    X_fl = np.stack([s["patch"] for s in all_s], axis=0) if all_s else np.zeros((0, 2, 40, 40), np.uint8)
    G_fl = np.stack([s["geo"] for s in all_s], axis=0) if all_s else np.zeros((0, 6), np.float32)
    P_fl = np.array([s["page_id"] for s in all_s], dtype=object)

    # Score with partial_delta_d_v21 to find every italic f/l/non-deriv hard negative where v21 scores math_d >= 0.20
    m21, _ = T.load_ensemble(MODELS_ROOT / "partial_delta_d_v21", device="cpu")
    pr_fl = T.ensemble_predict(m21, X_fl, G_fl, device="cpu") if len(X_fl) else np.zeros((0, 4), np.float32)
    np.savez_compressed(fl_cache, X_fl=X_fl, G_fl=G_fl, P_fl=P_fl, PR_fl=pr_fl)
    print(f"[{time.time()-t0:.1f}s] Saved {len(X_fl)} f/l-page frac-bar crops -> {fl_cache}", flush=True)

    # Combine with existing wave21_nonderiv_frac_bars.npz to render visual audit sheet of ALL math_d >= 0.25 HNs!
    znd = np.load(CACHE_DIR / "wave21_nonderiv_frac_bars.npz", allow_pickle=True)
    pr_nd = T.ensemble_predict(m21, znd["X_tr"], znd["G_tr"], device="cpu")
    X_comb = np.concatenate([X_fl, znd["X_tr"]], axis=0)
    P_comb = [str(p) for p in P_fl] + [str(p) for p in znd["P_tr"]]
    PR_comb = np.concatenate([pr_fl, pr_nd], axis=0)

    # Filter out any leaked partial/delta (pr[:,0]>=0.25 or pr[:,1]>=0.25) and rank by math_d prob (col 2)
    hn_idx = np.flatnonzero((PR_comb[:, 0] < 0.25) & (PR_comb[:, 1] < 0.25) & (PR_comb[:, 2] >= 0.25))
    hn_idx = hn_idx[np.argsort(-PR_comb[hn_idx, 2])]
    print(f"Combined math_d HNs: >=0.25={len(hn_idx)}, >=0.50={int((PR_comb[hn_idx,2]>=0.50).sum())}, >=0.80={int((PR_comb[hn_idx,2]>=0.80).sum())}", flush=True)
    vis = [(X_comb[i], f"{P_comb[i][-10:]} {PR_comb[i,2]:.2f}") for i in hn_idx[:100]]
    _render_2ch_grid(vis, sheet_dir / "wave22_fl_hn_top100.png", cols=10)
    print(f"Rendered visual audit sheet ({len(vis)} tiles) -> {sheet_dir / 'wave22_fl_hn_top100.png'}", flush=True)


def _train_v22(fl_cache: Path, exclude_pids: set[str]) -> None:
    t0 = time.time()
    train_rows = json.loads((DATA_ROOT / "train.json").read_text(encoding="utf-8"))
    w1_tr = np.load(CACHE_DIR / "train_1696p.npz", allow_pickle=True)
    w2_tr = np.load(CACHE_DIR / "wave2_frac_caps_train.npz", allow_pickle=True)
    w2_va = np.load(CACHE_DIR / "wave2_frac_caps_val.npz", allow_pickle=True)
    zbg = np.load(CACHE_DIR / "wave2_bg_and_cauchy_fracs.npz", allow_pickle=True)
    znd = np.load(CACHE_DIR / "wave21_nonderiv_frac_bars.npz", allow_pickle=True)
    zfl = np.load(fl_cache, allow_pickle=True)

    X_bg, G_bg, P_bg = zbg["X_bg"], zbg["G_bg"], [str(p) for p in zbg["P_bg"]]
    X_bg_va, G_bg_va = zbg["X_bg_va"], zbg["G_bg_va"]
    X_cp, G_cp, L_cp, P_cp = zbg["X_cp"], zbg["G_cp"], zbg["L_cp"], [str(p) for p in zbg["P_cp"]]
    X_nd_va, G_nd_va = znd["X_va"], znd["G_va"]

    rng = np.random.default_rng(777)
    p_w2 = np.flatnonzero(w2_tr["labels"] == "math:\\partial")
    d_w2 = np.flatnonzero(w2_tr["labels"] == "math:d")
    p_ca = np.flatnonzero(L_cp == "math:\\partial")
    d_ca = np.flatnonzero(L_cp == "math:d")
    del_s = np.flatnonzero(w1_tr["labels"] == "math:\\delta")

    Xp_all = np.concatenate([w2_tr["X"][p_w2]] + ([X_cp[p_ca]] if len(p_ca) else []))
    Gp_all = np.concatenate([w2_tr["G"][p_w2]] + ([G_cp[p_ca]] if len(p_ca) else []))
    Pp_all = [str(p) for p in w2_tr["page_ids"][p_w2]] + [P_cp[i] for i in p_ca]

    Xd_all = np.concatenate([w2_tr["X"][d_w2]] + ([X_cp[d_ca]] if len(d_ca) else []))
    Gd_all = np.concatenate([w2_tr["G"][d_w2]] + ([G_cp[d_ca]] if len(d_ca) else []))
    Pd_all = [str(p) for p in w2_tr["page_ids"][d_w2]] + [P_cp[i] for i in d_ca]

    # Mine clean \delta using partial_delta_d_v21 (or v2)
    m21, _ = T.load_ensemble(MODELS_ROOT / "partial_delta_d_v21", device="cpu")
    Xdel_m, Gdel_m, Pdel_m = W2._mine_symbol_from_gold_pages(train_rows, r"\\delta\b", m21, 1, 0.65, 1.8, 0.88, True, 220, 6)

    # Assemble clean other_glyph: base body (2000) + base nd frac bars (1550) + ALL audited f/l & math_d hard negatives!
    all_excl = EXCLUDE_HN_PIDS | exclude_pids
    X_nd_tr, G_nd_tr, P_nd_tr = znd["X_tr"], znd["G_tr"], [str(p) for p in znd["P_tr"]]
    pr_nd = T.ensemble_predict(m21, X_nd_tr, G_nd_tr, device="cpu")
    is_ca_nd = np.array([p.startswith("cauchy_") for p in P_nd_tr])
    clean_nd = ((~is_ca_nd & (pr_nd[:, 0] < 0.80) & (pr_nd[:, 1] < 0.80)) | (is_ca_nd & (pr_nd[:, 0] < 0.25) & (pr_nd[:, 1] < 0.25))) & np.array([p not in all_excl for p in P_nd_tr])

    # General sample of clean non-deriv frac bars (1100 19c + 450 cauchy)
    idx_19c = np.flatnonzero(clean_nd & ~is_ca_nd)
    idx_cau = np.flatnonzero(clean_nd & is_ca_nd)
    base_nd = np.concatenate([
        rng.choice(idx_19c, min(1100, len(idx_19c)), replace=False),
        rng.choice(idx_cau, min(450, len(idx_cau)), replace=False),
    ])

    # Targeted hard negatives (math_d >= 0.20, 2x focus on >= 0.50) from BOTH nd cache AND newly harvested f/l frac pages
    X_fl, G_fl, P_fl, PR_fl = zfl["X_fl"], zfl["G_fl"], [str(p) for p in zfl["P_fl"]], zfl["PR_fl"]
    fl_clean = (PR_fl[:, 0] < 0.25) & (PR_fl[:, 1] < 0.25) & np.array([p not in all_excl for p in P_fl])
    # Include up to 500 general f/l-page fraction crops + ALL math_d >= 0.20 HNs (2x on >= 0.50)
    fl_idx = np.flatnonzero(fl_clean)
    fl_base = rng.choice(fl_idx, min(500, len(fl_idx)), replace=False) if len(fl_idx) else np.zeros(0, np.int64)

    X_pool = np.concatenate([X_fl[fl_clean], X_nd_tr[clean_nd]], axis=0)
    G_pool = np.concatenate([G_fl[fl_clean], G_nd_tr[clean_nd]], axis=0)
    P_pool = [P_fl[i] for i in np.flatnonzero(fl_clean)] + [P_nd_tr[i] for i in np.flatnonzero(clean_nd)]
    PR_pool = np.concatenate([PR_fl[fl_clean], pr_nd[clean_nd]], axis=0)

    hn20 = np.flatnonzero(PR_pool[:, 2] >= 0.20)
    hn50 = np.flatnonzero(PR_pool[:, 2] >= 0.50)
    hn_sel = np.concatenate([hn20, hn50]) if len(hn50) else hn20
    print(f"[{time.time()-t0:.1f}s] Audited exclusions={len(all_excl)} | f/l_base={len(fl_base)} | math_d HNs: >=0.20={len(hn20)}, >=0.50={len(hn50)} (total HN adds={len(hn_sel)})", flush=True)

    bg2 = rng.choice(len(X_bg), min(2000, len(X_bg)), replace=False)
    X_oth = np.concatenate([X_bg[bg2], X_nd_tr[base_nd], X_fl[fl_base], X_pool[hn_sel]], axis=0)
    G_oth = np.concatenate([G_bg[bg2], G_nd_tr[base_nd], G_fl[fl_base], G_pool[hn_sel]], axis=0)
    P_oth = [P_bg[k] for k in bg2] + [P_nd_tr[k] for k in base_nd] + [P_fl[k] for k in fl_base] + [P_pool[k] for k in hn_sel]

    print(f"[{time.time()-t0:.1f}s] Final counts -> partial={len(Xp_all)}, delta={len(del_s)+len(Xdel_m)}, math_d={len(Xd_all)}, other_glyph={len(X_oth)}", flush=True)

    X_tr = np.concatenate([Xp_all, w1_tr["X"][del_s], Xdel_m, Xd_all, X_oth])
    G_tr = np.concatenate([Gp_all, w1_tr["G"][del_s], Gdel_m, Gd_all, G_oth])
    Y_tr = np.concatenate([
        np.zeros(len(Xp_all), np.int64),
        np.ones(len(del_s) + len(Xdel_m), np.int64),
        np.full(len(Xd_all), 2, np.int64),
        np.full(len(X_oth), 3, np.int64),
    ])
    P_tr = Pp_all + [str(p) for p in w1_tr["page_ids"][del_s]] + Pdel_m + Pd_all + P_oth

    pv, dv = np.flatnonzero(w2_va["labels"] == "math:\\partial"), np.flatnonzero(w2_va["labels"] == "math:d")
    X_va = np.concatenate([w2_va["X"][pv], w2_va["X"][dv], X_bg_va] + ([X_nd_va] if len(X_nd_va) else []))
    G_va = np.concatenate([w2_va["G"][pv], w2_va["G"][dv], G_bg_va] + ([G_nd_va] if len(G_nd_va) else []))
    Y_va = np.concatenate([
        np.zeros(len(pv), np.int64),
        np.full(len(dv), 2, np.int64),
        np.full(len(X_bg_va) + len(X_nd_va), 3, np.int64),
    ])

    out_dir = MODELS_ROOT / "partial_delta_d_v22"
    rep = W2.run_2round_robust(
        X_tr, G_tr, Y_tr, P_tr, ["partial", "delta", "math_d", "other_glyph"],
        out_dir, X_va, G_va, Y_va,
        epochs_r1=8, epochs_r2=12, stroke_aug=True,
    )

    if len(X_nd_va):
        m_v22, _ = T.load_ensemble(out_dir, device="cpu")
        pr_v = T.ensemble_predict(m_v22, X_nd_va, G_nd_va, device="cpu")
        nd_pred, nd_p = pr_v.argmax(1), pr_v.max(1)
        rep["unseen_nonderiv_frac_bar_audit"] = {
            "n_crops": int(len(X_nd_va)),
            "other_glyph_acc": round(float((nd_pred == 3).mean()), 5),
            "fp_any_raw": int((nd_pred != 3).sum()),
            "fp_math_d_p94": int(((nd_pred == 2) & (nd_p >= 0.94)).sum()),
            "fp_partial_p94": int(((nd_pred == 0) & (nd_p >= 0.94)).sum()),
        }
        (out_dir / "train_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        print("UNSEEN NON-DERIV FRAC BARS:", rep["unseen_nonderiv_frac_bar_audit"], flush=True)
    print("\n=== partial_delta_d_v22 COMPLETE ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mine-only", action="store_true")
    ap.add_argument("--train-only", action="store_true")
    ap.add_argument("--exclude-pids", type=str, default="")
    ap.add_argument("--sheet-dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    T.set_below_normal_priority()
    torch.set_num_threads(args.threads)
    fl_cache = CACHE_DIR / "wave22_fl_frac_bars.npz"
    sheet_dir = args.sheet_dir or CACHE_DIR
    excl = {s.strip() for s in args.exclude_pids.split(",") if s.strip()}

    if args.mine_only:
        _mine_fl_bars(fl_cache, sheet_dir, args.workers)
    elif args.train_only:
        _train_v22(fl_cache, excl)
    else:
        _mine_fl_bars(fl_cache, sheet_dir, args.workers)
        _train_v22(fl_cache, excl)


if __name__ == "__main__":
    main()
