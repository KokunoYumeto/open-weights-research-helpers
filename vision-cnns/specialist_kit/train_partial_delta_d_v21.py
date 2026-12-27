r"""Wave 2.1 Upgrade: `partial_delta_d_v21` (CC0-1.0, CPU-only, 0 MiB VRAM).

Targeted fix for the one honest false-positive mode found when auditing 948 live Cauchy S1 V01-V02
pages (`1,434` fraction bars) with Wave 2 `partial_delta_d_v2`:
  - `partial` had 0 FPs across all 1,434 bars and caught a silent `dots.mocr` `\ldots` truncation
    on `Cauchy S1 V01 p0320`.
  - However, `math_d` fired 14 FPs on ordinary non-derivative fractions (`h/h^2`, `u/u^2`, `1/(1-x)`)
    because `other_glyph` training crops came from random body lines without horizontal fraction
    bars in Channel 1 (`ctx`), whereas 100% of `math_d` crops sat directly above/below a bar.

Fix:
  Harvest ordinary NON-DERIVATIVE fraction-bar numerator & denominator crops (strictly from
  `train.json` pages + `Cauchy S1 V01 pp. 46-536` whose `.tex` contains `\frac` and ZERO
  `\partial`, `\delta`, or `d` inside any `\frac`) directly into `other_glyph`, PLUS a held-out
  `other_frac_val` set from `val.json` to directly measure ordinary-fraction-bar rejection.
  Zero overlap with `Cauchy pp. 1-45`, `Cauchy S1 V02`, `val.json`, or `benchmark_18p`.

License: CC0 1.0 Universal (Public Domain Dedication).
"""
from __future__ import annotations

import collections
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
import harvest_wave2_math as H2
import oof_trainer as T
import train_wave2_clean as W2

DATA_ROOT = Path(os.environ.get("MATH_OCR_4LANG_DIR", "./data/multiauthor_19c_v2_4lang"))
CACHE_DIR = Path(os.environ.get("SPECIALIST_CNN_CACHE_DIR", "./data/specialist_cnns_v1_cache"))
CAUCHY_ZIP = Path(os.environ.get("CAUCHY_S1V01_JP2_ZIP", "./scans/Cauchy_S1_V01_jp2.zip"))
CAUCHY_TEX_DIR = Path(os.environ.get("CAUCHY_S1V01_TEX_DIR", "./ocr/Cauchy_S1_V01/pages"))
MODELS_ROOT = KIT_DIR.parent / "models"


def _has_no_deriv_in_fracs(tex: str) -> bool:
    """True iff page has at least one \\frac AND zero \\partial, \\delta, or d anywhere inside \\frac."""
    if not re.search(r"\\(?:t|d)?frac\s*\{", tex):
        return False
    if r"\partial" in tex or r"\delta" in tex:
        return False
    # Reject any page with `d` inside or near a fraction (conservative — zero `math_d` leakage into other_glyph!)
    if re.search(r"\\(?:t|d)?frac\s*\{[^}]*\bd", tex) or re.search(r"\\(?:t|d)?frac\s*\{[^}]*\}\s*\{[^}]*\bd", tex):
        return False
    # Also reject any `dx`, `dt`, `du`, `dv`, `ds`, `dy`, `dz` inside `\frac`
    if re.search(r"\\(?:t|d)?frac\s*\{[^{}]*d[a-zA-Z0-9_^\\]", tex):
        return False
    if re.search(r"\\(?:t|d)?frac\s*\{[^{}]*\}\s*\{[^{}]*d[a-zA-Z0-9_^\\]", tex):
        return False
    return True


def _extract_nonderiv_frac_crops(gray: np.ndarray, pid: str, max_per_page: int = 14) -> list[dict[str, Any]]:
    """Harvest leftmost numerator & denominator glyphs above/below horizontal fraction bars."""
    H, W = gray.shape
    bw = E.binarize_page(gray)
    tsv_lines = E.run_tesseract_tsv(gray, lang="eng")
    med_h = E.estimate_med_h(bw, tsv_lines)
    bars = H2.detect_fraction_bars(bw, med_h)
    if not bars:
        return []
    out = []
    seen = set()
    for bx, by, bw1, bh1 in bars:
        ry0_n, ry1_n = max(0, by - int(2.0 * med_h)), max(0, by - 2)
        ry0_d, ry1_d = min(H, by + bh1 + 2), min(H, by + bh1 + int(2.0 * med_h))
        if (ry1_n - ry0_n) < int(0.60 * med_h) or (ry1_d - ry0_d) < int(0.60 * med_h):
            continue
        rx0, rx1 = max(0, bx - 4), min(W, bx + bw1 + 4)
        ccs_n = [
            c
            for c in E.merge_vertical_components(bw[ry0_n:ry1_n, rx0:rx1], rx0, ry0_n, med_h)
            if 0.55 * med_h <= c["h"] <= 1.85 * med_h and 0.18 * med_h <= c["w"] <= 1.35 * med_h
        ]
        ccs_d = [
            c
            for c in E.merge_vertical_components(bw[ry0_d:ry1_d, rx0:rx1], rx0, ry0_d, med_h)
            if 0.55 * med_h <= c["h"] <= 1.85 * med_h and 0.18 * med_h <= c["w"] <= 1.35 * med_h
        ]
        if not ccs_n or not ccs_d:
            continue
        # Harvest leftmost numerator & denominator glyphs (exact geometry seen by `--math-deriv`!)
        for c0, r0, r1 in [(ccs_n[0], ry0_n, ry1_n), (ccs_d[0], ry0_d, ry1_d)]:
            bk = (c0["x"], c0["y"], c0["w"], c0["h"])
            if bk in seen:
                continue
            seen.add(bk)
            p2, g6 = E.make_2ch_patch(gray, c0, med_h, r0, r1)
            out.append({"page_id": pid, "patch": p2, "geo": g6})
    if len(out) > max_per_page:
        rng = random.Random(hash(pid) & 0xFFFFFFFF)
        out = rng.sample(out, max_per_page)
    return out


def _harvest_img_nonderiv_worker(args: tuple[str, str, int]) -> list[dict[str, Any]]:
    T.set_below_normal_priority()
    pid, img_path, cap = args
    gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return []
    return _extract_nonderiv_frac_crops(gray, pid, max_per_page=cap)


def _harvest_cauchy_nonderiv_worker(args: tuple[int, str, int]) -> list[dict[str, Any]]:
    T.set_below_normal_priority()
    pg, jp2_name, cap = args
    try:
        with zipfile.ZipFile(CAUCHY_ZIP) as zf:
            gray = np.asarray(Image.open(io.BytesIO(zf.read(jp2_name))).convert("L"))
    except Exception:
        return []
    return _extract_nonderiv_frac_crops(gray, f"cauchy_s1v01_p{pg:04d}", max_per_page=cap)


def main() -> None:
    T.set_below_normal_priority()
    torch.set_num_threads(8)
    t0 = time.time()

    train_rows = json.loads((DATA_ROOT / "train.json").read_text(encoding="utf-8"))
    val_rows = json.loads((DATA_ROOT / "val.json").read_text(encoding="utf-8"))
    w1_tr = np.load(CACHE_DIR / "train_1696p.npz", allow_pickle=True)
    w2_tr = np.load(CACHE_DIR / "wave2_frac_caps_train.npz", allow_pickle=True)
    w2_va = np.load(CACHE_DIR / "wave2_frac_caps_val.npz", allow_pickle=True)
    zbg = np.load(CACHE_DIR / "wave2_bg_and_cauchy_fracs.npz", allow_pickle=True)
    X_bg, G_bg, P_bg = zbg["X_bg"], zbg["G_bg"], [str(p) for p in zbg["P_bg"]]
    X_bg_va, G_bg_va = zbg["X_bg_va"], zbg["G_bg_va"]
    X_cp, G_cp, L_cp, P_cp = zbg["X_cp"], zbg["G_cp"], zbg["L_cp"], [str(p) for p in zbg["P_cp"]]

    # 1. Harvest non-derivative fraction-bar hard negatives (cached cleanly)
    nd_cache = CACHE_DIR / "wave21_nonderiv_frac_bars.npz"
    if nd_cache.exists():
        znd = np.load(nd_cache, allow_pickle=True)
        X_nd_tr, G_nd_tr, P_nd_tr = znd["X_tr"], znd["G_tr"], [str(p) for p in znd["P_tr"]]
        X_nd_va, G_nd_va = znd["X_va"], znd["G_va"]
        print(f"Loaded non-deriv fraction-bar cache: tr={len(X_nd_tr)}, va={len(X_nd_va)}", flush=True)
    else:
        tr_img_jobs = []
        for r in train_rows:
            t = Path(r["tex"]).read_text(encoding="utf-8", errors="ignore")
            if _has_no_deriv_in_fracs(t):
                tr_img_jobs.append((r["id"], r["image"], 12))
        rng0 = random.Random(42)
        if len(tr_img_jobs) > 180:
            tr_img_jobs = rng0.sample(tr_img_jobs, 180)

        va_img_jobs = []
        for r in val_rows:
            t = Path(r["tex"]).read_text(encoding="utf-8", errors="ignore")
            if _has_no_deriv_in_fracs(t):
                va_img_jobs.append((r["id"], r["image"], 14))

        cauchy_nd_jobs = []
        if CAUCHY_ZIP.exists() and CAUCHY_TEX_DIR.exists():
            with zipfile.ZipFile(CAUCHY_ZIP) as zf:
                jp2s = sorted(n for n in zf.namelist() if n.lower().endswith(".jp2"))
            for pg in range(46, len(jp2s) + 1):
                tp = CAUCHY_TEX_DIR / f"p{pg:04d}.tex"
                if not tp.exists():
                    continue
                t = tp.read_text(encoding="utf-8", errors="ignore")
                if _has_no_deriv_in_fracs(t):
                    cauchy_nd_jobs.append((pg, jp2s[pg - 1], 14))

        print(f"Harvesting non-deriv fraction bars: 19c_tr={len(tr_img_jobs)} pp, cauchy_v01={len(cauchy_nd_jobs)} pp, val={len(va_img_jobs)} pp...", flush=True)
        nd_tr_s, nd_va_s = [], []
        with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
            for res in ex.map(_harvest_img_nonderiv_worker, tr_img_jobs, chunksize=4):
                nd_tr_s.extend(res)
            for res in ex.map(_harvest_cauchy_nonderiv_worker, cauchy_nd_jobs, chunksize=4):
                nd_tr_s.extend(res)
            for res in ex.map(_harvest_img_nonderiv_worker, va_img_jobs, chunksize=4):
                nd_va_s.extend(res)
        X_nd_tr = np.stack([s["patch"] for s in nd_tr_s], axis=0)
        G_nd_tr = np.stack([s["geo"] for s in nd_tr_s], axis=0)
        P_nd_tr = [s["page_id"] for s in nd_tr_s]
        X_nd_va = np.stack([s["patch"] for s in nd_va_s], axis=0) if nd_va_s else np.zeros((0, 2, 40, 40), np.uint8)
        G_nd_va = np.stack([s["geo"] for s in nd_va_s], axis=0) if nd_va_s else np.zeros((0, 6), np.float32)
        np.savez_compressed(nd_cache, X_tr=X_nd_tr, G_tr=G_nd_tr, P_tr=np.array(P_nd_tr, dtype=object), X_va=X_nd_va, G_va=G_nd_va)
        H2.save_sheet(X_nd_tr[:200], np.array(["other_frac_bar"] * min(200, len(X_nd_tr))), ["other_frac_bar"], CACHE_DIR / "wave21_nonderiv_frac_sheet.png", cols=15)
        print(f"[{time.time()-t0:.1f}s] Harvested non-deriv fraction bars: tr={len(X_nd_tr)}, va={len(X_nd_va)}", flush=True)

    # 2. Assemble partial_delta_d_v21 dataset (same positives + mined delta + body bg + non-deriv fraction-bar hard negatives!)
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

    # Cleanly remove any leaked Cauchy \partial / \delta crops (from raw dots_i1 draft OCR misreads)
    # using v2's zero-FP \partial/\delta guard while keeping all genuine non-derivative fraction bars (h, k, t, f, (, 2, H, E).
    v2_dir = MODELS_ROOT / "partial_delta_d_v2"
    if (v2_dir / "round2" / "net_2.pt").exists():
        m_v2_chk, _ = T.load_ensemble(v2_dir, device="cpu")
        pr_chk = T.ensemble_predict(m_v2_chk, X_nd_tr, G_nd_tr, device="cpu")
        is_ca_nd = np.array([p.startswith("cauchy_") for p in P_nd_tr])
        # Drop any crop where v2 predicts partial>=0.25 or delta>=0.25 on unverified Cauchy draft OCR,
        # and also drop any 19c crop with partial>=0.80 (gold edge cases).
        clean_nd = (~is_ca_nd & (pr_chk[:, 0] < 0.80) & (pr_chk[:, 1] < 0.80)) | (
            is_ca_nd & (pr_chk[:, 0] < 0.25) & (pr_chk[:, 1] < 0.25)
        )
        print(f"[{time.time()-t0:.1f}s] Cleaned non-deriv frac-bar negatives: kept {int(clean_nd.sum())}/{len(X_nd_tr)} (dropped {int((~clean_nd).sum())} leaked partial/delta)", flush=True)
        X_nd_tr = X_nd_tr[clean_nd]
        G_nd_tr = G_nd_tr[clean_nd]
        P_nd_tr = [P_nd_tr[i] for i in np.flatnonzero(clean_nd)]
        is_ca_clean = np.array([p.startswith("cauchy_") for p in P_nd_tr])
        idx_19c = np.flatnonzero(~is_ca_clean)
        idx_cau = np.flatnonzero(is_ca_clean)
        pick_19c = rng.choice(idx_19c, min(1100, len(idx_19c)), replace=False)
        pick_cau = rng.choice(idx_cau, min(450, len(idx_cau)), replace=False)
        sub_nd = np.concatenate([pick_19c, pick_cau])
        X_nd_use, G_nd_use, P_nd_use = X_nd_tr[sub_nd], G_nd_tr[sub_nd], [P_nd_tr[k] for k in sub_nd]
    else:
        sub_nd = rng.choice(len(X_nd_tr), min(1550, len(X_nd_tr)), replace=False)
        X_nd_use, G_nd_use, P_nd_use = X_nd_tr[sub_nd], G_nd_tr[sub_nd], [P_nd_tr[k] for k in sub_nd]
    bg2 = rng.choice(len(X_bg), min(2000, len(X_bg)), replace=False)
    X_oth = np.concatenate([X_bg[bg2], X_nd_use], axis=0)
    G_oth = np.concatenate([G_bg[bg2], G_nd_use], axis=0)
    P_oth = [P_bg[k] for k in bg2] + P_nd_use

    # Mine clean \delta using the already-trained Wave 2 partial_delta_d_v2 OOF models (or fast 3-fold seed)
    if (v2_dir / "round2" / "net_2.pt").exists():
        seed_del, _ = T.load_ensemble(v2_dir, device="cpu")
        Xdel_m, Gdel_m, Pdel_m = W2._mine_symbol_from_gold_pages(train_rows, r"\\delta\b", seed_del, 1, 0.65, 1.8, 0.88, True, 220, 6)
    else:
        X_ds = np.concatenate([Xp_all, w1_tr["X"][del_s], Xd_all, X_oth])
        G_ds = np.concatenate([Gp_all, w1_tr["G"][del_s], Gd_all, G_oth])
        Y_ds = np.concatenate([np.zeros(len(Xp_all), np.int64), np.ones(len(del_s), np.int64), np.full(len(Xd_all), 2, np.int64), np.full(len(X_oth), 3, np.int64)])
        P_ds = Pp_all + [str(p) for p in w1_tr["page_ids"][del_s]] + Pd_all + P_oth
        fds = np.array([T.page_fold(p, 3) for p in P_ds], dtype=np.int64)
        seed_del = [W2.train_fold_robust(X_ds[fds != f], G_ds[fds != f], Y_ds[fds != f], X_ds[fds == f], G_ds[fds == f], 4, seed=400 + f, epochs=8, stroke_aug=True)[0] for f in range(3)]
        Xdel_m, Gdel_m, Pdel_m = W2._mine_symbol_from_gold_pages(train_rows, r"\\delta\b", seed_del, 1, 0.65, 1.8, 0.85, True, 220, 6)
    print(f"[{time.time()-t0:.1f}s] Class counts -> partial={len(Xp_all)}, delta={len(del_s)+len(Xdel_m)}, math_d={len(Xd_all)}, other_glyph={len(X_oth)} (incl. {len(X_nd_use)} frac-bars)", flush=True)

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

    out_dir = MODELS_ROOT / "partial_delta_d_v21"
    rep = W2.run_2round_robust(
        X_tr, G_tr, Y_tr, P_tr, ["partial", "delta", "math_d", "other_glyph"],
        out_dir, X_va, G_va, Y_va,
        epochs_r1=8, epochs_r2=12, stroke_aug=True,
    )

    # Explicitly measure ordinary non-derivative fraction-bar FP rate on unseen val!
    if len(X_nd_va):
        m_v21, _ = T.load_ensemble(out_dir, device="cpu")
        pr_nd = T.ensemble_predict(m_v21, X_nd_va, G_nd_va, device="cpu")
        nd_pred = pr_nd.argmax(1)
        nd_p = pr_nd.max(1)
        fp_any = int((nd_pred != 3).sum())
        fp_d_92 = int(((nd_pred == 2) & (nd_p >= 0.92)).sum())
        fp_p_92 = int(((nd_pred == 0) & (nd_p >= 0.92)).sum())
        rep["unseen_nonderiv_frac_bar_audit"] = {
            "n_crops": int(len(X_nd_va)),
            "other_glyph_acc": round(float((nd_pred == 3).mean()), 5),
            "fp_any_raw": fp_any,
            "fp_math_d_p92": fp_d_92,
            "fp_partial_p92": fp_p_92,
        }
        (out_dir / "train_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"UNSEEN NON-DERIV FRAC BARS ({len(X_nd_va)}): other_acc={rep['unseen_nonderiv_frac_bar_audit']['other_glyph_acc']:.4%} | math_d FP@0.92={fp_d_92} | partial FP@0.92={fp_p_92}", flush=True)

    print("\n=== partial_delta_d_v21 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
