r"""Cleaned Wave 2 Math-Symbol Specialist CNNs (CC0-1.0, CPU-only, 0 MiB VRAM).

Incorporates two empirical fixes discovered by live 1:1 visual audit of initial Wave 2 drafts:
  1. Explicit `other_glyph` background class (~4,000 diverse non-target glyphs: parentheses,
     punctuation, digits, lowercase letters, stems) during BOTH seed mining AND Round 1/2
     training — eliminates out-of-set leakage (`)`, `s`, `,`, `t^2`, `y`) during mining and
     full-page scanning (matching Claude's class-10 `other` trick in Gauss `digits_net.py`).
  2. Stroke-weight & contrast invariance augmentation (random mild morphological thin/bold +
     intensity jitter) PLUS thin French Gauthier-Villars `\partial`/`d` fraction crops harvested
     self-supervised from Cauchy S1 V01 `pp. 46-536` (strictly excluding `pp. 1-45` including `p0026`!)
     — breaks the Bianchi-boldness shortcut so `partial_delta_d_v2` generalizes across both
     thick bold Italian print AND thin light French Didot print!

Specialists trained & strictly audited on unseen pages:
  - `gamma_vs_lookalikes_v2` : 6-class `\Gamma` vs `I`, `T`, `F`, `cap_other`, `other_glyph`
  - `partial_delta_d_v2`     : 4-class `\partial` vs `\delta` vs `math_d` vs `other_glyph`
  - `greek_omega_nu_v2`      : 5-class `latin_v`, `greek_nu`, `latin_w`, `greek_omega`, `other_glyph`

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
import torch.nn.functional as F
from PIL import Image

KIT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(KIT_DIR))
import extract as E
import harvest_wave2_math as H2
import oof_trainer as T
from model import ContextGlyphNet, count_params

DATA_ROOT = Path(os.environ.get("MATH_OCR_4LANG_DIR", "./data/multiauthor_19c_v2_4lang"))
CACHE_DIR = Path(os.environ.get("SPECIALIST_CNN_CACHE_DIR", "./data/specialist_cnns_v1_cache"))
CAUCHY_ZIP = Path(os.environ.get("CAUCHY_S1V01_JP2_ZIP", "./scans/Cauchy_S1_V01_jp2.zip"))
CAUCHY_TEX_DIR = Path(os.environ.get("CAUCHY_S1V01_TEX_DIR", "./ocr/Cauchy_S1_V01/pages"))
MODELS_ROOT = KIT_DIR.parent / "models"


def _mine_page_worker(args: tuple[str, str, float, float]) -> dict[str, Any]:
    """Extract plausible symbol CCs (height in [h_min*med_h, h_max*med_h]) on one page."""
    T.set_below_normal_priority()
    pid, img_path, h_min_mul, h_max_mul = args
    gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return {"page_id": pid, "X": np.zeros((0, 2, 40, 40), np.uint8), "G": np.zeros((0, 6), np.float32)}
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
        if y < int(0.07 * H) or y > int(0.93 * H):
            continue
        if ar < 30 or h1 < int(h_min_mul * med_h) or h1 > int(h_max_mul * med_h):
            continue
        if w1 < int(0.22 * med_h) or w1 > int(1.95 * med_h):
            continue
        yc = y + 0.5 * h1
        ly0, ly1 = y, y + h1
        for a, b in line_ys:
            if a - med_h <= yc <= b + med_h:
                ly0, ly1 = a, b
                break
        mask = (lab[y : y + h1, x : x + w1] == i).astype(np.uint8) * 255
        p2, g6 = E.make_2ch_patch(gray, {"x": x, "y": y, "w": w1, "h": h1, "mask": mask}, med_h, ly0, ly1)
        xs.append(p2)
        gs.append(g6)
    if not xs:
        return {"page_id": pid, "X": np.zeros((0, 2, 40, 40), np.uint8), "G": np.zeros((0, 6), np.float32)}
    return {"page_id": pid, "X": np.stack(xs, axis=0), "G": np.stack(gs, axis=0)}


def _mine_symbol_from_gold_pages(
    rows: list[dict],
    regex_pat: str,
    seed_models: list,
    target_cls_idx: int,
    h_min_mul: float,
    h_max_mul: float,
    p_thresh: float,
    use_oof_fold: bool,
    max_pages: int = 200,
    workers: int = 6,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Mine high-confidence CCs strictly from pages whose gold .tex contains `regex_pat`, capped by gold count."""
    cand_pages = []
    for r in rows:
        t = Path(r["tex"]).read_text(encoding="utf-8", errors="ignore")
        cnt = len(re.findall(regex_pat, t))
        if cnt > 0:
            cand_pages.append((r["id"], r["image"], cnt))
    rng = random.Random(42)
    if len(cand_pages) > max_pages:
        cand_pages = rng.sample(cand_pages, max_pages)

    jobs = [(pid, img, h_min_mul, h_max_mul) for pid, img, _ in cand_pages]
    cnt_map = {pid: cnt for pid, _, cnt in cand_pages}
    out_x, out_g, out_p = [], [], []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_mine_page_worker, jobs, chunksize=4):
            pid = res["page_id"]
            Xp, Gp = res["X"], res["G"]
            if len(Xp) == 0:
                continue
            if use_oof_fold:
                m = seed_models[T.page_fold(pid, 3)]
                probs = T._predict_probs(m, Xp, Gp, device="cpu")
            else:
                probs = T.ensemble_predict(seed_models, Xp, Gp, device="cpu")
            ps = probs[:, target_cls_idx]
            good = np.flatnonzero(ps >= p_thresh)
            if len(good) == 0:
                continue
            cap = cnt_map[pid]
            if len(good) > cap:
                good = good[np.argsort(-ps[good])[:cap]]
            out_x.append(Xp[good])
            out_g.append(Gp[good])
            out_p.extend([pid] * len(good))
    if not out_x:
        return np.zeros((0, 2, 40, 40), np.uint8), np.zeros((0, 6), np.float32), []
    return np.concatenate(out_x, axis=0), np.concatenate(out_g, axis=0), out_p


def _harvest_other_ccs_worker(args: tuple[str, str, int]) -> list[dict[str, Any]]:
    """Harvest diverse background CCs (parentheses, lowercase letters, digits, punctuation, operators) from a page."""
    T.set_below_normal_priority()
    pid, img_path, max_n = args
    gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return []
    H, W = gray.shape
    bw = E.binarize_page(gray)
    tsv_lines = E.run_tesseract_tsv(gray, lang="eng")
    med_h = E.estimate_med_h(bw, tsv_lines)
    num, lab, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    line_ys = [(ln["y0"], ln["y1"]) for ln in tsv_lines]
    cands = []
    for i in range(1, num):
        x, y, w1, h1, ar = [int(v) for v in st[i]]
        if y < int(0.08 * H) or y > int(0.92 * H):
            continue
        if ar < 25 or not (0.42 * med_h <= h1 <= 2.0 * med_h) or not (0.14 * med_h <= w1 <= 1.7 * med_h):
            continue
        cands.append((i, x, y, w1, h1))
    rng = random.Random(hash(pid) & 0xFFFFFFFF)
    if len(cands) > max_n:
        cands = rng.sample(cands, max_n)
    out = []
    for i, x, y, w1, h1 in cands:
        yc = y + 0.5 * h1
        ly0, ly1 = y, y + h1
        for a, b in line_ys:
            if a - med_h <= yc <= b + med_h:
                ly0, ly1 = a, b
                break
        mask = (lab[y : y + h1, x : x + w1] == i).astype(np.uint8) * 255
        p2, g6 = E.make_2ch_patch(gray, {"x": x, "y": y, "w": w1, "h": h1, "mask": mask}, med_h, ly0, ly1)
        out.append({"page_id": pid, "patch": p2, "geo": g6})
    return out


def _harvest_cauchy_frac_worker(args: tuple[int, str, str, str]) -> list[dict[str, Any]]:
    r"""Harvest thin Gauthier-Villars `\partial` or `d` fractions from Cauchy S1 V01 pp. 46-536 (strictly excluding pp. 1-45)."""
    T.set_below_normal_priority()
    pg, jp2_name, tex_path, target_lbl = args
    try:
        with zipfile.ZipFile(CAUCHY_ZIP) as zf:
            gray = np.asarray(Image.open(io.BytesIO(zf.read(jp2_name))).convert("L"))
    except Exception:
        return []
    H, W = gray.shape
    bw = E.binarize_page(gray)
    tsv_lines = E.run_tesseract_tsv(gray, lang="eng")
    med_h = E.estimate_med_h(bw, tsv_lines)
    bars = H2.detect_fraction_bars(bw, med_h)
    if not bars:
        return []
    pid = f"cauchy_s1v01_p{pg:04d}"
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
        if not (2 <= len(ccs_n) <= 6 and 2 <= len(ccs_d) <= 6):
            continue
        cn, cd = ccs_n[0], ccs_d[0]
        if (by - (cn["y"] + cn["h"])) > 0.70 * med_h or (cd["y"] - (by + bh1)) > 0.70 * med_h:
            continue
        if abs(cn["w"] - cd["w"]) / max(1.0, float(max(cn["w"], cd["w"]))) > 0.28:
            continue
        if abs(cn["h"] - cd["h"]) / max(1.0, float(max(cn["h"], cd["h"]))) > 0.28:
            continue
        pn, gn = E.make_2ch_patch(gray, cn, med_h, ry0_n, ry1_n)
        pd, gd = E.make_2ch_patch(gray, cd, med_h, ry0_d, ry1_d)
        a0, b0 = pn[0].astype(np.float32).ravel(), pd[0].astype(np.float32).ravel()
        a0 -= a0.mean(); b0 -= b0.mean()
        denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
        if denom <= 1e-6 or float(np.dot(a0, b0) / denom) < 0.58:
            continue
        for c0, p2, g6 in [(cn, pn, gn), (cd, pd, gd)]:
            bk = (c0["x"], c0["y"], c0["w"], c0["h"])
            if bk not in seen:
                seen.add(bk)
                out.append({"page_id": pid, "label": target_lbl, "patch": p2, "geo": g6})
    return out


def _apply_stroke_contrast_aug(xb: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Random mild morphological bold/thin + contrast jitter to eliminate foundry boldness shortcuts."""
    # Random contrast scaling per batch [0.65, 1.35]
    gain = float(rng.uniform(0.65, 1.35))
    xb = torch.clamp(xb * gain, 0.0, 1.0)
    # 30% mild dilate (bold), 25% mild erode (thin) via fast 3x3 max/min pool blend
    r = float(rng.random())
    if r < 0.30:
        dil = F.max_pool2d(xb, kernel_size=3, stride=1, padding=1)
        xb = 0.55 * xb + 0.45 * dil
    elif r < 0.55:
        ero = -F.max_pool2d(-xb, kernel_size=3, stride=1, padding=1)
        xb = 0.60 * xb + 0.40 * ero
    return xb


def train_fold_robust(
    X_tr: np.ndarray,
    G_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    G_va: np.ndarray,
    n_classes: int,
    seed: int = 0,
    epochs: int = 10,
    batch_size: int = 128,
    stroke_aug: bool = True,
) -> tuple[ContextGlyphNet, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    net = ContextGlyphNet(n_classes=n_classes, in_channels=X_tr.shape[1], n_geo=G_tr.shape[1])
    cw = T.compute_class_weights(y_tr, n_classes, power=0.5)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.02)
    steps = max(1, (len(X_tr) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=4e-3, total_steps=steps * epochs + 1)

    n = len(X_tr)
    rng = np.random.default_rng(seed + 555)
    for _ in range(epochs):
        net.train()
        perm = rng.permutation(n)
        for k in range(0, n, batch_size):
            idx = perm[k : k + batch_size]
            if len(idx) < 4:
                continue
            xb = torch.from_numpy(X_tr[idx]).float().div_(255.0)
            sx, sy = int(rng.integers(-2, 3)), int(rng.integers(-2, 3))
            if sx != 0 or sy != 0:
                xb = torch.roll(xb, shifts=(sx, sy), dims=(2, 3))
            if stroke_aug:
                xb = _apply_stroke_contrast_aug(xb, rng)
            gb = torch.from_numpy(G_tr[idx]).float()
            yb = torch.from_numpy(y_tr[idx]).long()
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(xb, gb), yb, weight=cw, label_smoothing=0.02)
            loss.backward()
            opt.step()
            sched.step()
    return net, T._predict_probs(net, X_va, G_va, device="cpu")


def run_2round_robust(
    X: np.ndarray,
    G: np.ndarray,
    y: np.ndarray,
    page_ids: list[str],
    class_names: list[str],
    out_dir: Path,
    X_test: np.ndarray | None = None,
    G_test: np.ndarray | None = None,
    y_test: np.ndarray | None = None,
    epochs_r1: int = 8,
    epochs_r2: int = 10,
    stroke_aug: bool = True,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "round1").mkdir(exist_ok=True)
    (out_dir / "round2").mkdir(exist_ok=True)
    n_cls = len(class_names)
    folds = np.array([T.page_fold(p, 3) for p in page_ids], dtype=np.int64)
    t0 = time.time()

    oof_r1 = np.zeros((len(X), n_cls), dtype=np.float32)
    r1_acc = []
    for f in range(3):
        tr, va = folds != f, folds == f
        net, pr = train_fold_robust(X[tr], G[tr], y[tr], X[va], G[va], n_cls, seed=100 + f, epochs=epochs_r1, stroke_aug=stroke_aug)
        oof_r1[va] = pr
        torch.save({"state_dict": net.state_dict(), "class_names": class_names, "in_channels": int(X.shape[1]), "n_geo": int(G.shape[1])}, out_dir / "round1" / f"net_{f}.pt")
        acc = float((pr.argmax(1) == y[va]).mean())
        r1_acc.append(round(acc, 5))
        print(f"  [{time.time()-t0:5.1f}s] R1 fold {f}: {acc:.4%}", flush=True)

    keep = oof_r1[np.arange(len(y)), y] >= 0.15
    Xk, Gk, yk, fk = X[keep], G[keep], y[keep], folds[keep]
    print(f"  [{time.time()-t0:5.1f}s] Self-clean: kept {int(keep.sum())}/{len(y)}, dropped {int((~keep).sum())}", flush=True)

    oof_r2 = np.zeros((len(Xk), n_cls), dtype=np.float32)
    r2_models, r2_acc = [], []
    for f in range(3):
        tr, va = fk != f, fk == f
        net, pr = train_fold_robust(Xk[tr], Gk[tr], yk[tr], Xk[va], Gk[va], n_cls, seed=200 + f, epochs=epochs_r2, stroke_aug=stroke_aug)
        oof_r2[va] = pr
        r2_models.append(net)
        torch.save({"state_dict": net.state_dict(), "class_names": class_names, "in_channels": int(X.shape[1]), "n_geo": int(G.shape[1])}, out_dir / "round2" / f"net_{f}.pt")
        acc = float((pr.argmax(1) == yk[va]).mean())
        r2_acc.append(round(acc, 5))
        print(f"  [{time.time()-t0:5.1f}s] R2 fold {f}: {acc:.4%}", flush=True)

    preds_r2 = oof_r2.argmax(1)
    per_r2 = {}
    for ci, cname in enumerate(class_names):
        m = yk == ci
        tp = int(((preds_r2 == ci) & m).sum())
        fp = int(((preds_r2 == ci) & (~m)).sum())
        fn = int(((preds_r2 != ci) & m).sum())
        per_r2[cname] = {"n": int(m.sum()), "precision": round(tp / max(1, tp + fp), 4), "recall": round(tp / max(1, tp + fn), 4)}

    rep: dict[str, Any] = {
        "class_names": class_names,
        "params": count_params(r2_models[0]),
        "device": "cpu",
        "stroke_contrast_aug": stroke_aug,
        "elapsed_sec": round(time.time() - t0, 1),
        "n_train_raw": int(len(X)),
        "n_train_pages": len(set(page_ids)),
        "n_dropped_r1": int((~keep).sum()),
        "n_train_r2_clean": int(len(Xk)),
        "round1_fold_acc": r1_acc,
        "round1_oof_acc": round(float((oof_r1.argmax(1) == y).mean()), 5),
        "round2_fold_acc": r2_acc,
        "round2_oof_acc": round(float((preds_r2 == yk).mean()), 5),
        "round2_per_class": per_r2,
    }
    if X_test is not None and len(X_test):
        ens = T.ensemble_predict(r2_models, X_test, G_test, device="cpu")
        pte = ens.argmax(1)
        pmax = ens.max(1)
        sel = {
            f"p>={tau:.2f}": {
                "coverage": round(float((pmax >= tau).mean()), 4),
                "acc": round(float((pte[pmax >= tau] == y_test[pmax >= tau]).mean()), 5) if (pmax >= tau).any() else None,
                "n": int((pmax >= tau).sum()),
            }
            for tau in (0.70, 0.85, 0.95)
        }
        te_pc = {}
        for ci, cname in enumerate(class_names):
            m = y_test == ci
            if not m.any():
                continue
            tp = int(((pte == ci) & m).sum())
            fp = int(((pte == ci) & (~m)).sum())
            fn = int(((pte != ci) & m).sum())
            te_pc[cname] = {"n": int(m.sum()), "precision": round(tp / max(1, tp + fp), 4), "recall": round(tp / max(1, tp + fn), 4)}
        rep["heldout_test"] = {
            "n_samples": int(len(X_test)),
            "ensemble_acc": round(float((pte == y_test).mean()), 5),
            "selective": sel,
            "per_class": te_pc,
        }
        print(f"  [{time.time()-t0:5.1f}s] HELD-OUT TEST ({len(X_test)}): acc={rep['heldout_test']['ensemble_acc']:.4%} | p>=0.95: {sel['p>=0.95']}", flush=True)
    (out_dir / "train_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return rep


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

    # 1. Harvest diverse `other_glyph` background pool (~4,000 CCs) from pages with ZERO Gamma/delta/omega/nu
    bg_cache = CACHE_DIR / "wave2_bg_and_cauchy_fracs.npz"
    if bg_cache.exists():
        zbg = np.load(bg_cache, allow_pickle=True)
        X_bg, G_bg, P_bg = zbg["X_bg"], zbg["G_bg"], [str(p) for p in zbg["P_bg"]]
        X_bg_va, G_bg_va = zbg["X_bg_va"], zbg["G_bg_va"]
        X_cp, G_cp, L_cp, P_cp = zbg["X_cp"], zbg["G_cp"], zbg["L_cp"], [str(p) for p in zbg["P_cp"]]
        print(f"Loaded Wave 2 bg/Cauchy cache: bg_tr={len(X_bg)}, bg_va={len(X_bg_va)}, cauchy_fracs={len(X_cp)}", flush=True)
    else:
        clean_bg_tr = []
        for r in train_rows:
            t = Path(r["tex"]).read_text(encoding="utf-8", errors="ignore")
            if not any(sym in t for sym in (r"\Gamma", r"\delta", r"\partial", r"\omega", r"\nu")):
                clean_bg_tr.append((r["id"], r["image"], 28))
        rng0 = random.Random(42)
        bg_sel = rng0.sample(clean_bg_tr, min(160, len(clean_bg_tr)))
        bg_va_jobs = []
        for r in val_rows:
            t = Path(r["tex"]).read_text(encoding="utf-8", errors="ignore")
            if not any(sym in t for sym in (r"\Gamma", r"\delta", r"\partial", r"\omega", r"\nu")):
                bg_va_jobs.append((r["id"], r["image"], 24))

        # Cauchy S1 V01 pp. 46-536 thin \partial / d fractions (strictly excluding pp. 1-45!)
        cauchy_jobs = []
        if CAUCHY_ZIP.exists() and CAUCHY_TEX_DIR.exists():
            with zipfile.ZipFile(CAUCHY_ZIP) as zf:
                jp2s = sorted(n for n in zf.namelist() if n.lower().endswith(".jp2"))
            for pg in range(46, len(jp2s) + 1):
                tp = CAUCHY_TEX_DIR / f"p{pg:04d}.tex"
                if not tp.exists():
                    continue
                t = tp.read_text(encoding="utf-8", errors="ignore")
                fp = len(re.findall(r"\\(?:t|d)?frac\{\\partial", t))
                fd = len(re.findall(r"\\(?:t|d)?frac\{d(?![A-Za-z])", t))
                fdel = len(re.findall(r"\\(?:t|d)?frac\{\\delta", t))
                if fp > 0 and fd == 0 and fdel == 0:
                    cauchy_jobs.append((pg, jp2s[pg - 1], str(tp), "math:\\partial"))
                elif fd > 0 and fp == 0 and fdel == 0:
                    cauchy_jobs.append((pg, jp2s[pg - 1], str(tp), "math:d"))

        print(f"Harvesting bg_tr ({len(bg_sel)} pp), bg_va ({len(bg_va_jobs)} pp), cauchy_fracs ({len(cauchy_jobs)} pp)...", flush=True)
        bg_tr_s, bg_va_s, cp_s = [], [], []
        with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
            for res in ex.map(_harvest_other_ccs_worker, bg_sel, chunksize=4):
                bg_tr_s.extend(res)
            for res in ex.map(_harvest_other_ccs_worker, bg_va_jobs, chunksize=4):
                bg_va_s.extend(res)
            for res in ex.map(_harvest_cauchy_frac_worker, cauchy_jobs, chunksize=4):
                cp_s.extend(res)
        X_bg = np.stack([s["patch"] for s in bg_tr_s], axis=0)
        G_bg = np.stack([s["geo"] for s in bg_tr_s], axis=0)
        P_bg = [s["page_id"] for s in bg_tr_s]
        X_bg_va = np.stack([s["patch"] for s in bg_va_s], axis=0) if bg_va_s else np.zeros((0, 2, 40, 40), np.uint8)
        G_bg_va = np.stack([s["geo"] for s in bg_va_s], axis=0) if bg_va_s else np.zeros((0, 6), np.float32)
        X_cp = np.stack([s["patch"] for s in cp_s], axis=0) if cp_s else np.zeros((0, 2, 40, 40), np.uint8)
        G_cp = np.stack([s["geo"] for s in cp_s], axis=0) if cp_s else np.zeros((0, 6), np.float32)
        L_cp = np.array([s["label"] for s in cp_s], dtype=object)
        P_cp = [s["page_id"] for s in cp_s]
        print(f"[{time.time()-t0:.1f}s] Harvested bg_tr={len(X_bg)}, bg_va={len(X_bg_va)}, cauchy_fracs={collections.Counter(L_cp)}", flush=True)
        np.savez_compressed(bg_cache, X_bg=X_bg, G_bg=G_bg, P_bg=np.array(P_bg, dtype=object),
                            X_bg_va=X_bg_va, G_bg_va=G_bg_va,
                            X_cp=X_cp, G_cp=G_cp, L_cp=L_cp, P_cp=np.array(P_cp, dtype=object))

    summary = {}
    rng = np.random.default_rng(777)

    # =========================================================================
    # WAVE 2A (Clean): gamma_vs_lookalikes_v2 (+ other_glyph background class!)
    # =========================================================================
    print("\n=== Wave 2A (Clean): gamma_vs_lookalikes_v2 (6 classes incl. other_glyph) ===", flush=True)
    g_mask = w1_tr["labels"] == "math:\\Gamma"
    Xg_seed, Gg_seed, Pg_seed = w1_tr["X"][g_mask], w1_tr["G"][g_mask], [str(p) for p in w1_tr["page_ids"][g_mask]]

    cap_classes = ["cap:I", "cap:T", "cap:F", "cap:other"]
    Xc_l, Gc_l, Yc_l, Pc_l = [Xg_seed], [Gg_seed], [np.zeros(len(Xg_seed), np.int64)], list(Pg_seed)
    for ci, clbl in enumerate(cap_classes, 1):
        idx = np.flatnonzero(w2_tr["labels"] == clbl)
        xs_c = [w2_tr["X"][idx]] if len(idx) else []
        gs_c = [w2_tr["G"][idx]] if len(idx) else []
        ps_c = [str(p) for p in w2_tr["page_ids"][idx]] if len(idx) else []
        if clbl == "cap:I":
            iw = np.flatnonzero(w1_tr["labels"] == "prose:I")
            if len(iw):
                xs_c.append(w1_tr["X"][iw]); gs_c.append(w1_tr["G"][iw]); ps_c.extend(str(p) for p in w1_tr["page_ids"][iw])
        Xc_cat, Gc_cat = np.concatenate(xs_c, axis=0), np.concatenate(gs_c, axis=0)
        if len(Xc_cat) > 1200:
            sub = rng.choice(len(Xc_cat), 1200, replace=False)
            Xc_cat, Gc_cat, ps_c = Xc_cat[sub], Gc_cat[sub], [ps_c[k] for k in sub]
        Xc_l.append(Xc_cat); Gc_l.append(Gc_cat); Yc_l.append(np.full(len(Xc_cat), ci, np.int64)); Pc_l.extend(ps_c)
    # Class 5 = other_glyph (2,500 diverse non-Gamma glyphs!)
    bg_i = rng.choice(len(X_bg), min(2500, len(X_bg)), replace=False)
    Xc_l.append(X_bg[bg_i]); Gc_l.append(G_bg[bg_i]); Yc_l.append(np.full(len(bg_i), 5, np.int64)); Pc_l.extend(P_bg[k] for k in bg_i)

    X_s, G_s, Y_s = np.concatenate(Xc_l), np.concatenate(Gc_l), np.concatenate(Yc_l)
    folds_s = np.array([T.page_fold(p, 3) for p in Pc_l], dtype=np.int64)
    seed_ga = [train_fold_robust(X_s[folds_s != f], G_s[folds_s != f], Y_s[folds_s != f], X_s[folds_s == f], G_s[folds_s == f], 6, seed=300 + f, epochs=8, stroke_aug=True)[0] for f in range(3)]
    Xg_m, Gg_m, Pg_m = _mine_symbol_from_gold_pages(train_rows, r"\\Gamma\b", seed_ga, 0, 0.80, 2.0, 0.82, True, 160, 6)
    print(f"  Mined {len(Xg_m)} clean Gamma crops (with other_glyph guard)!", flush=True)
    if len(Xg_m):
        H2.save_sheet(Xg_m, np.array(["clean_mined:\\Gamma"] * len(Xg_m)), ["clean_mined:\\Gamma"], CACHE_DIR / "wave2_clean_gamma_sheet.png", cols=15)
    Xg_va, Gg_va, _ = _mine_symbol_from_gold_pages(val_rows, r"\\Gamma\b", seed_ga, 0, 0.80, 2.0, 0.82, False, 20, 4)

    X_ga_tr = np.concatenate([Xg_seed, Xg_m] + Xc_l[1:])
    G_ga_tr = np.concatenate([Gg_seed, Gg_m] + Gc_l[1:])
    Y_ga_tr = np.concatenate([np.zeros(len(Xg_seed) + len(Xg_m), np.int64)] + Yc_l[1:])
    P_ga_tr = list(Pg_seed) + list(Pg_m) + Pc_l[len(Pg_seed):]

    Xgv_l, Ggv_l, Ygv_l = ([Xg_va], [Gg_va], [np.zeros(len(Xg_va), np.int64)]) if len(Xg_va) else ([], [], [])
    for ci, clbl in enumerate(cap_classes, 1):
        idx = np.flatnonzero(w2_va["labels"] == clbl)
        if len(idx):
            Xgv_l.append(w2_va["X"][idx]); Ggv_l.append(w2_va["G"][idx]); Ygv_l.append(np.full(len(idx), ci, np.int64))
    if len(X_bg_va):
        Xgv_l.append(X_bg_va); Ggv_l.append(G_bg_va); Ygv_l.append(np.full(len(X_bg_va), 5, np.int64))
    summary["gamma_vs_lookalikes_v2"] = run_2round_robust(
        X_ga_tr, G_ga_tr, Y_ga_tr, P_ga_tr, ["greek_Gamma", "cap_I", "cap_T", "cap_F", "cap_other", "other_glyph"],
        MODELS_ROOT / "gamma_vs_lookalikes_v2", np.concatenate(Xgv_l), np.concatenate(Ggv_l), np.concatenate(Ygv_l),
        epochs_r1=8, epochs_r2=10, stroke_aug=True,
    )

    # =========================================================================
    # WAVE 2B (Clean): partial_delta_d_v2 (+ Cauchy thin fracs + other_glyph + stroke aug!)
    # =========================================================================
    print("\n=== Wave 2B (Clean): partial_delta_d_v2 (4 classes + Cauchy thin fracs + stroke aug) ===", flush=True)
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

    bg2 = rng.choice(len(X_bg), min(2500, len(X_bg)), replace=False)
    X_ds = np.concatenate([Xp_all, w1_tr["X"][del_s], Xd_all, X_bg[bg2]])
    G_ds = np.concatenate([Gp_all, w1_tr["G"][del_s], Gd_all, G_bg[bg2]])
    Y_ds = np.concatenate([np.zeros(len(Xp_all), np.int64), np.ones(len(del_s), np.int64), np.full(len(Xd_all), 2, np.int64), np.full(len(bg2), 3, np.int64)])
    P_ds = Pp_all + [str(p) for p in w1_tr["page_ids"][del_s]] + Pd_all + [P_bg[k] for k in bg2]
    fds = np.array([T.page_fold(p, 3) for p in P_ds], dtype=np.int64)
    seed_del = [train_fold_robust(X_ds[fds != f], G_ds[fds != f], Y_ds[fds != f], X_ds[fds == f], G_ds[fds == f], 4, seed=400 + f, epochs=8, stroke_aug=True)[0] for f in range(3)]
    Xdel_m, Gdel_m, Pdel_m = _mine_symbol_from_gold_pages(train_rows, r"\\delta\b", seed_del, 1, 0.65, 1.8, 0.85, True, 220, 6)
    print(f"  Mined {len(Xdel_m)} clean \\delta crops (with other_glyph guard, p>=0.85)!", flush=True)
    if len(Xdel_m):
        H2.save_sheet(Xdel_m, np.array(["clean_mined:\\delta"] * len(Xdel_m)), ["clean_mined:\\delta"], CACHE_DIR / "wave2_clean_delta_sheet.png", cols=15)

    X_pd_tr = np.concatenate([Xp_all, w1_tr["X"][del_s], Xdel_m, Xd_all, X_bg[bg2]])
    G_pd_tr = np.concatenate([Gp_all, w1_tr["G"][del_s], Gdel_m, Gd_all, G_bg[bg2]])
    Y_pd_tr = np.concatenate([np.zeros(len(Xp_all), np.int64), np.ones(len(del_s) + len(Xdel_m), np.int64), np.full(len(Xd_all), 2, np.int64), np.full(len(bg2), 3, np.int64)])
    P_pd_tr = Pp_all + [str(p) for p in w1_tr["page_ids"][del_s]] + Pdel_m + Pd_all + [P_bg[k] for k in bg2]

    pv, dv = np.flatnonzero(w2_va["labels"] == "math:\\partial"), np.flatnonzero(w2_va["labels"] == "math:d")
    X_pd_va = np.concatenate([w2_va["X"][pv], w2_va["X"][dv], X_bg_va])
    G_pd_va = np.concatenate([w2_va["G"][pv], w2_va["G"][dv], G_bg_va])
    Y_pd_va = np.concatenate([np.zeros(len(pv), np.int64), np.full(len(dv), 2, np.int64), np.full(len(X_bg_va), 3, np.int64)])
    summary["partial_delta_d_v2"] = run_2round_robust(
        X_pd_tr, G_pd_tr, Y_pd_tr, P_pd_tr, ["partial", "delta", "math_d", "other_glyph"],
        MODELS_ROOT / "partial_delta_d_v2", X_pd_va, G_pd_va, Y_pd_va,
        epochs_r1=8, epochs_r2=10, stroke_aug=True,
    )

    # =========================================================================
    # WAVE 2C (Clean): greek_omega_nu_v2 (5 classes incl. other_glyph guard!)
    # =========================================================================
    print("\n=== Wave 2C (Clean): greek_omega_nu_v2 (5 classes incl. other_glyph guard) ===", flush=True)
    v_idx = np.flatnonzero(np.isin(w1_tr["labels"], ["math:v", "prose:v"]))
    nu_idx = np.flatnonzero(w1_tr["labels"] == "math:\\nu")
    w_idx = np.flatnonzero(np.isin(w1_tr["labels"], ["math:w", "prose:w"]))
    om_idx = np.flatnonzero(w1_tr["labels"] == "math:\\omega")
    v_sel = rng.choice(v_idx, min(2000, len(v_idx)), replace=False)
    w_sel = rng.choice(w_idx, min(2000, len(w_idx)), replace=False)
    bg3 = rng.choice(len(X_bg), min(2500, len(X_bg)), replace=False)

    X_gs = np.concatenate([w1_tr["X"][v_sel], w1_tr["X"][nu_idx], w1_tr["X"][w_sel], w1_tr["X"][om_idx], X_bg[bg3]])
    G_gs = np.concatenate([w1_tr["G"][v_sel], w1_tr["G"][nu_idx], w1_tr["G"][w_sel], w1_tr["G"][om_idx], G_bg[bg3]])
    Y_gs = np.concatenate([np.zeros(len(v_sel), np.int64), np.ones(len(nu_idx), np.int64), np.full(len(w_sel), 2, np.int64), np.full(len(om_idx), 3, np.int64), np.full(len(bg3), 4, np.int64)])
    P_gs = [str(p) for p in w1_tr["page_ids"][v_sel]] + [str(p) for p in w1_tr["page_ids"][nu_idx]] + [str(p) for p in w1_tr["page_ids"][w_sel]] + [str(p) for p in w1_tr["page_ids"][om_idx]] + [P_bg[k] for k in bg3]
    fgs = np.array([T.page_fold(p, 3) for p in P_gs], dtype=np.int64)
    seed_grk = [train_fold_robust(X_gs[fgs != f], G_gs[fgs != f], Y_gs[fgs != f], X_gs[fgs == f], G_gs[fgs == f], 5, seed=500 + f, epochs=8, stroke_aug=True)[0] for f in range(3)]

    Xnu_m, Gnu_m, Pnu_m = _mine_symbol_from_gold_pages(train_rows, r"\\nu\b", seed_grk, 1, 0.45, 1.25, 0.85, True, 220, 6)
    Xom_m, Gom_m, Pom_m = _mine_symbol_from_gold_pages(train_rows, r"\\omega\b", seed_grk, 3, 0.45, 1.25, 0.85, True, 220, 6)
    print(f"  Mined {len(Xnu_m)} clean \\nu & {len(Xom_m)} clean \\omega (with other_glyph guard, p>=0.85)!", flush=True)
    if len(Xnu_m) or len(Xom_m):
        Xm = np.concatenate([x for x in (Xnu_m, Xom_m) if len(x)], axis=0)
        Lm = np.array(["clean_mined:\\nu"] * len(Xnu_m) + ["clean_mined:\\omega"] * len(Xom_m))
        H2.save_sheet(Xm, Lm, ["clean_mined:\\nu", "clean_mined:\\omega"], CACHE_DIR / "wave2_clean_greek_sheet.png", cols=15)

    X_gr_tr = np.concatenate([w1_tr["X"][v_sel], w1_tr["X"][nu_idx], Xnu_m, w1_tr["X"][w_sel], w1_tr["X"][om_idx], Xom_m, X_bg[bg3]])
    G_gr_tr = np.concatenate([w1_tr["G"][v_sel], w1_tr["G"][nu_idx], Gnu_m, w1_tr["G"][w_sel], w1_tr["G"][om_idx], Gom_m, G_bg[bg3]])
    Y_gr_tr = np.concatenate([np.zeros(len(v_sel), np.int64), np.ones(len(nu_idx) + len(Xnu_m), np.int64), np.full(len(w_sel), 2, np.int64), np.full(len(om_idx) + len(Xom_m), 3, np.int64), np.full(len(bg3), 4, np.int64)])
    P_gr_tr = [str(p) for p in w1_tr["page_ids"][v_sel]] + [str(p) for p in w1_tr["page_ids"][nu_idx]] + Pnu_m + [str(p) for p in w1_tr["page_ids"][w_sel]] + [str(p) for p in w1_tr["page_ids"][om_idx]] + Pom_m + [P_bg[k] for k in bg3]

    vv = np.flatnonzero(np.isin(w1_va["labels"], ["math:v", "prose:v"]))
    wv = np.flatnonzero(np.isin(w1_va["labels"], ["math:w", "prose:w"]))
    omv = np.flatnonzero(w1_va["labels"] == "math:\\omega")
    X_gr_va = np.concatenate([w1_va["X"][vv], w1_va["X"][wv], w1_va["X"][omv], X_bg_va])
    G_gr_va = np.concatenate([w1_va["G"][vv], w1_va["G"][wv], w1_va["G"][omv], G_bg_va])
    Y_gr_va = np.concatenate([np.zeros(len(vv), np.int64), np.full(len(wv), 2, np.int64), np.full(len(omv), 3, np.int64), np.full(len(X_bg_va), 4, np.int64)])
    summary["greek_omega_nu_v2"] = run_2round_robust(
        X_gr_tr, G_gr_tr, Y_gr_tr, P_gr_tr, ["latin_v", "greek_nu", "latin_w", "greek_omega", "other_glyph"],
        MODELS_ROOT / "greek_omega_nu_v2", X_gr_va, G_gr_va, Y_gr_va,
        epochs_r1=8, epochs_r2=10, stroke_aug=True,
    )

    out_s = MODELS_ROOT / "WAVE2_SUMMARY.json"
    out_s.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== CLEAN WAVE 2 COMPLETE ->", out_s, "===", flush=True)


if __name__ == "__main__":
    main()
