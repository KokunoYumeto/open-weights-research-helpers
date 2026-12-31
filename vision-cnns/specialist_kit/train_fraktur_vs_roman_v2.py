r"""Wave 2c-v2 Specialist Vision CNN: Cross-Publisher Fraktur / Script Capitals Detector (`fraktur_vs_roman_v2`, CC0-1.0).

Upgrades `fraktur_vs_roman_v1` to eliminate cross-publisher domain-shift false positives on unseen
English Cambridge University Press prints (e.g. Sylvester 1908: `&`, bold section numerals `3/5/6/9`,
swash `Q`, wide `C`, `\Omega`, fused `U)`/`K)`/`C)`/`N)`) AND German 19c Antiqua prints (e.g. Möbius,
Steiner, Frobenius, Lie: `§` section signs, German swash `Q`, italic `z`, `\beta`, fused `T)`/`C)`/`(y`),
while preserving 100% zero-shot transfer onto unseen French Gauthier-Villars Cauchy (`\mathfrak`, `\mathcal{E}`).

Key empirical improvements over `v1` (every choice grounded in 1:1 visual audit):
  1. Multi-publisher zero-Fraktur hard-negative mining (using exact inference-matching CC extraction
     and `mx >= 145` dark-ink gate):
       - English Cambridge University Press (`en:Cayley_V1` pages strictly `> 5` pages away from any
         `\mathfrak`/`\mathcal`/`\mathscr` paper in Cayley Vol. I, prioritizing `&`/`&c.` pages;
         100% zero overlap with `Sylvester Vol. II`).
       - German 19c Antiqua (`de:F*, LE, LH, LI, M6, MD, MG` zero-Fraktur pages — verified 0/96
         real-Fraktur contamination on visual audit; captures `§`, `Q`, `z`, `\beta`, fused parens;
         100% zero overlap with `Mobius` / `Steiner`).
       - French Gauthier-Villars (`Cauchy S1 V01 pp. 46-536` + `fr:ABEL_I/II` zero-Fraktur pages;
         strictly holds out `Cauchy S1 V01 pp. 1-45` and ALL of `Cauchy S1 V02-V12`).
       - Explicitly EXCLUDES `it:B3` from negative mining (visual audit caught real unlabeled printed
         blackletter `\mathfrak{c, r, o, n, Q}` in Bianchi Vol. 3!).
  2. Fixes braceless `\mathfrak A` regex in gold positive mining (`\mathfrak(?:\{([A-Z])\}|\s+([A-Z])\b)`),
     recovering additional authentic Cambridge Fraktur capitals from `en:Cayley_V1`.
  3. Two-stage cached workflow (`--mine-only` -> mandatory visual inspection of top mined negatives ->
     `--train-only` with optional `EXCLUDE_NEG_PIDS`) so zero unlabeled Fraktur ever leaks into `not_fraktur`.

Strictly CPU-only (`0 MiB` VRAM, `BELOW_NORMAL_PRIORITY_CLASS`), ~506K params (~2.0 MB/fold), CC0-1.0.
"""
from __future__ import annotations

import argparse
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
import oof_trainer as T
import train_wave2_clean as W2

DATA_ROOT = Path(os.environ.get("MATH_OCR_4LANG_DIR", "./data/multiauthor_19c_v2_4lang"))
CACHE_DIR = Path(os.environ.get("SPECIALIST_CNN_CACHE_DIR", "./data/specialist_cnns_v1_cache"))
CAUCHY_ZIP = Path(os.environ.get("CAUCHY_S1V01_JP2_ZIP", "./scans/Cauchy_S1_V01_jp2.zip"))
CAUCHY_TEX_DIR = Path(os.environ.get("CAUCHY_S1V01_TEX_DIR", "./ocr/Cauchy_S1_V01/pages"))
MODELS_ROOT = KIT_DIR.parent / "models"

CLASSES = ["fraktur_cap", "not_fraktur"]

# Page IDs excluded from negative mining after 1:1 visual audit of mined contact sheets:
#   - en_C1_p006, p007, p014, p015: Cayley paper [1] uses unlabeled printed \mathfrak{n}
#   - en_C1_p030, p185: unlabeled printed calligraphic/gothic \mathfrak{c} / \mathcal{E}'
#   - de_F03_p230, de_F59_p558: bold decorative/outlined section initials
EXCLUDE_NEG_PIDS: set[str] = {
    "en_C1_p006", "en_C1_p007", "en_C1_p014", "en_C1_p015",
    "en_C1_p030", "en_C1_p185",
    "de_F03_p230", "de_F59_p558",
}

ANY_FRAK_PAT = re.compile(r"\\(mathfrak|mathcal|mathscr|frak|Bbb|mathbb|cal|scr|textfrak)\b")
CAP_FRAK_PAT = re.compile(r"\\mathfrak(?:\{([A-Z])\}|\s+([A-Z])\b)")
LOW_FRAK_PAT = re.compile(r"\\mathfrak(?:\{([a-z])\}|\s+([a-z])\b)")


def norm_1ch_batch(X: np.ndarray) -> np.ndarray:
    """Peak-intensity normalize 1-ch isolated-ink patches `[N, 1, 40, 40]` uint8 -> `[0, 255]`."""
    if len(X) == 0:
        return X
    out = X.astype(np.float32)
    mx = out.reshape(len(out), -1).max(axis=1)
    scale = np.where(mx > 0, 255.0 / np.maximum(mx, 1.0), 1.0)[:, None, None, None]
    return np.clip(out * scale, 0.0, 255.0).astype(np.uint8)


def _extract_ccs_1ch_from_gray(
    pid: str,
    src_tag: str,
    gray: np.ndarray,
    h_min_mul: float,
    h_max_mul: float,
    min_peak: float = 145.0,
) -> dict[str, Any]:
    H, W = gray.shape
    bw = E.binarize_page(gray)
    tsv_lines = E.run_tesseract_tsv(gray, lang="eng")
    med_h = E.estimate_med_h(bw, tsv_lines)
    if med_h < 20.0:
        return {"page_id": pid, "src": src_tag, "X": np.zeros((0, 1, 40, 40), np.uint8), "G": np.zeros((0, 6), np.float32)}

    num, lab, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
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
        return {"page_id": pid, "src": src_tag, "X": np.zeros((0, 1, 40, 40), np.uint8), "G": np.zeros((0, 6), np.float32)}
    X = np.stack(xs, axis=0)
    G = np.stack(gs, axis=0)
    mx = X.reshape(len(X), -1).max(axis=1).astype(np.float32)
    keep = mx >= min_peak
    if not keep.any():
        return {"page_id": pid, "src": src_tag, "X": np.zeros((0, 1, 40, 40), np.uint8), "G": np.zeros((0, 6), np.float32)}
    return {"page_id": pid, "src": src_tag, "X": norm_1ch_batch(X[keep]), "G": G[keep]}


def _extract_ccs_1ch_img(args: tuple[str, str, str, float, float]) -> dict[str, Any]:
    T.set_below_normal_priority()
    pid, src_tag, img_path, h_min_mul, h_max_mul = args
    gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return {"page_id": pid, "src": src_tag, "X": np.zeros((0, 1, 40, 40), np.uint8), "G": np.zeros((0, 6), np.float32)}
    return _extract_ccs_1ch_from_gray(pid, src_tag, gray, h_min_mul, h_max_mul)


def _extract_ccs_1ch_cauchy(args: tuple[int, str, float, float]) -> dict[str, Any]:
    T.set_below_normal_priority()
    pg, jp2_name, h_min_mul, h_max_mul = args
    pid = f"cauchy_s1v01_p{pg:04d}"
    try:
        with zipfile.ZipFile(CAUCHY_ZIP) as zf:
            gray = np.asarray(Image.open(io.BytesIO(zf.read(jp2_name))).convert("L"))
    except Exception:
        return {"page_id": pid, "src": "fr_cauchy_v01", "X": np.zeros((0, 1, 40, 40), np.uint8), "G": np.zeros((0, 6), np.float32)}
    return _extract_ccs_1ch_from_gray(pid, "fr_cauchy_v01", gray, h_min_mul, h_max_mul)


def _render_labeled_grid(items: list[tuple[np.ndarray, str]], out_path: Path, cols: int = 12) -> None:
    if not items:
        return
    cell_w, cell_h = 92, 64
    rows = (len(items) + cols - 1) // cols
    canvas = np.full((rows * cell_h, cols * cell_w), 245, dtype=np.uint8)
    for idx, (patch, lbl) in enumerate(items):
        r, c = divmod(idx, cols)
        y0, x0 = r * cell_h, c * cell_w
        canvas[y0 + 4 : y0 + 44, x0 + 26 : x0 + 66] = 255 - patch[0]
        cv2.rectangle(canvas, (x0 + 25, y0 + 3), (x0 + 66, y0 + 44), 160, 1)
        cv2.putText(canvas, lbl[:15], (x0 + 3, y0 + 58), cv2.FONT_HERSHEY_SIMPLEX, 0.30, 0, 1, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def _mine_and_cache(cache_path: Path, sheet_dir: Path, workers: int) -> None:
    t0 = time.time()
    train_rows = json.loads((DATA_ROOT / "train.json").read_text(encoding="utf-8"))
    w1_tr = np.load(CACHE_DIR / "train_1696p.npz", allow_pickle=True)
    w2_tr = np.load(CACHE_DIR / "wave2_frac_caps_train.npz", allow_pickle=True)
    zbg = np.load(CACHE_DIR / "wave2_bg_and_cauchy_fracs.npz", allow_pickle=True)

    # Scan train.json for Fraktur pages (braced + braceless) and safe zero-Fraktur pages per publisher
    tr_any_frak: set[str] = set()
    tr_cap_frak: dict[str, tuple[str, int]] = {}
    tr_sum_pages: list[tuple[str, str, str, float, float]] = []
    cayley_frak_pgs: list[int] = []
    cayley_zero: list[tuple[int, str, str, bool]] = []
    de_zero_by_src: dict[str, list[tuple[str, str, str]]] = collections.defaultdict(list)
    fr_abel_zero: list[tuple[str, str, str]] = []

    for r in train_rows:
        t = Path(r["tex"]).read_text(encoding="utf-8", errors="ignore")
        has_f = bool(ANY_FRAK_PAT.search(t))
        if has_f:
            tr_any_frak.add(r["id"])
        caps = CAP_FRAK_PAT.findall(t)
        if caps:
            tr_cap_frak[r["id"]] = (r["image"], len(caps))
        if r["source"] == "Cayley_V1":
            m_pg = re.search(r"p(\d+)", r["id"])
            pg = int(m_pg.group(1)) if m_pg else -1
            if has_f:
                cayley_frak_pgs.append(pg)
            else:
                has_amp = (r"\&" in t) or ("&c" in t)
                cayley_zero.append((pg, r["id"], r["image"], has_amp))
        elif not has_f:
            if (r"\sum" in t or r"\Sigma" in t) and r["source"] != "B3":
                tr_sum_pages.append((r["id"], f"sum_{r['lang']}", r["image"], 1.10, 2.8))
            if r["lang"] == "de":
                de_zero_by_src[r["source"]].append((r["id"], f"de_{r['source']}", r["image"]))
            elif r["lang"] == "fr":
                fr_abel_zero.append((r["id"], f"fr_{r['source']}", r["image"]))

    # Strictly filter en:Cayley_V1 zero-Fraktur pages to >5 pages away from ANY has_frak page!
    cayley_far = [
        (pid, "en_Cayley_V1", img, has_amp)
        for pg, pid, img, has_amp in cayley_zero
        if all(abs(pg - fp) > 5 for fp in cayley_frak_pgs)
    ]
    cayley_far_amp = [(pid, src, img, 0.72, 2.5) for pid, src, img, ha in cayley_far if ha]
    cayley_far_oth = [(pid, src, img, 0.72, 2.5) for pid, src, img, ha in cayley_far if not ha]
    rp = random.Random(2026)
    en_hn_jobs = cayley_far_amp + rp.sample(cayley_far_oth, min(65, len(cayley_far_oth)))

    # Spread German hard-negative mining evenly across all German zero-Fraktur sources (~130 pages)
    de_hn_jobs: list[tuple[str, str, str, float, float]] = []
    for src_name, rows_src in sorted(de_zero_by_src.items()):
        k = min(10 if len(rows_src) >= 10 else len(rows_src), len(rows_src))
        for pid, stag, img in rp.sample(rows_src, k):
            de_hn_jobs.append((pid, stag, img, 0.72, 2.5))
    if len(de_hn_jobs) > 130:
        de_hn_jobs = rp.sample(de_hn_jobs, 130)

    fr_hn_jobs = [(pid, stag, img, 0.72, 2.5) for pid, stag, img in rp.sample(fr_abel_zero, min(25, len(fr_abel_zero)))]
    sum_jobs = rp.sample(tr_sum_pages, min(45, len(tr_sum_pages)))

    # Cauchy S1 V01 pp. 46-536 zero-Fraktur pages (strictly holding out pp. 1-45 and ALL of V02-V12!)
    cauchy_bg_jobs, cauchy_hn_jobs = [], []
    if CAUCHY_ZIP.exists() and CAUCHY_TEX_DIR.exists():
        with zipfile.ZipFile(CAUCHY_ZIP) as zf:
            jp2s = sorted(n for n in zf.namelist() if n.lower().endswith(".jp2"))
        neg_sum, neg_gen, hn_cands = [], [], []
        for pg in range(46, len(jp2s) + 1):
            tp = CAUCHY_TEX_DIR / f"p{pg:04d}.tex"
            if not tp.exists():
                continue
            t = tp.read_text(encoding="utf-8", errors="ignore")
            if not ANY_FRAK_PAT.search(t) and (r"\sideset" not in t):
                hn_cands.append((pg, jp2s[pg - 1], 0.72, 2.5))
                if r"\sum" in t or r"\Sigma" in t:
                    neg_sum.append((pg, jp2s[pg - 1], 0.78, 2.7))
                else:
                    neg_gen.append((pg, jp2s[pg - 1], 0.78, 2.5))
        cauchy_bg_jobs = rp.sample(neg_sum, min(20, len(neg_sum))) + rp.sample(neg_gen, min(30, len(neg_gen)))
        cauchy_hn_jobs = rp.sample(hn_cands, min(80, len(hn_cands)))

    print(
        f"[{time.time()-t0:.1f}s] Jobs: pos_19c={len(tr_cap_frak)} | sum={len(sum_jobs)} | "
        f"cauchy_bg={len(cauchy_bg_jobs)} | hn_en={len(en_hn_jobs)} (amp={len(cayley_far_amp)}) | "
        f"hn_de={len(de_hn_jobs)} | hn_fr_abel={len(fr_hn_jobs)} | hn_cauchy={len(cauchy_hn_jobs)}",
        flush=True,
    )

    # Load existing fraktur_vs_roman_v1 as the mining scorer (already trained with ZERO Sylvester/V02-V12/Mobius!)
    v1_dir = MODELS_ROOT / "fraktur_vs_roman_v1"
    if not (v1_dir / "round2" / "net_2.pt").exists():
        raise FileNotFoundError(f"Expected seed ensemble at {v1_dir}")
    m_v1, _ = T.load_ensemble(v1_dir, device="cpu")
    rng = np.random.default_rng(777)

    # 1. Mine gold 19c Fraktur CAPITALS (including newly fixed braceless \mathfrak A from Cayley_V1!)
    mine_pos_jobs = [(pid, "pos_19c", img, 0.80, 2.3) for pid, (img, _) in sorted(tr_cap_frak.items())]
    pos_x, pos_g, pos_p, pos_sc = [], [], [], []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for i, res in enumerate(ex.map(_extract_ccs_1ch_img, mine_pos_jobs, chunksize=4), 1):
            pid, Xp, Gp = res["page_id"], res["X"], res["G"]
            if len(Xp) == 0:
                continue
            pr = T.ensemble_predict(m_v1, Xp, Gp, device="cpu")
            ps = pr[:, 0]
            good = np.flatnonzero(ps >= 0.85)
            if len(good) == 0:
                continue
            cap = tr_cap_frak[pid][1]
            if len(good) > cap:
                good = good[np.argsort(-ps[good])[:cap]]
            pos_x.append(Xp[good]); pos_g.append(Gp[good])
            pos_p.extend([pid] * len(good))
            pos_sc.extend(ps[good].tolist())
            if i % 40 == 0 or i == len(mine_pos_jobs):
                print(f"  [{time.time()-t0:.1f}s] mined positives {i}/{len(mine_pos_jobs)} ({sum(len(a) for a in pos_x)} glyphs)", flush=True)

    X_pos_m = np.concatenate(pos_x, axis=0) if pos_x else np.zeros((0, 1, 40, 40), np.uint8)
    G_pos_m = np.concatenate(pos_g, axis=0) if pos_g else np.zeros((0, 6), np.float32)

    # 2. Background \sum/\Sigma + Cauchy V01 random body negatives
    bg_x, bg_g, bg_p = [], [], []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_extract_ccs_1ch_img, sum_jobs, chunksize=4):
            Xp, Gp = res["X"], res["G"]
            if len(Xp) == 0:
                continue
            k = min(14, len(Xp))
            pick = rng.choice(len(Xp), k, replace=False)
            bg_x.append(Xp[pick]); bg_g.append(Gp[pick]); bg_p.extend([res["page_id"]] * k)
        for res in ex.map(_extract_ccs_1ch_cauchy, cauchy_bg_jobs, chunksize=4):
            Xp, Gp = res["X"], res["G"]
            if len(Xp) == 0:
                continue
            k = min(18, len(Xp))
            pick = rng.choice(len(Xp), k, replace=False)
            bg_x.append(Xp[pick]); bg_g.append(Gp[pick]); bg_p.extend([res["page_id"]] * k)
    X_bg_extra = np.concatenate(bg_x, axis=0) if bg_x else np.zeros((0, 1, 40, 40), np.uint8)
    G_bg_extra = np.concatenate(bg_g, axis=0) if bg_g else np.zeros((0, 6), np.float32)
    print(f"  [{time.time()-t0:.1f}s] extracted extra bg (sum + cauchy_v01): {len(X_bg_extra)} glyphs", flush=True)

    # 3. Multi-publisher hard-negative mining (p_v1 >= 0.20)
    hn_x, hn_g, hn_p, hn_src, hn_prob = [], [], [], [], []
    all_img_hn = en_hn_jobs + de_hn_jobs + fr_hn_jobs
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for i, res in enumerate(ex.map(_extract_ccs_1ch_img, all_img_hn, chunksize=4), 1):
            pid, stag, Xp, Gp = res["page_id"], res["src"], res["X"], res["G"]
            if len(Xp) > 0:
                pr = T.ensemble_predict(m_v1, Xp, Gp, device="cpu")
                p0 = pr[:, 0]
                bad = np.flatnonzero(p0 >= 0.20)
                if len(bad):
                    hn_x.append(Xp[bad]); hn_g.append(Gp[bad])
                    hn_p.extend([pid] * len(bad))
                    hn_src.extend([stag] * len(bad))
                    hn_prob.extend(p0[bad].tolist())
            if i % 50 == 0 or i == len(all_img_hn):
                print(f"  [{time.time()-t0:.1f}s] mined HN img pages {i}/{len(all_img_hn)} ({sum(len(a) for a in hn_x)} HNs)", flush=True)
        for i, res in enumerate(ex.map(_extract_ccs_1ch_cauchy, cauchy_hn_jobs, chunksize=4), 1):
            pid, stag, Xp, Gp = res["page_id"], res["src"], res["X"], res["G"]
            if len(Xp) > 0:
                pr = T.ensemble_predict(m_v1, Xp, Gp, device="cpu")
                p0 = pr[:, 0]
                bad = np.flatnonzero(p0 >= 0.25)
                if len(bad):
                    hn_x.append(Xp[bad]); hn_g.append(Gp[bad])
                    hn_p.extend([pid] * len(bad))
                    hn_src.extend([stag] * len(bad))
                    hn_prob.extend(p0[bad].tolist())
            if i % 40 == 0 or i == len(cauchy_hn_jobs):
                print(f"  [{time.time()-t0:.1f}s] mined HN cauchy {i}/{len(cauchy_hn_jobs)} ({sum(len(a) for a in hn_x)} total HNs)", flush=True)

    X_hn = np.concatenate(hn_x, axis=0) if hn_x else np.zeros((0, 1, 40, 40), np.uint8)
    G_hn = np.concatenate(hn_g, axis=0) if hn_g else np.zeros((0, 6), np.float32)
    P_hn = np.array(hn_p, dtype=object)
    S_hn = np.array(hn_src, dtype=object)
    V_hn = np.array(hn_prob, dtype=np.float32)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        X_pos_m=X_pos_m, G_pos_m=G_pos_m, P_pos_m=np.array(pos_p, dtype=object), V_pos_m=np.array(pos_sc, dtype=np.float32),
        X_bg_extra=X_bg_extra, G_bg_extra=G_bg_extra, P_bg_extra=np.array(bg_p, dtype=object),
        X_hn=X_hn, G_hn=G_hn, P_hn=P_hn, S_hn=S_hn, V_hn=V_hn,
    )
    print(f"[{time.time()-t0:.1f}s] Saved mining cache -> {cache_path}", flush=True)

    # Breakdown by bucket & render mandatory visual audit sheets
    by_b = collections.Counter()
    by_b90 = collections.Counter()
    for s, v in zip(hn_src, hn_prob):
        b = s.split("_")[0] if not s.startswith("fr_cauchy") else "cauchy"
        by_b[b] += 1
        if v >= 0.90:
            by_b90[b] += 1
    print("Hard-negative counts by bucket:", dict(by_b), "| p>=0.90:", dict(by_b90), flush=True)

    # Render EN top-96 (with exact page numbers so ANY unlabeled \mathfrak{n} page can be excluded!)
    en_idx = [i for i, s in enumerate(hn_src) if s == "en_Cayley_V1"]
    en_idx.sort(key=lambda i: -hn_prob[i])
    en_vis = [(X_hn[i], f"{hn_p[i].replace('en_C1_', '')} {hn_prob[i]:.2f}") for i in en_idx[:96]]
    _render_labeled_grid(en_vis, sheet_dir / "fraktur_v2_hn_en_top96.png", cols=12)

    # Also render EN hits #97-192 in case >96 tiles have p>=0.85
    if len(en_idx) > 96:
        en_vis2 = [(X_hn[i], f"{hn_p[i].replace('en_C1_', '')} {hn_prob[i]:.2f}") for i in en_idx[96:192]]
        _render_labeled_grid(en_vis2, sheet_dir / "fraktur_v2_hn_en_next96.png", cols=12)

    de_idx = [i for i, s in enumerate(hn_src) if s.startswith("de_")]
    de_idx.sort(key=lambda i: -hn_prob[i])
    de_vis = [(X_hn[i], f"{hn_src[i][3:6]}:{hn_p[i][-4:]} {hn_prob[i]:.2f}") for i in de_idx[:96]]
    _render_labeled_grid(de_vis, sheet_dir / "fraktur_v2_hn_de_top96.png", cols=12)

    print(f"Rendered visual audit sheets in {sheet_dir}", flush=True)


def _mine_low_pos_cache(low_cache_path: Path, sheet_dir: Path, workers: int) -> None:
    r"""Mine gold lowercase `\mathfrak{a-z}` positives strictly from `train.json` (78 pages, zero leakage)."""
    t0 = time.time()
    train_rows = json.loads((DATA_ROOT / "train.json").read_text(encoding="utf-8"))
    tr_low_frak: dict[str, tuple[str, int]] = {}
    for r in train_rows:
        t = Path(r["tex"]).read_text(encoding="utf-8", errors="ignore")
        lows = LOW_FRAK_PAT.findall(t)
        if lows:
            tr_low_frak[r["id"]] = (r["image"], len(lows))

    v1_dir = MODELS_ROOT / "fraktur_vs_roman_v1"
    m_v1, _ = T.load_ensemble(v1_dir, device="cpu")
    jobs = [(pid, "pos_low", img, 0.62, 2.1) for pid, (img, _) in sorted(tr_low_frak.items())]
    print(f"[{time.time()-t0:.1f}s] Mining gold lowercase \\mathfrak from {len(jobs)} train.json pages...", flush=True)
    lx, lg, lp, lsc = [], [], [], []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for i, res in enumerate(ex.map(_extract_ccs_1ch_img, jobs, chunksize=4), 1):
            pid, Xp, Gp = res["page_id"], res["X"], res["G"]
            if len(Xp) == 0:
                continue
            pr = T.ensemble_predict(m_v1, Xp, Gp, device="cpu")
            ps = pr[:, 0]
            # Require high v1 confidence (>=0.88) AND exclude tall wide caps already covered by cap mining if >cap
            good = np.flatnonzero(ps >= 0.88)
            if len(good) == 0:
                continue
            cap = tr_low_frak[pid][1]
            if len(good) > cap:
                good = good[np.argsort(-ps[good])[:cap]]
            lx.append(Xp[good]); lg.append(Gp[good])
            lp.extend([pid] * len(good)); lsc.extend(ps[good].tolist())
            if i % 25 == 0 or i == len(jobs):
                print(f"  [{time.time()-t0:.1f}s] mined low_frak {i}/{len(jobs)} ({sum(len(a) for a in lx)} glyphs)", flush=True)

    X_low = np.concatenate(lx, axis=0) if lx else np.zeros((0, 1, 40, 40), np.uint8)
    G_low = np.concatenate(lg, axis=0) if lg else np.zeros((0, 6), np.float32)
    np.savez_compressed(
        low_cache_path,
        X_pos_low=X_low, G_pos_low=G_low,
        P_pos_low=np.array(lp, dtype=object), V_pos_low=np.array(lsc, dtype=np.float32),
    )
    print(f"[{time.time()-t0:.1f}s] Saved {len(X_low)} mined lowercase \\mathfrak glyphs -> {low_cache_path}", flush=True)
    if len(X_low):
        ord_i = np.argsort(-np.array(lsc))
        vis = [(X_low[i], f"{lp[i][-6:]} {lsc[i]:.2f}") for i in ord_i[:96]]
        _render_labeled_grid(vis, sheet_dir / "fraktur_v2_pos_low_top96.png", cols=12)
        # Also render lowest-confidence 96 (near 0.88) to verify tail purity!
        vis_tail = [(X_low[i], f"{lp[i][-6:]} {lsc[i]:.2f}") for i in ord_i[-min(96, len(ord_i)):]]
        _render_labeled_grid(vis_tail, sheet_dir / "fraktur_v2_pos_low_tail96.png", cols=12)


def _stratified_cap(indices: np.ndarray, probs: np.ndarray, cap: int, rng: np.random.Generator) -> np.ndarray:
    """Keep ALL high-confidence false alarms (p>=0.85, up to 65% of cap) + medium HNs >=0.55."""
    if len(indices) == 0:
        return indices
    hi = indices[probs[indices] >= 0.85]
    med = indices[(probs[indices] >= 0.55) & (probs[indices] < 0.85)]
    if len(hi) + len(med) <= cap:
        return np.concatenate([hi, med])
    hi_cap = min(len(hi), int(round(0.75 * cap)))
    if len(hi) > hi_cap:
        hi = hi[np.argsort(-probs[hi])[:hi_cap]]
    rem = cap - len(hi)
    if len(med) > rem:
        med = rng.choice(med, rem, replace=False)
    return np.concatenate([hi, med])


def _train_from_cache(cache_path: Path, low_cache_path: Path, exclude_pids: set[str]) -> None:
    t0 = time.time()
    train_rows = json.loads((DATA_ROOT / "train.json").read_text(encoding="utf-8"))
    val_rows = json.loads((DATA_ROOT / "val.json").read_text(encoding="utf-8"))
    w1_tr = np.load(CACHE_DIR / "train_1696p.npz", allow_pickle=True)
    w1_va = np.load(CACHE_DIR / "val_77p.npz", allow_pickle=True)
    w2_tr = np.load(CACHE_DIR / "wave2_frac_caps_train.npz", allow_pickle=True)
    w2_va = np.load(CACHE_DIR / "wave2_frac_caps_val.npz", allow_pickle=True)
    zbg = np.load(CACHE_DIR / "wave2_bg_and_cauchy_fracs.npz", allow_pickle=True)
    mc = np.load(cache_path, allow_pickle=True)

    tr_any_frak = {
        r["id"] for r in train_rows
        if ANY_FRAK_PAT.search(Path(r["tex"]).read_text(encoding="utf-8", errors="ignore"))
    }
    va_any_frak = {
        r["id"] for r in val_rows
        if ANY_FRAK_PAT.search(Path(r["tex"]).read_text(encoding="utf-8", errors="ignore"))
    }
    rng = np.random.default_rng(777)

    # 1. Positives: gold Fraktur CAPITALS + gold lowercase Fraktur (from 78 train.json pages)
    fr_m = (w1_tr["labels"] == "math:\\mathfrak") & (w1_tr["G"][:, 1] >= 0.80)
    X_pos_l = [norm_1ch_batch(w1_tr["X"][fr_m, 0:1]), mc["X_pos_m"]]
    G_pos_l = [w1_tr["G"][fr_m], mc["G_pos_m"]]
    P_pos_l = [str(p) for p in w1_tr["page_ids"][fr_m]] + [str(p) for p in mc["P_pos_m"]]
    n_low = 0
    if low_cache_path.exists():
        lc = np.load(low_cache_path, allow_pickle=True)
        v_low = lc["V_pos_low"].astype(np.float32) if "V_pos_low" in lc.files else np.ones(len(lc["X_pos_low"]), np.float32)
        keep_low = v_low >= 0.97
        if keep_low.any():
            X_pos_l.append(lc["X_pos_low"][keep_low])
            G_pos_l.append(lc["G_pos_low"][keep_low])
            P_pos_l.extend([str(p) for p in lc["P_pos_low"][keep_low]])
            n_low = int(keep_low.sum())

    X_pos_tr = np.concatenate(X_pos_l, axis=0)
    G_pos_tr = np.concatenate(G_pos_l, axis=0)

    # 2. Base negatives (ALL clean 19c caps + body incl. heavy-inked Italian Bianchi Roman + sum + Cauchy V01 bg)
    cap_m = np.isin(w2_tr["labels"], ["cap:I", "cap:T", "cap:F", "cap:other"]) & np.array(
        [str(p) not in tr_any_frak for p in w2_tr["page_ids"]]
    )
    bg_clean = np.flatnonzero(np.array([str(p) not in tr_any_frak for p in zbg["P_bg"]]))
    bg_sel = rng.choice(bg_clean, min(2200, len(bg_clean)), replace=False)

    X_neg_l = [
        norm_1ch_batch(w2_tr["X"][cap_m, 0:1]),
        norm_1ch_batch(zbg["X_bg"][bg_sel, 0:1]),
        mc["X_bg_extra"],
    ]
    G_neg_l = [w2_tr["G"][cap_m], zbg["G_bg"][bg_sel], mc["G_bg_extra"]]
    P_neg_l = (
        [str(p) for p in w2_tr["page_ids"][cap_m]]
        + [str(zbg["P_bg"][k]) for k in bg_sel]
        + [str(p) for p in mc["P_bg_extra"]]
    )

    # 3. Surgical multi-publisher hard negatives (focused on p>=0.55 with 2x weight on p>=0.92 hard FPs
    #    like §, &, Q, C, O, 3/5/6/8, italic z, and fused letter+paren so recall on \mathcal{E} & \mathfrak{t,s,z} stays high!)
    X_hn, G_hn = mc["X_hn"], mc["G_hn"]
    P_hn = [str(p) for p in mc["P_hn"]]
    S_hn = [str(s) for s in mc["S_hn"]]
    V_hn = mc["V_hn"].astype(np.float32)

    all_excl = EXCLUDE_NEG_PIDS | exclude_pids
    valid = np.array([p not in all_excl for p in P_hn], dtype=bool)
    print(f"Excluding {len(all_excl)} audited page IDs -> dropped {int((~valid).sum())} mined HN glyphs", flush=True)

    buckets = {
        "en_cayley": (np.flatnonzero(valid & np.array([s == "en_Cayley_V1" for s in S_hn])), 750),
        "de_antiqua": (np.flatnonzero(valid & np.array([s.startswith("de_") for s in S_hn])), 750),
        "fr_cauchy_v01": (np.flatnonzero(valid & np.array([s == "fr_cauchy_v01" for s in S_hn])), 300),
        "fr_abel": (np.flatnonzero(valid & np.array([s.startswith("fr_ABEL") for s in S_hn])), 150),
    }
    for bname, (idxs, cap) in buckets.items():
        chosen = _stratified_cap(idxs, V_hn, cap, rng)
        if len(chosen):
            # Give extreme false alarms (p>=0.92: §, &, Q, C, O, bold digits, fused N)/C)/K)/T)) 2x focus
            hi92 = chosen[V_hn[chosen] >= 0.92]
            sel = np.concatenate([chosen, hi92]) if len(hi92) else chosen
            X_neg_l.append(X_hn[sel])
            G_neg_l.append(G_hn[sel])
            P_neg_l.extend([P_hn[k] for k in sel])
            print(f"  HN bucket {bname:14s}: avail={len(idxs):4d} -> unique={len(chosen):4d} (p>=0.92: {len(hi92)}, total={len(sel)})", flush=True)

    X_neg_tr = np.concatenate(X_neg_l, axis=0)
    G_neg_tr = np.concatenate(G_neg_l, axis=0)
    X_tr = np.concatenate([X_pos_tr, X_neg_tr], axis=0)
    G_tr = np.concatenate([G_pos_tr, G_neg_tr], axis=0)
    n_pos = len(X_pos_tr)
    Y_tr = np.concatenate([np.zeros(n_pos, np.int64), np.ones(len(X_neg_tr), np.int64)])
    P_tr = P_pos_l + P_neg_l
    print(f"[{time.time()-t0:.1f}s] Final train counts -> fraktur={n_pos} (seed={int(fr_m.sum())}, cap_m={len(mc['X_pos_m'])}, low_m={n_low}), not_fraktur={len(X_neg_tr)}", flush=True)

    # Identical held-out val_77p benchmark as v1 for apples-to-apples comparison
    fr_va = (w1_va["labels"] == "math:\\mathfrak") & (w1_va["G"][:, 1] >= 0.80)
    cap_va = np.isin(w2_va["labels"], ["cap:I", "cap:T", "cap:F", "cap:other"]) & np.array([str(p) not in va_any_frak for p in w2_va["page_ids"]])
    X_va = np.concatenate([norm_1ch_batch(w1_va["X"][fr_va, 0:1]), norm_1ch_batch(w2_va["X"][cap_va, 0:1]), norm_1ch_batch(zbg["X_bg_va"][:, 0:1])], axis=0)
    G_va = np.concatenate([w1_va["G"][fr_va], w2_va["G"][cap_va], zbg["G_bg_va"]], axis=0)
    Y_va = np.concatenate([np.zeros(int(fr_va.sum()), np.int64), np.ones(int(cap_va.sum()) + len(zbg["X_bg_va"]), np.int64)])

    out_dir = MODELS_ROOT / "fraktur_vs_roman_v2"
    rep = W2.run_2round_robust(
        X_tr, G_tr, Y_tr, P_tr, CLASSES,
        out_dir, X_va, G_va, Y_va,
        epochs_r1=8, epochs_r2=12, stroke_aug=True,
    )
    print("\n=== fraktur_vs_roman_v2 (CROSS-PUBLISHER MULTI-LANG HARD NEG) COMPLETE ===", flush=True)
    print(f"R2 OOF: {rep['round2_oof_acc']:.4%} | Val ({len(X_va)}): {rep['heldout_test']['ensemble_acc']:.4%} | p>=0.95: {rep['heldout_test']['selective']['p>=0.95']}", flush=True)
    print("Val per-class:", json.dumps(rep["heldout_test"]["per_class"], indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mine-only", action="store_true", help="Mine & cache multi-publisher HNs and render visual audit sheets")
    ap.add_argument("--mine-low-pos", action="store_true", help="Mine & cache gold lowercase \\mathfrak positives from train.json")
    ap.add_argument("--train-only", action="store_true", help="Train fraktur_vs_roman_v2 from cached mined HNs + positives")
    ap.add_argument("--exclude-pids", type=str, default="", help="Comma-separated page_ids to exclude from HN mining")
    ap.add_argument("--sheet-dir", type=Path, default=None, help="Directory for visual audit contact sheets")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    T.set_below_normal_priority()
    torch.set_num_threads(args.threads)
    cache_path = CACHE_DIR / "fraktur_v2_mined_cache.npz"
    low_cache_path = CACHE_DIR / "fraktur_v2_pos_low_cache.npz"
    sheet_dir = args.sheet_dir or CACHE_DIR
    excl = {s.strip() for s in args.exclude_pids.split(",") if s.strip()}

    if args.mine_only:
        _mine_and_cache(cache_path, sheet_dir, args.workers)
    elif args.mine_low_pos:
        _mine_low_pos_cache(low_cache_path, sheet_dir, args.workers)
    elif args.train_only:
        _train_from_cache(cache_path, low_cache_path, excl)
    else:
        _mine_and_cache(cache_path, sheet_dir, args.workers)
        _mine_low_pos_cache(low_cache_path, sheet_dir, args.workers)
        _train_from_cache(cache_path, low_cache_path, excl)


if __name__ == "__main__":
    main()
