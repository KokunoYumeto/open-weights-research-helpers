r"""Foundry-Adapted 1882 Gauthier-Villars Cauchy Didot `v / w / \nu / \omega / \varpi` CNN (CC0-1.0, CPU-only).

Solves the systematic VLM confusion in 1882 Gauthier-Villars Didot typography where 3B-8B local VLMs
(e.g. `dots.mocr`) misread slanted Didot italic `v` and `w` as Greek `\nu`/`\varrho` and `\omega`/`\varpi`
(e.g. Cauchy S1 V01 p0051, p0320; S1 V02 p0063, p0130, p0136) and confuse `\varpi` with `\omega`.

Architecture & Zero-Leakage Protocol:
  - **1-channel isolated ink + 6 DPI-normalized geometry ratios** (`ContextGlyphNet(in_channels=1)`):
    judges strictly from physical glyph ink (slant, ball finial, flat crossbar, V-point, width/height),
    eliminating surrounding-symbol shortcuts (`d_`, `u, _, w`, `\cos`).
  - **Training:** Strictly `Cauchy S1 V01` (`pp. 1-536`, self-supervised, zero gold labels) +
    upright `\omega` from `multiauthor_19c_v2_4lang/train.json` (zero Cauchy overlap).
  - **Strictly Unseen Test:** `Cauchy S1 V02` (`p0063` italic `w`, `p0067` upright `\omega`,
    `p0084` italic `v` + Greek `\nu` on the same line, `p0130` italic `v` + `w`!) — NEVER seen in training!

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

CAUCHY_V1_ZIP = Path(os.environ.get("CAUCHY_S1V01_JP2_ZIP", "./scans/Cauchy_S1_V01_jp2.zip"))
CAUCHY_V1_TEX = Path(os.environ.get("CAUCHY_S1V01_TEX_DIR", "./ocr/Cauchy_S1_V01/pages"))
CAUCHY_V2_ZIP = Path(os.environ.get("CAUCHY_S1V02_JP2_ZIP", "./scans/Cauchy_S1_V02_jp2.zip"))
DATA_4LANG = Path(os.environ.get("MATH_OCR_4LANG_DIR", "./data/multiauthor_19c_v2_4lang"))
CACHE_DIR = Path(os.environ.get("SPECIALIST_CNN_CACHE_DIR", "./data/specialist_cnns_v1_cache"))
OUT_AUDIT = Path(os.environ.get("AUDIT_OUT_DIR", "./audit_out"))
MODELS_ROOT = KIT_DIR.parent / "models"

CLASSES = ["didot_v", "didot_w", "didot_nu", "didot_varpi", "greek_omega", "other_glyph"]


def _load_jp2_gray(zip_path: Path, jp2_name: str) -> np.ndarray | None:
    try:
        with zipfile.ZipFile(zip_path) as zf:
            return np.asarray(Image.open(io.BytesIO(zf.read(jp2_name))).convert("L"))
    except Exception:
        return None


def _harvest_v1_seed_worker(args: tuple[int, str, str, str]) -> list[dict[str, Any]]:
    """Harvest clean zero-gold seeds of one target class from one Cauchy S1 V01 page."""
    T.set_below_normal_priority()
    pg, jp2_name, tex_path, mode = args
    gray = _load_jp2_gray(CAUCHY_V1_ZIP, jp2_name)
    if gray is None:
        return []
    tex = Path(tex_path).read_text(encoding="utf-8", errors="ignore")
    H, W = gray.shape
    bw = E.binarize_page(gray)
    lines = E.run_tesseract_tsv(gray, lang="eng")
    if not lines:
        return []
    med_h = E.estimate_med_h(bw, lines)
    pid = f"cauchy_v1_p{pg:04d}"
    out: list[dict[str, Any]] = []

    if mode == "other_glyph":
        # Harvest BOTH diverse page CCs AND explicit hard negatives: Roman prose 'v',
        # plus math symbols (\pi, \sqrt, \alpha, V, W) from math lines on clean non-target pages!
        num, lab, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
        line_ys = [(ln["y0"], ln["y1"]) for ln in lines]
        cands = []
        for i in range(1, num):
            x, y, w1, h1, ar = [int(v) for v in st[i]]
            if y < int(0.09 * H) or (y + h1) > int(0.92 * H):
                continue
            if ar < 25 or not (0.42 * med_h <= h1 <= 1.65 * med_h) or not (0.16 * med_h <= w1 <= 1.65 * med_h):
                continue
            cands.append((i, x, y, w1, h1))
        rng = random.Random(pg * 131 + 7)
        if len(cands) > 40:
            cands = rng.sample(cands, 40)
        for i, x, y, w1, h1 in cands:
            yc = y + 0.5 * h1
            ly0, ly1 = y, y + h1
            for a, b in line_ys:
                if a - med_h <= yc <= b + med_h:
                    ly0, ly1 = a, b
                    break
            mask = (lab[y : y + h1, x : x + w1] == i).astype(np.uint8) * 255
            p2, g6 = E.make_2ch_patch(gray, {"x": x, "y": y, "w": w1, "h": h1, "mask": mask}, med_h, ly0, ly1)
            out.append({"page_id": pid, "label": "other_glyph", "patch": p2, "geo": g6})

        # Explicitly mine Roman upright prose 'v' + uppercase 'V'/'W' + math '\pi' & '\sqrt' as hard negatives!
        roman_v_words = {"valeurs", "valeur", "avec", "voir", "vitesse", "vitesses", "mouvement", "suivante", "suivantes", "trouve", "devient", "avoir", "savoir", "pouvoir", "nouvelle", "diverses", "variable", "variables", "relatives"}
        for ln in lines:
            ly0, ly1 = ln["y0"], ln["y1"]
            if ly0 < int(0.08 * H) or ly1 > int(0.92 * H):
                continue
            for w in ln["words"]:
                raw = w["text"].strip()
                clean_a = re.sub(r"[^a-z]", "", E.strip_accents(raw).lower())
                x0, x1 = max(0, w["x0"] - 3), min(W, w["x1"] + 3)
                y0, y1 = max(0, w["y0"] - int(0.35 * med_h)), min(H, w["y1"] + int(0.30 * med_h))
                if clean_a in roman_v_words and len(clean_a) == len(raw.strip(",.;:()")):
                    ccs = [c for c in E.merge_vertical_components(bw[y0:y1, x0:x1], x0, y0, med_h) if c["h"] >= 0.45 * med_h and c["w"] >= 0.14 * med_h]
                    if len(ccs) == len(clean_a):
                        for ch, cc in zip(clean_a, ccs):
                            if ch == "v":
                                p2, g6 = E.make_2ch_patch(gray, cc, med_h, ly0, ly1)
                                out.append({"page_id": pid, "label": "other_glyph", "patch": p2, "geo": g6})
                elif raw.strip(",.;:()") in ("V", "W", "2n", "2π", "π", "n"):
                    ccs = [c for c in E.merge_vertical_components(bw[y0:y1, x0:x1], x0, y0, med_h) if 0.50 * med_h <= c["h"] <= 1.45 * med_h and 0.30 * med_h <= c["w"] <= 1.45 * med_h]
                    for cc in ccs:
                        p2, g6 = E.make_2ch_patch(gray, cc, med_h, ly0, ly1)
                        out.append({"page_id": pid, "label": "other_glyph", "patch": p2, "geo": g6})
        return out

    # Word/token anchored seed extraction (19th-c French prose has no 'w', so math 'w' vs '\varpi' is unambiguous!)
    italic_v_words: set[str] = set()
    if mode == "didot_v":
        for m in re.finditer(r"\\(?:emph|textit)\{([^{}]+)\}", tex):
            for wm in re.finditer(r"\b([A-Za-zÀ-ÖØ-öø-ÿ]{4,})\b", m.group(1)):
                if "v" in wm.group(1).lower():
                    italic_v_words.add(E.strip_accents(wm.group(1)).lower())

    for ln in lines:
        ly0, ly1 = ln["y0"], ln["y1"]
        if ly0 < int(0.08 * H) or ly1 > int(0.93 * H):
            continue
        for w in ln["words"]:
            raw = w["text"].strip()
            if not raw:
                continue
            x0, x1 = max(0, w["x0"] - 3), min(W, w["x1"] + 3)
            y0, y1 = max(0, w["y0"] - int(0.35 * med_h)), min(H, w["y1"] + int(0.30 * med_h))

            if mode == "didot_v":
                # (a) Italic French prose word containing 'v'
                clean_a = re.sub(r"[^a-z]", "", E.strip_accents(raw).lower())
                if clean_a in italic_v_words and len(clean_a) == len(raw.strip(",.;:()")):
                    ccs = [c for c in E.merge_vertical_components(bw[y0:y1, x0:x1], x0, y0, med_h) if c["h"] >= 0.45 * med_h and c["w"] >= 0.14 * med_h]
                    if len(ccs) == len(clean_a):
                        for ch, cc in zip(clean_a, ccs):
                            if ch == "v" and 0.45 * med_h <= cc["h"] <= 1.15 * med_h and 0.40 * med_h <= cc["w"] <= 1.10 * med_h:
                                p2, g6 = E.make_2ch_patch(gray, cc, med_h, ly0, ly1)
                                out.append({"page_id": pid, "label": "didot_v", "patch": p2, "geo": g6})
                # (b) Standalone math 'v' token (on pages with 0 \nu and 0 \upsilon!)
                tok = raw.strip(",.;:()[]")
                if tok in ("v", "v0", "vo", "v'", "v1", "v2"):
                    ccs = [c for c in E.merge_vertical_components(bw[y0:y1, x0:x1], x0, y0, med_h)
                           if 0.50 * med_h <= c["h"] <= 1.10 * med_h and 0.40 * med_h <= c["w"] <= 1.00 * med_h]
                    if ccs:
                        p2, g6 = E.make_2ch_patch(gray, ccs[0], med_h, ly0, ly1)
                        out.append({"page_id": pid, "label": "didot_v", "patch": p2, "geo": g6})

            elif mode == "didot_w":
                tok = raw.strip(",.;:()[]")
                if tok in ("w", "w0", "wo", "w'", "w\"", "w1", "w2"):
                    # Keep ONLY wide italic w CCs (w/h >= 1.10) to reject u/x/\partial and split half-w!
                    ccs = [c for c in E.merge_vertical_components(bw[y0:y1, x0:x1], x0, y0, med_h)
                           if 0.55 * med_h <= c["h"] <= 0.95 * med_h and 0.92 * med_h <= c["w"] <= 1.50 * med_h and (c["w"] / max(1.0, float(c["h"]))) >= 1.15]
                    if ccs:
                        p2, g6 = E.make_2ch_patch(gray, ccs[0], med_h, ly0, ly1)
                        out.append({"page_id": pid, "label": "didot_w", "patch": p2, "geo": g6})

            elif mode == "didot_varpi":
                # On \varpi-only pages (0 w, 0 \omega), Tesseract reads \varpi as 'w' inside F(w), dw, (w), w
                if "w" in raw.lower() and len(raw) <= 7:
                    ccs = [c for c in E.merge_vertical_components(bw[y0:y1, x0:x1], x0, y0, med_h)
                           if 0.45 * med_h <= c["h"] <= 1.05 * med_h and 0.65 * med_h <= c["w"] <= 1.35 * med_h]
                    # Pick CCs whose width/height ratio looks wide/squat like \varpi (w/h >= 0.95)
                    for cc in ccs:
                        if cc["w"] / max(1.0, float(cc["h"])) >= 0.92:
                            p2, g6 = E.make_2ch_patch(gray, cc, med_h, ly0, ly1)
                            out.append({"page_id": pid, "label": "didot_varpi", "patch": p2, "geo": g6})

            elif mode == "didot_nu":
                # On \nu-only pages (0 v, 0 w), Tesseract reads (\mu\nu)->(uv), d\mu d\nu->dudv, sin\nu->sinv, \nu->v
                tok = raw.strip(",.;:()[]'\"")
                if tok in ("v", "uv", "pv", "dv", "dudv", "sinv", "cosv", "v2"):
                    ccs = [c for c in E.merge_vertical_components(bw[y0:y1, x0:x1], x0, y0, med_h)
                           if 0.45 * med_h <= c["h"] <= 1.05 * med_h and 0.35 * med_h <= c["w"] <= 0.90 * med_h]
                    if ccs:
                        cc = ccs[-1] if tok != "v2" else ccs[0]
                        p2, g6 = E.make_2ch_patch(gray, cc, med_h, ly0, ly1)
                        out.append({"page_id": pid, "label": "didot_nu", "patch": p2, "geo": g6})
    return out


def _extract_v1_xheight_ccs(args: tuple[int, str]) -> dict[str, Any]:
    T.set_below_normal_priority()
    pg, jp2_name = args
    gray = _load_jp2_gray(CAUCHY_V1_ZIP, jp2_name)
    if gray is None:
        return {"page": pg, "X": np.zeros((0, 2, 40, 40), np.uint8), "G": np.zeros((0, 6), np.float32)}
    H, W = gray.shape
    bw = E.binarize_page(gray)
    lines = E.run_tesseract_tsv(gray, lang="eng")
    if not lines:
        return {"page": pg, "X": np.zeros((0, 2, 40, 40), np.uint8), "G": np.zeros((0, 6), np.float32)}
    med_h = E.estimate_med_h(bw, lines)
    num, lab, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    line_ys = [(ln["y0"], ln["y1"]) for ln in lines]
    xs, gs = [], []
    for i in range(1, num):
        x, y, w1, h1, ar = [int(v) for v in st[i]]
        if y < int(0.08 * H) or (y + h1) > int(0.93 * H):
            continue
        if ar < 25 or not (0.45 * med_h <= h1 <= 1.20 * med_h) or not (0.30 * med_h <= w1 <= 1.55 * med_h):
            continue
        yc = y + 0.5 * h1
        ly0, ly1 = y, y + h1
        for a, b in line_ys:
            if a - med_h <= yc <= b + med_h:
                ly0, ly1 = a, b
                break
        mask = (lab[y : y + h1, x : x + w1] == i).astype(np.uint8) * 255
        p2, g6 = E.make_2ch_patch(gray, {"x": x, "y": y, "w": w1, "h": h1, "mask": mask}, med_h, ly0, ly1)
        xs.append(p2); gs.append(g6)
    if not xs:
        return {"page": pg, "X": np.zeros((0, 2, 40, 40), np.uint8), "G": np.zeros((0, 6), np.float32)}
    return {"page": pg, "X": np.stack(xs, axis=0), "G": np.stack(gs, axis=0)}


def _train_fold_1ch(X_tr, G_tr, y_tr, X_va, G_va, n_cls: int, seed: int, epochs: int = 10, bs: int = 128):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    net = ContextGlyphNet(n_classes=n_cls, in_channels=1, n_geo=G_tr.shape[1])
    cw = T.compute_class_weights(y_tr, n_cls, power=0.5)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.02)
    steps = max(1, (len(X_tr) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=4e-3, total_steps=steps * epochs + 1)
    rng = np.random.default_rng(seed + 999)
    n = len(X_tr)
    for _ in range(epochs):
        net.train()
        perm = rng.permutation(n)
        for k in range(0, n, bs):
            idx = perm[k : k + bs]
            if len(idx) < 4:
                continue
            xb = torch.from_numpy(X_tr[idx]).float().div_(255.0)
            sx, sy = int(rng.integers(-2, 3)), int(rng.integers(-2, 3))
            if sx != 0 or sy != 0:
                xb = torch.roll(xb, shifts=(sx, sy), dims=(2, 3))
            # Mild stroke-weight + contrast jitter for cross-volume / scan-exposure invariance
            xb = torch.clamp(xb * float(rng.uniform(0.70, 1.30)), 0.0, 1.0)
            r = float(rng.random())
            if r < 0.25:
                xb = 0.60 * xb + 0.40 * F.max_pool2d(xb, 3, 1, 1)
            elif r < 0.50:
                xb = 0.65 * xb + 0.35 * (-F.max_pool2d(-xb, 3, 1, 1))
            gb = torch.from_numpy(G_tr[idx]).float()
            yb = torch.from_numpy(y_tr[idx]).long()
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(xb, gb), yb, weight=cw, label_smoothing=0.02)
            loss.backward()
            opt.step()
            sched.step()
    return net, T._predict_probs(net, X_va, G_va, device="cpu")


def _mine_v1_target(
    pages_counts: list[tuple[int, str, int]],
    seed_models: list,
    cls_idx: int,
    p_thresh: float = 0.85,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    jobs = [(pg, jp2) for pg, jp2, _ in pages_counts]
    cap_map = {pg: cnt for pg, _, cnt in pages_counts}
    out_x, out_g, out_p = [], [], []
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_extract_v1_xheight_ccs, jobs, chunksize=4):
            pg, Xp, Gp = res["page"], res["X"], res["G"]
            if len(Xp) == 0:
                continue
            pid = f"cauchy_v1_p{pg:04d}"
            # Strict page-disjoint OOF fold!
            m = seed_models[T.page_fold(pid, 3)]
            probs = T._predict_probs(m, Xp[:, 0:1], Gp, device="cpu")
            ps = probs[:, cls_idx]
            good = np.flatnonzero(ps >= p_thresh)
            if len(good) == 0:
                continue
            cap = cap_map[pg]
            if len(good) > cap:
                good = good[np.argsort(-ps[good])[:cap]]
            out_x.append(Xp[good]); out_g.append(Gp[good]); out_p.extend([pid] * len(good))
    if not out_x:
        return np.zeros((0, 2, 40, 40), np.uint8), np.zeros((0, 6), np.float32), []
    return np.concatenate(out_x, axis=0), np.concatenate(out_g, axis=0), out_p


def _run_unseen_v2_live_audit(models: list, out_dir: Path) -> dict[str, Any]:
    """Strictly unseen Cauchy S1 V02 4-page visual audit (p0063 w, p0067 omega, p0084 v+nu, p0130 v+w)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if not CAUCHY_V2_ZIP.exists():
        return {}
    targets = [
        ("V02_p0063_italic_w", 63, 0.14, 0.42, "Scan has italic w (dots.mocr misread as omega!)"),
        ("V02_p0067_real_omega", 67, 0.22, 0.56, "Scan has upright Greek omega"),
        ("V02_p0084_v_and_nu", 84, 0.24, 0.62, "Scan has BOTH italic v (y-v) AND Greek nu (d nu)"),
        ("V02_p0130_italic_vw", 130, 0.35, 0.64, "Scan has italic v & w (dots.mocr misread as nu & omega!)"),
    ]
    report = {}
    vis_rows = []
    with zipfile.ZipFile(CAUCHY_V2_ZIP) as zf:
        jp2s = sorted(n for n in zf.namelist() if n.lower().endswith(".jp2"))
        for name, pg, y0f, y1f, note in targets:
            gray = np.asarray(Image.open(io.BytesIO(zf.read(jp2s[pg - 1]))).convert("L"))
            H, W = gray.shape
            bw = E.binarize_page(gray)
            lines = E.run_tesseract_tsv(gray, lang="eng")
            med_h = E.estimate_med_h(bw, lines)
            num, lab, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
            line_ys = [(ln["y0"], ln["y1"]) for ln in lines]
            xs, gs, boxes = [], [], []
            for i in range(1, num):
                x, y, w1, h1, ar = [int(v) for v in st[i]]
                if y < int(y0f * H) or (y + h1) > int(y1f * H):
                    continue
                if ar < 25 or not (0.45 * med_h <= h1 <= 1.20 * med_h) or not (0.30 * med_h <= w1 <= 1.55 * med_h):
                    continue
                yc = y + 0.5 * h1
                ly0, ly1 = y, y + h1
                for a, b in line_ys:
                    if a - med_h <= yc <= b + med_h:
                        ly0, ly1 = a, b
                        break
                mask = (lab[y : y + h1, x : x + w1] == i).astype(np.uint8) * 255
                p2, g6 = E.make_2ch_patch(gray, {"x": x, "y": y, "w": w1, "h": h1, "mask": mask}, med_h, ly0, ly1)
                xs.append(p2); gs.append(g6); boxes.append([x, y, w1, h1])
            pr = T.ensemble_predict(models, np.stack([p[0:1] for p in xs]), np.stack(gs), device="cpu")
            cnt_hi = {k: 0 for k in CLASSES}
            hits = []
            for i in range(len(xs)):
                ci = int(pr[i].argmax())
                pred = CLASSES[ci]
                p_top = float(pr[i, ci])
                if pred == "other_glyph":
                    cnt_hi[pred] += 1
                elif p_top >= 0.80:
                    cnt_hi[pred] += 1
                    hits.append((p_top, pred, boxes[i], xs[i]))
            hits.sort(key=lambda z: -z[0])
            report[name] = {"counts_p80": cnt_hi, "n_ccs": len(xs), "top_hits": [{"pred": h[1], "p": round(h[0], 4), "box": h[2]} for h in hits[:12]]}
            for p_top, pred, box, p2 in hits[:8]:
                strip = np.full((52, 760), 245, dtype=np.uint8)
                strip[6:46, 8:48] = 255 - p2[0]
                strip[6:46, 54:94] = 255 - p2[1]
                cv2.rectangle(strip, (7, 5), (48, 46), 160, 1)
                cv2.rectangle(strip, (53, 5), (94, 46), 100, 1)
                cv2.putText(strip, f"[{name}] pred={pred} p={p_top:.4f} box={box}", (104, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.40, 0, 1, cv2.LINE_AA)
                cv2.putText(strip, note, (104, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.36, 45, 1, cv2.LINE_AA)
                vis_rows.append(strip)
    if vis_rows:
        cv2.imwrite(str(out_dir / "cauchy_vw_v2_live_audit.png"), np.vstack(vis_rows))
    return report


def main() -> None:
    T.set_below_normal_priority()
    torch.set_num_threads(8)
    t0 = time.time()

    with zipfile.ZipFile(CAUCHY_V1_ZIP) as zf:
        jp2s = sorted(n for n in zf.namelist() if n.lower().endswith(".jp2"))

    # Classify Cauchy S1 V01 pages into clean non-overlapping seed buckets
    v_jobs, w_jobs, nu_jobs, vp_jobs, bg_jobs = [], [], [], [], []
    v_mine_pgs, w_mine_pgs, nu_mine_pgs, vp_mine_pgs = [], [], [], []
    for pg in range(1, len(jp2s) + 1):
        tp = CAUCHY_V1_TEX / f"p{pg:04d}.tex"
        if not tp.exists():
            continue
        t = tp.read_text(encoding="utf-8", errors="ignore")
        mb = " ".join(re.findall(r"\\\(.*?\\\)|\\\[.*?\\\]", t, flags=re.S))
        mb_c = re.sub(r"\\[A-Za-z]+", " ", mb)
        mv = len(re.findall(r"(?<![A-Za-z])v(?![A-Za-z])", mb_c))
        mw = len(re.findall(r"(?<![A-Za-z])w(?![A-Za-z])", mb_c))
        it_v = sum(m.group(1).lower().count("v") for m in re.finditer(r"\\(?:emph|textit)\{([^{}]+)\}", t))
        cn = len(re.findall(r"\\nu\b", t))
        co = len(re.findall(r"\\omega\b", t))
        cp = len(re.findall(r"\\varpi\b", t))
        cu = len(re.findall(r"\\upsilon\b", t))

        if (mv >= 2 or it_v >= 2) and cn == 0 and cu == 0:
            v_jobs.append((pg, jp2s[pg - 1], str(tp), "didot_v"))
            if mv >= 2:
                v_mine_pgs.append((pg, jp2s[pg - 1], mv + it_v))
        if mw >= 2 and co == 0 and cp == 0:
            w_jobs.append((pg, jp2s[pg - 1], str(tp), "didot_w"))
            w_mine_pgs.append((pg, jp2s[pg - 1], mw))
        elif (cn >= 2 and co >= 2 and re.search(r"(?<![A-Za-z\\])u(?![A-Za-z])", mb_c)) or (mw >= 1 and co >= 1):
            # Also include fluid-velocity (u, v, w) pages where dots.mocr misread w as \omega for OOF w-mining!
            w_mine_pgs.append((pg, jp2s[pg - 1], max(4, mw + co)))
            v_mine_pgs.append((pg, jp2s[pg - 1], max(4, mv + cn)))
        if cp >= 4 and co == 0 and mw == 0:
            vp_jobs.append((pg, jp2s[pg - 1], str(tp), "didot_varpi"))
            vp_mine_pgs.append((pg, jp2s[pg - 1], cp))
        if cn >= 8 and mv == 0 and mw == 0 and co == 0:
            nu_jobs.append((pg, jp2s[pg - 1], str(tp), "didot_nu"))
            nu_mine_pgs.append((pg, jp2s[pg - 1], cn))
        if mv == 0 and mw == 0 and cn == 0 and co == 0 and cp == 0 and cu == 0 and it_v == 0:
            bg_jobs.append((pg, jp2s[pg - 1], str(tp), "other_glyph"))

    rng0 = random.Random(42)
    # Prioritize background pages that contain \pi or \sqrt or V/W as hard negatives!
    bg_hard = [j for j in bg_jobs if any(tok in Path(j[2]).read_text(encoding="utf-8", errors="ignore") for tok in (r"\pi", r"\sqrt", r"\alpha"))]
    bg_rest = [j for j in bg_jobs if j not in bg_hard]
    bg_jobs = bg_hard[:80] + (rng0.sample(bg_rest, min(40, len(bg_rest))) if bg_rest else [])
    print(f"V1 seed pages: v={len(v_jobs)}, w={len(w_jobs)} (w_mine={len(w_mine_pgs)}), nu={len(nu_jobs)}, varpi={len(vp_jobs)}, bg={len(bg_jobs)} (hard_math_bg={len(bg_hard[:80])})", flush=True)

    seed_cache = CACHE_DIR / "cauchy_didot_vw_v2_seeds.npz"
    if seed_cache.exists():
        zs = np.load(seed_cache, allow_pickle=True)
        Xs, Gs, Ls, Ps = zs["X"], zs["G"], zs["L"], [str(p) for p in zs["P"]]
    else:
        all_jobs = v_jobs + w_jobs + nu_jobs + vp_jobs + bg_jobs
        samples = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
            for res in ex.map(_harvest_v1_seed_worker, all_jobs, chunksize=4):
                samples.extend(res)
        Xs = np.stack([s["patch"] for s in samples], axis=0)
        Gs = np.stack([s["geo"] for s in samples], axis=0)
        Ls = np.array([s["label"] for s in samples], dtype=object)
        Ps = [s["page_id"] for s in samples]
        np.savez_compressed(seed_cache, X=Xs, G=Gs, L=Ls, P=np.array(Ps, dtype=object))
    print(f"[{time.time()-t0:.1f}s] Seed counts: {collections.Counter(Ls)}", flush=True)

    # Also grab upright Greek \omega from multiauthor_19c (zero Cauchy overlap; filter out wide flat-bar \varpi!)
    w1_tr = np.load(CACHE_DIR / "train_1696p.npz", allow_pickle=True)
    # Use Wave 2 greek_omega_nu_v2 to mine clean upright \omega from non-varpi pages in multiauthor_19c OR reuse w1_tr + train_rows
    m_gr2, _ = T.load_ensemble(MODELS_ROOT / "greek_omega_nu_v2", device="cpu")
    # Harvest ~500 upright \omega directly from multiauthor_19c train pages with \omega and NO \varpi
    train_rows = json.loads((DATA_4LANG / "train.json").read_text(encoding="utf-8"))
    om_seed_idx = np.flatnonzero(w1_tr["labels"] == "math:\\omega")
    X_om_l, G_om_l, P_om_l = [w1_tr["X"][om_seed_idx]], [w1_tr["G"][om_seed_idx]], [str(p) for p in w1_tr["page_ids"][om_seed_idx]]
    # Add clean upright \omega via Wave 2 _mine_symbol_from_gold_pages (strictly excluding pages with \varpi!)
    import train_wave2_clean as W2
    no_varpi_rows = [r for r in train_rows if r"\varpi" not in Path(r["tex"]).read_text(encoding="utf-8", errors="ignore")]
    Xo_m, Go_m, Po_m = W2._mine_symbol_from_gold_pages(no_varpi_rows, r"\\omega\b", m_gr2, 3, 0.45, 1.20, 0.96, False, 100, 6)
    if len(Xo_m):
        X_om_l.append(Xo_m); G_om_l.append(Go_m); P_om_l.extend(Po_m)
    X_om = np.concatenate(X_om_l, axis=0)
    G_om = np.concatenate(G_om_l, axis=0)
    P_om = P_om_l
    print(f"[{time.time()-t0:.1f}s] Upright Greek \\omega pool (non-Cauchy): {len(X_om)}", flush=True)

    # Save visual seed sheet for 1:1 inspection!
    X_vis_s = np.concatenate([Xs, X_om], axis=0)
    L_vis_s = np.concatenate([Ls, np.array(["greek_omega"] * len(X_om), dtype=object)])
    H2.save_sheet(X_vis_s, L_vis_s, CLASSES[:5], CACHE_DIR / "cauchy_vw_seeds_sheet.png", cols=15)

    # Train 3-fold 1-ch seed ensemble on Cauchy V1 seeds + upright \omega
    lbl2i = {c: i for i, c in enumerate(CLASSES)}
    X_s_all = np.concatenate([Xs, X_om], axis=0)
    G_s_all = np.concatenate([Gs, G_om], axis=0)
    Y_s_all = np.array([lbl2i[str(l)] for l in L_vis_s], dtype=np.int64)
    P_s_all = Ps + P_om
    fs = np.array([T.page_fold(p, 3) for p in P_s_all], dtype=np.int64)
    seed_models = [_train_fold_1ch(X_s_all[fs != f, 0:1], G_s_all[fs != f], Y_s_all[fs != f], X_s_all[fs == f, 0:1], G_s_all[fs == f], len(CLASSES), seed=600 + f, epochs=8)[0] for f in range(3)]

    # Strict OOF mining on Cauchy S1 V01 to expand didot_v, didot_w, didot_nu, didot_varpi!
    # Lower w mining threshold (0.65) since w starts with ~8 ultra-pure wide seeds; Round-1 self-clean drops any noise.
    Xv_m, Gv_m, Pv_m = _mine_v1_target(v_mine_pgs[:70], seed_models, 0, p_thresh=0.80)
    Xw_m, Gw_m, Pw_m = _mine_v1_target(w_mine_pgs[:60], seed_models, 1, p_thresh=0.60)
    Xn_m, Gn_m, Pn_m = _mine_v1_target(nu_mine_pgs[:60], seed_models, 2, p_thresh=0.88)
    Xp_m, Gp_m, Pp_m = _mine_v1_target(vp_mine_pgs[:60], seed_models, 3, p_thresh=0.88)
    print(f"[{time.time()-t0:.1f}s] OOF-mined V1: v={len(Xv_m)}, w={len(Xw_m)}, nu={len(Xn_m)}, varpi={len(Xp_m)}", flush=True)

    Xm_vis = np.concatenate([x for x in (Xv_m, Xw_m, Xn_m, Xp_m) if len(x)], axis=0)
    Lm_vis = np.array(["didot_v"] * len(Xv_m) + ["didot_w"] * len(Xw_m) + ["didot_nu"] * len(Xn_m) + ["didot_varpi"] * len(Xp_m), dtype=object)
    H2.save_sheet(Xm_vis, Lm_vis, CLASSES[:4], CACHE_DIR / "cauchy_vw_mined_sheet.png", cols=15)

    # Combine seeds + mined crops and run Claude's 2-round self-cleaning 3-fold OOF (1-channel isolated ink!)
    X_tr = np.concatenate([X_s_all, Xm_vis], axis=0)[:, 0:1]
    G_tr = np.concatenate([G_s_all] + [g for g in (Gv_m, Gw_m, Gn_m, Gp_m) if len(g)], axis=0)
    Y_tr = np.concatenate([Y_s_all, np.array([lbl2i[str(l)] for l in Lm_vis], dtype=np.int64)], axis=0)
    P_tr = P_s_all + Pv_m + Pw_m + Pn_m + Pp_m

    out_dir = MODELS_ROOT / "cauchy_didot_vw_greek_v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "round1").mkdir(exist_ok=True)
    (out_dir / "round2").mkdir(exist_ok=True)
    folds = np.array([T.page_fold(p, 3) for p in P_tr], dtype=np.int64)

    oof_r1 = np.zeros((len(X_tr), len(CLASSES)), dtype=np.float32)
    r1_acc = []
    for f in range(3):
        tr, va = folds != f, folds == f
        net, pr = _train_fold_1ch(X_tr[tr], G_tr[tr], Y_tr[tr], X_tr[va], G_tr[va], len(CLASSES), seed=700 + f, epochs=8)
        oof_r1[va] = pr
        torch.save({"state_dict": net.state_dict(), "class_names": CLASSES, "in_channels": 1, "n_geo": int(G_tr.shape[1])}, out_dir / "round1" / f"net_{f}.pt")
        acc = float((pr.argmax(1) == Y_tr[va]).mean())
        r1_acc.append(round(acc, 5))
        print(f"  [{time.time()-t0:5.1f}s] R1 fold {f}: {acc:.4%}", flush=True)

    keep = oof_r1[np.arange(len(Y_tr)), Y_tr] >= 0.15
    Xk, Gk, yk, fk = X_tr[keep], G_tr[keep], Y_tr[keep], folds[keep]
    print(f"  [{time.time()-t0:5.1f}s] Self-clean: kept {int(keep.sum())}/{len(Y_tr)}, dropped {int((~keep).sum())}", flush=True)

    oof_r2 = np.zeros((len(Xk), len(CLASSES)), dtype=np.float32)
    r2_models, r2_acc = [], []
    for f in range(3):
        tr, va = fk != f, fk == f
        net, pr = _train_fold_1ch(Xk[tr], Gk[tr], yk[tr], Xk[va], Gk[va], len(CLASSES), seed=800 + f, epochs=12)
        oof_r2[va] = pr
        r2_models.append(net)
        torch.save({"state_dict": net.state_dict(), "class_names": CLASSES, "in_channels": 1, "n_geo": int(Gk.shape[1])}, out_dir / "round2" / f"net_{f}.pt")
        acc = float((pr.argmax(1) == yk[va]).mean())
        r2_acc.append(round(acc, 5))
        print(f"  [{time.time()-t0:5.1f}s] R2 fold {f}: {acc:.4%}", flush=True)

    preds_r2 = oof_r2.argmax(1)
    per_r2 = {}
    for ci, cname in enumerate(CLASSES):
        m = yk == ci
        tp = int(((preds_r2 == ci) & m).sum())
        fp = int(((preds_r2 == ci) & (~m)).sum())
        fn = int(((preds_r2 != ci) & m).sum())
        per_r2[cname] = {"n": int(m.sum()), "precision": round(tp / max(1, tp + fp), 4), "recall": round(tp / max(1, tp + fn), 4)}

    live_v2 = _run_unseen_v2_live_audit(r2_models, OUT_AUDIT)
    rep = {
        "class_names": CLASSES,
        "params": count_params(r2_models[0]),
        "in_channels": 1,
        "device": "cpu",
        "elapsed_sec": round(time.time() - t0, 1),
        "n_train_raw": int(len(X_tr)),
        "n_dropped_r1": int((~keep).sum()),
        "n_train_r2_clean": int(len(Xk)),
        "round1_fold_acc": r1_acc,
        "round1_oof_acc": round(float((oof_r1.argmax(1) == Y_tr).mean()), 5),
        "round2_fold_acc": r2_acc,
        "round2_oof_acc": round(float((preds_r2 == yk).mean()), 5),
        "round2_per_class": per_r2,
        "unseen_cauchy_v2_live_audit": live_v2,
    }
    (out_dir / "train_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== cauchy_didot_vw_greek_v1 COMPLETE ===", flush=True)
    print(json.dumps({"r2_oof": rep["round2_oof_acc"], "per_class": per_r2, "live_v2": {k: v["counts_p80"] for k, v in live_v2.items()}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
