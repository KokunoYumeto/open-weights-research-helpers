"""Generalized Self-Supervised 2-Round Table Digit/Decimal/Sign Audit Kit.

Generalizes Claude Opus 5.6's Gauss `digits_img2.py` + `digits_net.py` + `smooth.py` workflow
from Göttingen Gauss *Werke* to ANY scanned historical mathematical book containing numerical
tables (Laplace, Lagrange, Cauchy, Jacobi, Weierstrass, al-Bīrūnī, Ulugh Beg, etc.):

  1. Deskews each table page via horizontal projection sharpness maximization.
  2. Strips horizontal and vertical ruled table lines morphologically (adaptive to scan DPI).
  3. Extracts connected-component glyphs (merging broken vertical stems) and pre-generates
     2- and 3-way ink-valley candidate splits for overly wide touching digits (`w > 1.45 * med_w`).
  4. Extracts DPI-independent 2-channel (`isolated_cc + local_context`, 40x40) + 6-float
     geometry patches compatible with `ContextGlyphNet`.
  5. Provides a deterministic finite-difference table smoothness checker (`check_column_smoothness`)
     that flags isolated single-cell transcription or print anomalies (e.g. broken `0` looking like `6`)
     by comparing each entry against its local second finite difference `Delta^2 y_i`.

License: CC0 1.0 Universal (Public Domain Dedication).
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from extract import binarize_page, make_2ch_patch


def deskew_binary(bw: np.ndarray, max_deg: float = 1.8) -> tuple[np.ndarray, float]:
    """Deskew a binarized page (ink=255) by maximizing horizontal ink-projection variance."""
    small = cv2.resize(bw, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    sh, sw = small.shape

    def score(angle: float) -> float:
        rot = cv2.warpAffine(small, cv2.getRotationMatrix2D((sw / 2.0, sh / 2.0), angle, 1.0), (sw, sh))
        proj = rot.sum(axis=1).astype(np.float64)
        return float(((proj[1:] - proj[:-1]) ** 2).sum())

    a0 = max(np.arange(-max_deg, max_deg + 0.01, 0.15), key=score)
    a1 = max(np.arange(a0 - 0.15, a0 + 0.151, 0.03), key=score)
    H, W = bw.shape
    deskewed = ((cv2.warpAffine(bw, cv2.getRotationMatrix2D((W / 2.0, H / 2.0), float(a1), 1.0), (W, H)) > 127) * 255).astype(np.uint8)
    return deskewed, float(a1)


def strip_ruled_lines(bw: np.ndarray, med_h: float) -> np.ndarray:
    """Morphologically remove long horizontal and vertical table rules scaled to page med_h."""
    v_len = max(45, int(round(3.8 * med_h)))
    h_len = max(55, int(round(4.5 * med_h)))
    vr = cv2.morphologyEx(
        cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((max(5, int(0.35 * med_h)), 1), np.uint8)),
        cv2.MORPH_OPEN,
        np.ones((v_len, 1), np.uint8),
    )
    hr = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((1, h_len), np.uint8))
    mask_lines = cv2.dilate(vr, np.ones((3, 5), np.uint8)) | cv2.dilate(hr, np.ones((5, 3), np.uint8))
    return cv2.bitwise_and(bw, cv2.bitwise_not(mask_lines))


def extract_table_glyphs_and_splits(gray: np.ndarray) -> dict[str, Any]:
    """Extract deskewed, rule-stripped connected components + touching-digit ink-valley splits."""
    H, W = gray.shape
    bw0 = binarize_page(gray)
    bw, angle = deskew_binary(bw0)
    # Apply same rotation to grayscale so 2-channel context matches perfectly
    gray_rot = cv2.warpAffine(gray, cv2.getRotationMatrix2D((W / 2.0, H / 2.0), angle, 1.0), (W, H), borderValue=255)

    # Estimate median glyph height from raw CCs
    num0, _, st0, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    hs0 = [int(st0[i, cv2.CC_STAT_HEIGHT]) for i in range(1, num0) if 10 <= st0[i, cv2.CC_STAT_HEIGHT] <= 110 and st0[i, cv2.CC_STAT_AREA] >= 30]
    med_h = float(np.median(hs0)) if len(hs0) >= 20 else 28.0

    bw_clean = strip_ruled_lines(bw, med_h)
    closed = cv2.morphologyEx(bw_clean, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    num, lab, st, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)

    raw_ccs = []
    for i in range(1, num):
        x, y, w1, h1, ar = [int(v) for v in st[i]]
        if ar < max(20, int(0.06 * med_h * med_h)):
            continue
        if h1 < 0.42 * med_h or h1 > 3.2 * med_h or w1 < 0.14 * med_h or w1 > 5.0 * med_h:
            continue
        raw_ccs.append((x, y, w1, h1, i))

    ws = [c[2] for c in raw_ccs if 0.65 * med_h <= c[3] <= 1.65 * med_h]
    med_w = float(np.median(ws)) if len(ws) >= 25 else 0.62 * med_h

    patches, geos, boxes, parents, cuts = [], [], [], [], []
    for x, y, w1, h1, cid in raw_ccs:
        mask = ((lab[y : y + h1, x : x + w1] == cid) & (bw_clean[y : y + h1, x : x + w1] > 0)).astype(np.uint8) * 255
        if not mask.any():
            continue
        me = len(patches)
        cc_dict = {"x": x, "y": y, "w": w1, "h": h1, "mask": mask}
        p2, g6 = make_2ch_patch(gray_rot, cc_dict, med_h, y, y + h1)
        patches.append(p2)
        geos.append(g6)
        boxes.append([x, y, w1, h1])
        parents.append(-1)
        cuts.append(0)

        # Generate 2- or 3-way ink-valley split candidates for wide fused digits (Claude's Gauss trick)
        if 1.45 * med_w < w1 < 4.5 * med_w and 0.65 * med_h <= h1 <= 2.1 * med_h:
            ink = (mask > 0).sum(axis=0).astype(np.float64)
            ink = np.convolve(ink, [0.25, 0.5, 0.25], mode="same")
            cand_ks = {max(2, int(w1 / med_w)), max(2, int(round(w1 / med_w))), max(2, int(np.ceil(w1 / med_w)))}
            for k2 in sorted(k for k in cand_ks if 2 <= k <= 4):
                cs = []
                for q in range(1, k2):
                    p_est = w1 * q / float(k2)
                    rad = 0.32 * w1 / float(k2)
                    a2, b2 = int(max(3, p_est - rad)), int(min(w1 - 3, p_est + rad))
                    if b2 <= a2:
                        break
                    local = ink[a2 : b2 + 1] + 0.02 * np.abs(np.arange(a2, b2 + 1) - p_est)
                    cs.append(a2 + int(np.argmin(local)))
                if len(cs) != k2 - 1:
                    continue
                edges = [0] + cs + [w1]
                if min(np.diff(edges)) < max(4, int(0.22 * med_w)):
                    continue
                parts = []
                valid = True
                for u, z in zip(edges, edges[1:]):
                    sub = mask[:, u:z]
                    rs, cs2 = np.flatnonzero(sub.any(axis=1)), np.flatnonzero(sub.any(axis=0))
                    if len(rs) < max(6, int(0.35 * med_h)) or len(cs2) < 3:
                        valid = False
                        break
                    r0, r1 = int(rs[0]), int(rs[-1]) + 1
                    c0, c1 = int(cs2[0]), int(cs2[-1]) + 1
                    parts.append({
                        "x": x + u + c0,
                        "y": y + r0,
                        "w": c1 - c0,
                        "h": r1 - r0,
                        "mask": sub[r0:r1, c0:c1],
                    })
                if valid:
                    for part in parts:
                        pp, gg = make_2ch_patch(gray_rot, part, med_h, y, y + h1)
                        patches.append(pp)
                        geos.append(gg)
                        boxes.append([part["x"], part["y"], part["w"], part["h"]])
                        parents.append(me)
                        cuts.append(k2)

    return {
        "angle": angle,
        "med_h": med_h,
        "med_w": med_w,
        "X": np.stack(patches, axis=0) if patches else np.zeros((0, 2, 40, 40), dtype=np.uint8),
        "G": np.stack(geos, axis=0) if geos else np.zeros((0, 6), dtype=np.float32),
        "box": np.array(boxes, dtype=np.int32) if boxes else np.zeros((0, 4), dtype=np.int32),
        "parent": np.array(parents, dtype=np.int32),
        "cut": np.array(cuts, dtype=np.int32),
    }


def check_column_smoothness(values: list[float], z_thresh: float = 5.0) -> list[dict[str, Any]]:
    """Deterministic second-finite-difference smoothness sieve for monotonic/smooth numerical tables.

    Catches single-digit visual lookalikes (e.g. broken `0` looking like `6` or missing decimal point)
    by flagging indices where |Delta^2 y_i| exceeds `z_thresh * MAD(Delta^2 y)`.
    """
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) < 7:
        return []
    d2 = arr[2:] - 2.0 * arr[1:-1] + arr[:-2]
    med = float(np.median(d2))
    mad = float(np.median(np.abs(d2 - med)))
    scale = max(1e-9, 1.4826 * mad)
    flags = []
    for i in range(1, len(arr) - 1):
        dev = abs(float(d2[i - 1]) - med)
        z = dev / scale
        if z >= z_thresh:
            interp = 0.5 * (arr[i - 1] + arr[i + 1])
            flags.append({
                "index": i,
                "value": float(arr[i]),
                "neighbor_mid": round(float(interp), 8),
                "d2_zscore": round(float(z), 2),
            })
    return flags
