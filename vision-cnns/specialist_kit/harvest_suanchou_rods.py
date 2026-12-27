r"""Deterministic Geometry Harvester for Classical Chinese Counting-Rod (`Suanchou`) Numerals (CC0-1.0).

Extracts strictly volume-disjoint training (`Juan 1-6`, 773 pp.) and held-out test (`Juan 7-9`, 374 pp.)
600 DPI woodblock counting-rod digits from Qin Jiushao's *Shushu Jiuzhang* (1247 CE, *Siku Quanshu*
`PD_WOODBLOCK` scans) with ZERO manual labeling and ZERO Tesseract dependency:

  - 20 classes: `zero` (`〇`), vertical `z1`..`z9` (`|..|||||`, `⊤..⊤|||`),
    horizontal `h1`..`h9` (`—..≡=`, `⊥..⊥≡`), and `other_hanzi` (Classical Chinese characters
    harvested strictly from non-rod prose pages).
  - Emits `suanchou_harvest_sheet.png` (all 20 classes, 12 samples/class) for mandatory 1:1 visual audit
    before training `suanchou_rods_v1`.

License: CC0 1.0 Universal (Public Domain Dedication).
"""
from __future__ import annotations

import collections
import concurrent.futures
import io
import os
import random
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

KIT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(KIT_DIR))
import oof_trainer as T

QIN_DIR = Path(os.environ.get("QIN_JIUSHAO_DIR", "./non_european_scans/B_EastAsia/QinJiushao_ShushuJiuzhang"))
CACHE_DIR = Path(os.environ.get("SPECIALIST_CNN_CACHE_DIR", "./data/specialist_cnns_v1_cache"))

CLASSES = (
    ["zero"]
    + [f"z{k}" for k in range(1, 10)]
    + [f"h{k}" for k in range(1, 10)]
    + ["other_hanzi"]
)

TRAIN_ZIPS = [
    "06057492.cn_06057492.cn_tif.zip",  # Juan 1
    "06057493.cn_06057493.cn_tif.zip",  # Juan 2a-2b
    "06057494.cn_06057494.cn_tif.zip",  # Juan 3a-4b
    "06057495.cn_06057495.cn_tif.zip",  # Juan 5a-5b
    "06057496.cn_06057496.cn_tif.zip",  # Juan 6a-6b
]
TEST_ZIPS = [
    "06057497.cn_06057497.cn_tif.zip",  # Juan 7a-7b (strictly unseen volumes!)
    "06057498.cn_06057498.cn_tif.zip",  # Juan 8a-9b (strictly unseen volumes!)
]


def _make_rod_patch(bw_clean: np.ndarray, x0: int, y0: int, x1: int, y1: int, cell_scale: float = 115.0) -> tuple[np.ndarray, np.ndarray]:
    """Build 2-channel 40x40 patch (Ch0=tight aspect-preserving box ink, Ch1=wider context) + 6 geo ratios."""
    H, W = bw_clean.shape
    bw1, bh1 = max(1, x1 - x0), max(1, y1 - y0)
    # Channel 0: aspect-preserving crop of the digit box centered in 40x40 with 3px padding
    sub = bw_clean[y0:y1, x0:x1]
    side = max(bw1, bh1)
    pad = max(2, int(round(0.10 * side)))
    sq = np.zeros((side + 2 * pad, side + 2 * pad), dtype=np.uint8)
    oy = pad + (side - bh1) // 2
    ox = pad + (side - bw1) // 2
    sq[oy : oy + bh1, ox : ox + bw1] = sub
    ch0 = cv2.resize(sq, (40, 40), interpolation=cv2.INTER_AREA)

    # Channel 1: fixed-scale context window (1.8 * cell_scale square around box center)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    rad = int(round(0.95 * max(cell_scale, float(side))))
    gx0, gx1 = int(round(cx)) - rad, int(round(cx)) + rad
    gy0, gy1 = int(round(cy)) - rad, int(round(cy)) + rad
    ctx = np.zeros((2 * rad, 2 * rad), dtype=np.uint8)
    sx0, sx1 = max(0, gx0), min(W, gx1)
    sy0, sy1 = max(0, gy0), min(H, gy1)
    if sx1 > sx0 and sy1 > sy0:
        ctx[sy0 - gy0 : sy1 - gy0, sx0 - gx0 : sx1 - gx0] = bw_clean[sy0:sy1, sx0:sx1]
    ch1 = cv2.resize(ctx, (40, 40), interpolation=cv2.INTER_AREA)

    ink_dens = float(sub.mean() / 255.0)
    # Also include top-vs-bottom and left-vs-right ink balance (gold for ⊤ vs ⊥ and z vs h!)
    top_ink = float(sub[: max(1, bh1 // 3), :].mean() / 255.0)
    bot_ink = float(sub[max(0, bh1 - max(1, bh1 // 3)) :, :].mean() / 255.0)
    geo = np.array(
        [
            min(bw1 / cell_scale, 3.0),
            min(bh1 / cell_scale, 3.0),
            min(bw1 / max(1.0, float(bh1)), 4.0),
            ink_dens,
            top_ink,
            bot_ink,
        ],
        dtype=np.float32,
    )
    return np.stack([ch0, ch1], axis=0), geo


def _strip_woodblock_rules(bw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove long vertical column lines & horizontal borders; return (clean_bw, v_rule_x_mask)."""
    v_rule = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((260, 1), np.uint8))
    h_rule = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((1, 280), np.uint8))
    v_dil = cv2.dilate(v_rule, np.ones((9, 13), np.uint8))
    h_dil = cv2.dilate(h_rule, np.ones((11, 9), np.uint8))
    # Also mark column x-positions where vertical rules sit so broken rule stubs never become z1!
    v_col_mask = (v_rule.sum(axis=0) > 255 * 350)
    return cv2.bitwise_and(bw, cv2.bitwise_not(v_dil | h_dil)), v_col_mask


def _analyze_rod_page(bw_roi: np.ndarray, v_col_mask: np.ndarray) -> tuple[list[dict[str, Any]], int, int]:
    """Deterministically detect & label clean counting-rod digits (zero, z1..z9, h1..h9) on one 600dpi ROI."""
    num, lab, st, _ = cv2.connectedComponentsWithStats(bw_roi, connectivity=8)
    v_rods: list[dict[str, Any]] = []
    h_rods: list[dict[str, Any]] = []
    zeros: list[dict[str, Any]] = []
    z_tops: list[dict[str, Any]] = []   # touching ⊤..⊤||| (z6..z9)
    h_tops: list[dict[str, Any]] = []   # touching ⊥ (base of h6..h9!)
    other_ccs: list[dict[str, Any]] = []

    W_roi = bw_roi.shape[1]
    for i in range(1, num):
        x, y, w1, h1, ar = [int(v) for v in st[i]]
        if ar < 120:
            continue
        fill = ar / max(1.0, float(w1 * h1))
        # Reject broken vertical column-line stubs sitting right on a stripped column divider!
        near_vrule = bool(v_col_mask[max(0, x - 12) : min(W_roi, x + w1 + 12)].any()) if w1 <= 36 else False

        # Clean vertical rod: tall narrow bar (not on a column divider!)
        if (not near_vrule) and 62 <= h1 <= 190 and 8 <= w1 <= 34 and h1 >= 3.3 * w1 and fill >= 0.58:
            v_rods.append({"id": i, "x0": x, "y0": y, "x1": x + w1, "y1": y + h1, "w": w1, "h": h1, "cx": x + 0.5 * w1, "cy": y + 0.5 * h1})
        # Clean horizontal rod: wide flat bar
        elif 55 <= w1 <= 180 and 8 <= h1 <= 34 and w1 >= 2.9 * h1 and fill >= 0.58:
            h_rods.append({"id": i, "x0": x, "y0": y, "x1": x + w1, "y1": y + h1, "w": w1, "h": h1, "cx": x + 0.5 * w1, "cy": y + 0.5 * h1})
        # Circular zero `〇` (single clean ring with 1 large interior hole)
        elif 42 <= w1 <= 105 and 42 <= h1 <= 105 and 0.78 <= (w1 / float(h1)) <= 1.28 and 0.22 <= fill <= 0.56:
            sub = (lab[y : y + h1, x : x + w1] == i).astype(np.uint8) * 255
            cnts, hier = cv2.findContours(sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if hier is not None:
                holes = [cv2.contourArea(cnts[k]) for k in range(len(cnts)) if hier[0][k][3] >= 0]
                if len(holes) == 1 and holes[0] >= 0.18 * (w1 * h1):
                    zeros.append({"id": i, "x0": x, "y0": y, "x1": x + w1, "y1": y + h1, "w": w1, "h": h1})
        # Single-CC touching T-shape (`⊤` = z6..z9, `⊥` = base of h6..h9)
        elif 65 <= w1 <= 175 and 55 <= h1 <= 185 and 0.58 <= (w1 / float(h1)) <= 1.90 and 0.14 <= fill <= 0.36:
            sub = (lab[y : y + h1, x : x + w1] == i).astype(np.uint8) * 255
            row_frac = (sub > 0).mean(axis=1)
            top_max = float(row_frac[: max(1, h1 // 4)].max())
            bot_max = float(row_frac[h1 - max(1, h1 // 4) :].max())
            mid_max = float(row_frac[h1 // 3 : 2 * h1 // 3].max())
            mid_med = float(np.median(row_frac[h1 // 3 : 2 * h1 // 3]))
            # `⊤` (z6..z9): wide top horizontal bar, OPEN bottom (rejects `百` which closes at bottom!), NO middle tick
            if top_max >= 0.72 and bot_max <= 0.42 and mid_med <= 0.34:
                col_low = (sub[h1 // 2 :, :] > 0).mean(axis=0) > 0.35
                runs = int(np.sum(np.diff(np.concatenate([[0], col_low.astype(np.int32), [0]])) == 1))
                # Reject `丁` (bottom-left hook makes bottom 20% wider than middle stem) and `中`/`存` (wide middle)
                if 1 <= runs <= 4 and (runs > 1 or (bot_max <= 0.25 and mid_max <= 0.26)):
                    # Verify no enclosed interior hole (rejects `百`, `中`, `日`!)
                    cnts, hier = cv2.findContours(sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                    n_holes = sum(1 for k in range(len(cnts)) if hier is not None and hier[0][k][3] >= 0 and cv2.contourArea(cnts[k]) >= 60)
                    if n_holes == 0:
                        z_tops.append({"k": runs, "x0": x, "y0": y, "x1": x + w1, "y1": y + h1})
                        continue
            # `⊥` (base of h6..h9): wide bottom horizontal bar, single centered thin vertical stem above, NO middle right-tick (rejects `上` & `立`!)
            if bot_max >= 0.72 and top_max <= 0.24 and mid_max <= 0.25:
                col_top = (sub[: h1 // 2, :] > 0).mean(axis=0) > 0.35
                runs = int(np.sum(np.diff(np.concatenate([[0], col_top.astype(np.int32), [0]])) == 1))
                if runs == 1:
                    h_tops.append({"x0": x, "y0": y, "x1": x + w1, "y1": y + h1})
                    continue
            other_ccs.append({"x0": x, "y0": y, "x1": x + w1, "y1": y + h1, "w": w1, "h": h1})
        else:
            other_ccs.append({"x0": x, "y0": y, "x1": x + w1, "y1": y + h1, "w": w1, "h": h1})

    n_vr, n_hr = len(v_rods), len(h_rods)
    if n_vr + n_hr + len(z_tops) + len(h_tops) < 10:
        return [], n_vr, n_hr

    # Group adjacent parallel V-rods into horizontal runs (same vertical band, gap <= 34 px)
    v_used = [False] * len(v_rods)
    h_used = [False] * len(h_rods)
    v_groups: list[list[int]] = []
    v_order = sorted(range(len(v_rods)), key=lambda i: (v_rods[i]["cy"] // 40, v_rods[i]["x0"]))
    for i in v_order:
        if v_used[i]:
            continue
        grp = [i]
        v_used[i] = True
        changed = True
        while changed:
            changed = False
            gx0 = min(v_rods[j]["x0"] for j in grp)
            gx1 = max(v_rods[j]["x1"] for j in grp)
            gy0 = min(v_rods[j]["y0"] for j in grp)
            gy1 = max(v_rods[j]["y1"] for j in grp)
            for k in range(len(v_rods)):
                if v_used[k]:
                    continue
                r = v_rods[k]
                # Strong vertical overlap (>= 55% of min height) & tight horizontal gap (<= 34 px)
                ov_y = min(gy1, r["y1"]) - max(gy0, r["y0"])
                min_h = min(gy1 - gy0, r["h"])
                gap_x = max(r["x0"] - gx1, gx0 - r["x1"])
                if ov_y >= 0.55 * min_h and gap_x <= 34:
                    grp.append(k)
                    v_used[k] = True
                    changed = True
        v_groups.append(grp)

    # Group adjacent parallel H-rods into vertical stacks (same horizontal band, gap <= 32 px)
    h_groups: list[list[int]] = []
    h_order = sorted(range(len(h_rods)), key=lambda i: (h_rods[i]["cx"] // 40, h_rods[i]["y0"]))
    for i in h_order:
        if h_used[i]:
            continue
        grp = [i]
        h_used[i] = True
        changed = True
        while changed:
            changed = False
            gx0 = min(h_rods[j]["x0"] for j in grp)
            gx1 = max(h_rods[j]["x1"] for j in grp)
            gy0 = min(h_rods[j]["y0"] for j in grp)
            gy1 = max(h_rods[j]["y1"] for j in grp)
            for k in range(len(h_rods)):
                if h_used[k]:
                    continue
                r = h_rods[k]
                ov_x = min(gx1, r["x1"]) - max(gx0, r["x0"])
                min_w = min(gx1 - gx0, r["w"])
                gap_y = max(r["y0"] - gy1, gy0 - r["y1"])
                if ov_x >= 0.55 * min_w and gap_y <= 32:
                    grp.append(k)
                    h_used[k] = True
                    changed = True
        h_groups.append(grp)

    # Now pair top 5-bars with unit rod groups!
    # Case A: 1 single H-rod sitting directly above a V-group (k=1..4) -> z{5+k} (`⊤..⊤|||`)
    # Case B: 1 single V-rod sitting directly above an H-group (k=1..4) -> h{5+k} (`⊥..⊥≡`)
    vg_used = [False] * len(v_groups)
    hg_used = [False] * len(h_groups)
    digits: list[dict[str, Any]] = []

    def gbox(rods, grp):
        return (
            min(rods[j]["x0"] for j in grp),
            min(rods[j]["y0"] for j in grp),
            max(rods[j]["x1"] for j in grp),
            max(rods[j]["y1"] for j in grp),
        )

    # First: merge touching `⊥` (`h_tops`) with any H-group (1..3 horizontal bars) sitting directly underneath -> h7, h8, h9!
    for ht in h_tops:
        hx0, hy0, hx1, hy1 = ht["x0"], ht["y0"], ht["x1"], ht["y1"]
        hcx = 0.5 * (hx0 + hx1)
        matched_hi = None
        for hi, hg in enumerate(h_groups):
            if hg_used[hi] or not (1 <= len(hg) <= 3):
                continue
            bx0, by0, bx1, by1 = gbox(h_rods, hg)
            bcx = 0.5 * (bx0 + bx1)
            gap_y = by0 - hy1
            if -8 <= gap_y <= 34 and abs(hcx - bcx) <= 35 and (min(hx1, bx1) - max(hx0, bx0)) >= 0.45 * min(hx1 - hx0, bx1 - bx0):
                matched_hi = hi
                break
        if matched_hi is not None:
            bx0, by0, bx1, by1 = gbox(h_rods, h_groups[matched_hi])
            k = len(h_groups[matched_hi])  # 1 -> h7, 2 -> h8, 3 -> h9!
            digits.append({"lbl": f"h{6 + k}", "x0": min(hx0, bx0), "y0": min(hy0, by0), "x1": max(hx1, bx1), "y1": max(hy1, by1)})
            hg_used[matched_hi] = True
        else:
            digits.append({"lbl": "h6", "x0": hx0, "y0": hy0, "x1": hx1, "y1": hy1})

    # Merge touching `⊤` (`z_tops`) with any adjacent V-group sitting under its horizontal bar -> z7..z9!
    for zt in z_tops:
        zx0, zy0, zx1, zy1, k0 = zt["x0"], zt["y0"], zt["x1"], zt["y1"], zt["k"]
        extra_v = 0
        bx0, by0, bx1, by1 = zx0, zy0, zx1, zy1
        for vi, vg in enumerate(v_groups):
            if vg_used[vi]:
                continue
            vx0, vy0, vx1, vy1 = gbox(v_rods, vg)
            # Adjacent vertical rods tucked under the top horizontal bar of `⊤`
            ov_y = min(zy1, vy1) - max(zy0, vy0)
            if ov_y >= 0.45 * (vy1 - vy0) and vx0 >= zx0 - 16 and vx1 <= zx1 + 16 and (k0 + extra_v + len(vg)) <= 4:
                extra_v += len(vg)
                bx0, by0, bx1, by1 = min(bx0, vx0), min(by0, vy0), max(bx1, vx1), max(by1, vy1)
                vg_used[vi] = True
        digits.append({"lbl": f"z{5 + k0 + extra_v}", "x0": bx0, "y0": by0, "x1": bx1, "y1": by1})

    # Match detached single-H 5-bar over V-group (z6..z9)
    for hi, hg in enumerate(h_groups):
        if len(hg) != 1 or hg_used[hi]:
            continue
        hx0, hy0, hx1, hy1 = gbox(h_rods, hg)
        hcx = 0.5 * (hx0 + hx1)
        best_vi = None
        for vi, vg in enumerate(v_groups):
            if vg_used[vi] or not (1 <= len(vg) <= 4):
                continue
            vx0, vy0, vx1, vy1 = gbox(v_rods, vg)
            vcx = 0.5 * (vx0 + vx1)
            gap_y = vy0 - hy1
            if -12 <= gap_y <= 36 and abs(hcx - vcx) <= 42 and (min(hx1, vx1) - max(hx0, vx0)) >= -8:
                best_vi = vi
                break
        if best_vi is not None:
            vx0, vy0, vx1, vy1 = gbox(v_rods, v_groups[best_vi])
            k = len(v_groups[best_vi])
            digits.append({"lbl": f"z{5 + k}", "x0": min(hx0, vx0), "y0": min(hy0, vy0), "x1": max(hx1, vx1), "y1": max(hy1, vy1)})
            hg_used[hi] = True
            vg_used[best_vi] = True

    # Match detached single-V 5-bar over H-group (h6..h9)
    for vi, vg in enumerate(v_groups):
        if len(vg) != 1 or vg_used[vi]:
            continue
        vx0, vy0, vx1, vy1 = gbox(v_rods, vg)
        vcx = 0.5 * (vx0 + vx1)
        best_hi = None
        for hi, hg in enumerate(h_groups):
            if hg_used[hi] or not (1 <= len(hg) <= 4):
                continue
            hx0, hy0, hx1, hy1 = gbox(h_rods, hg)
            hcx = 0.5 * (hx0 + hx1)
            gap_y = hy0 - vy1
            if -12 <= gap_y <= 36 and abs(vcx - hcx) <= 42 and hx0 - 10 <= vcx <= hx1 + 10:
                best_hi = hi
                break
        if best_hi is not None:
            hx0, hy0, hx1, hy1 = gbox(h_rods, h_groups[best_hi])
            k = len(h_groups[best_hi])
            digits.append({"lbl": f"h{5 + k}", "x0": min(hx0, vx0), "y0": min(hy0, vy0), "x1": max(hx1, vx1), "y1": max(hy1, vy1)})
            vg_used[vi] = True
            hg_used[best_hi] = True

    # Remaining clean unmerged V-groups (z1..z5) & H-groups (h1..h5)
    for vi, vg in enumerate(v_groups):
        if vg_used[vi] or not (1 <= len(vg) <= 5):
            continue
        x0, y0, x1, y1 = gbox(v_rods, vg)
        digits.append({"lbl": f"z{len(vg)}", "x0": x0, "y0": y0, "x1": x1, "y1": y1})
    for hi, hg in enumerate(h_groups):
        if hg_used[hi] or not (1 <= len(hg) <= 5):
            continue
        x0, y0, x1, y1 = gbox(h_rods, hg)
        digits.append({"lbl": f"h{len(hg)}", "x0": x0, "y0": y0, "x1": x1, "y1": y1})

    for z in zeros:
        digits.append({"lbl": "zero", "x0": z["x0"], "y0": z["y0"], "x1": z["x1"], "y1": z["y1"]})

    # Purity filter 1: reject any candidate overlapping an unclassified complex CC within 16px (Hanzi stroke!)
    iso_digits = []
    for d in digits:
        x0, y0, x1, y1 = d["x0"], d["y0"], d["x1"], d["y1"]
        dirty = False
        for oc in other_ccs:
            if oc["w"] * oc["h"] < 180:
                continue
            if not (oc["x1"] < x0 - 16 or oc["x0"] > x1 + 16 or oc["y1"] < y0 - 16 or oc["y0"] > y1 + 16):
                dirty = True
                break
        if not dirty:
            iso_digits.append(d)

    # Purity filter 2 (row-neighbor rule for z1/h1/z6/h6): require at least ONE other clean rod digit
    # in the same horizontal band (|cy_a - cy_b| <= 70, dx <= 240) OR vertical stack -> kills stray prose `一`/`二`/`上`/`丁` & rule stubs!
    clean_digits = []
    for i, a in enumerate(iso_digits):
        acx, acy = 0.5 * (a["x0"] + a["x1"]), 0.5 * (a["y0"] + a["y1"])
        has_nb = False
        for j, b in enumerate(iso_digits):
            if i == j:
                continue
            bcx, bcy = 0.5 * (b["x0"] + b["x1"]), 0.5 * (b["y0"] + b["y1"])
            if (abs(acy - bcy) <= 68 and abs(acx - bcx) <= 240) or (abs(acx - bcx) <= 70 and abs(acy - bcy) <= 240):
                has_nb = True
                break
        if has_nb:
            clean_digits.append(a)

    return clean_digits, n_vr, n_hr


def _harvest_zip_page_worker(args: tuple[str, str, str, bool]) -> list[dict[str, Any]]:
    T.set_below_normal_priority()
    zip_s, tif_name, pid, collect_hanzi = args
    try:
        with zipfile.ZipFile(zip_s) as zf:
            im = np.asarray(Image.open(io.BytesIO(zf.read(tif_name))).convert("L"))
    except Exception:
        return []
    H, W = im.shape
    bw = (im < 180).astype(np.uint8) * 255
    bw_c, v_col_mask = _strip_woodblock_rules(bw)
    # Focus inside woodblock text frame
    ry0, ry1 = int(0.11 * H), int(0.89 * H)
    rx0, rx1 = int(0.14 * W), int(0.86 * W)
    roi = bw_c[ry0:ry1, rx0:rx1]

    digits, n_vr, n_hr = _analyze_rod_page(roi, v_col_mask[rx0:rx1])
    out = []
    if digits:
        for d in digits:
            p2, g6 = _make_rod_patch(roi, d["x0"], d["y0"], d["x1"], d["y1"])
            out.append({"page_id": pid, "label": d["lbl"], "patch": p2, "geo": g6})
    elif collect_hanzi and (n_vr + n_hr) <= 5:
        # Pure Classical Chinese prose page: harvest crisp Hanzi character boxes (incl. 上, 丁, 百, 一, 二, 三!)
        dil = cv2.dilate(roi, np.ones((15, 15), np.uint8))
        num, _, st, _ = cv2.connectedComponentsWithStats(dil, connectivity=8)
        cands = []
        for i in range(1, num):
            x, y, w1, h1, ar = [int(v) for v in st[i]]
            x0, y0 = max(0, x + 7), max(0, y + 7)
            x1, y1 = min(roi.shape[1], x + w1 - 7), min(roi.shape[0], y + h1 - 7)
            bw1, bh1 = x1 - x0, y1 - y0
            if 55 <= bw1 <= 175 and 45 <= bh1 <= 175 and 0.55 <= (bw1 / float(bh1)) <= 2.2:
                sub = roi[y0:y1, x0:x1]
                dens = float(sub.mean() / 255.0)
                if 0.14 <= dens <= 0.65:
                    cands.append((x0, y0, x1, y1))
        rng = random.Random(hash(pid) & 0xFFFFFFFF)
        if len(cands) > 20:
            cands = rng.sample(cands, 20)
        for x0, y0, x1, y1 in cands:
            p2, g6 = _make_rod_patch(roi, x0, y0, x1, y1)
            out.append({"page_id": pid, "label": "other_hanzi", "patch": p2, "geo": g6})
    return out


def _save_sheet(X: np.ndarray, L: np.ndarray, classes: list[str], out_png: Path, cols: int = 12) -> None:
    rows = []
    rng = np.random.default_rng(42)
    for cname in classes:
        idx = np.flatnonzero(L == cname)
        if len(idx) == 0:
            continue
        sel = rng.choice(idx, min(cols, len(idx)), replace=False)
        row = np.full((52, 130 + cols * 90), 245, dtype=np.uint8)
        cv2.putText(row, f"{cname} ({len(idx)})", (6, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.44, 0, 1, cv2.LINE_AA)
        for j, k in enumerate(sel):
            ox = 130 + j * 90
            row[6:46, ox : ox + 40] = 255 - X[k, 0]
            row[6:46, ox + 44 : ox + 84] = 255 - X[k, 1]
            cv2.rectangle(row, (ox - 1, 5), (ox + 40, 46), 160, 1)
            cv2.rectangle(row, (ox + 43, 5), (ox + 84, 46), 110, 1)
        rows.append(row)
    if rows:
        cv2.imwrite(str(out_png), np.vstack(rows))


def harvest_split(zip_names: list[str], split_name: str, out_npz: Path, collect_hanzi: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t0 = time.time()
    jobs = []
    for zn in zip_names:
        zp = QIN_DIR / zn
        if not zp.exists():
            continue
        with zipfile.ZipFile(zp) as zf:
            tifs = sorted(n for n in zf.namelist() if n.lower().endswith(".tif"))
        for idx, tname in enumerate(tifs):
            jobs.append((str(zp), tname, f"{zn[:8]}_p{idx:04d}", collect_hanzi))
    print(f"[{split_name}] Harvesting {len(jobs)} 600dpi woodblock pages on 6 CPU workers...", flush=True)
    samples = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_harvest_zip_page_worker, jobs, chunksize=8):
            samples.extend(res)
    X = np.stack([s["patch"] for s in samples], axis=0)
    G = np.stack([s["geo"] for s in samples], axis=0)
    L = np.array([s["label"] for s in samples], dtype=object)
    P = np.array([s["page_id"] for s in samples], dtype=object)
    cnt = collections.Counter(L)
    print(f"[{split_name}] Done in {time.time()-t0:.1f}s -> {len(X)} crops across {len(set(P))} pages:", flush=True)
    for c in CLASSES:
        print(f"  {c:12s}: {cnt.get(c, 0)}")
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, X=X, G=G, labels=L, page_ids=P)
    return X, G, L, P


def main() -> None:
    T.set_below_normal_priority()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    X_tr, G_tr, L_tr, P_tr = harvest_split(TRAIN_ZIPS, "TRAIN_Juan1_6", CACHE_DIR / "suanchou_qin_train.npz", collect_hanzi=True)
    X_te, G_te, L_te, P_te = harvest_split(TEST_ZIPS, "TEST_Juan7_9", CACHE_DIR / "suanchou_qin_test.npz", collect_hanzi=True)
    _save_sheet(X_tr, L_tr, CLASSES, CACHE_DIR / "suanchou_harvest_sheet.png", cols=12)
    print("Saved visual verification sheet ->", CACHE_DIR / "suanchou_harvest_sheet.png", flush=True)


if __name__ == "__main__":
    main()
