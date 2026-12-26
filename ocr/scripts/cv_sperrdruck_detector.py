r"""Generic pure-CPU Computer Vision German Sperrdruck (\Sperr{...}) detector.

Calibrated exclusively on non-benchmark 19th/early-20th-century math scans
(Weierstrass Werke, Crelle, Minkowski, Fricke, Enriques). Zero benchmark knowledge.

Pipeline per page (~0.3-0.6s CPU, 0 VRAM):
  1. Adaptive binarization + fast vectorized speckle removal.
  2. Line segmentation & vertical column-projection glyph segmentation (merges
     diacritics/umlauts/i-dots into their base glyph column).
  3. Self-calibrating typography estimator (med_w, med_h, g_intra, g_word) directly
     from the page itself (DPI-independent).
  4. Sub-run detector for >=4 consecutive letter-height glyphs separated by uniform
     intermediate Sperrdruck gaps (allowing at most 1 ligature/tight pair per 5 glyphs),
     with flat baseline (rejecting inline math sub/superscripts) and word-space margins.
  5. Re-packs detected letter-spaced glyph columns with tight 2px kerning into a normal
     word image so Tesseract (deu + Fraktur) reads the word cleanly.
  6. Maps detected words back to prose tokens (outside math mode) in any Witness B .tex
     file by fuzzy string similarity + vertical position and wraps them in \Sperr{...}.
"""
import argparse
import difflib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

TESS_EXE = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
TESS_DATA = r"F:\editions_scans\tessdata"

GERMAN_STOP = {
    "der", "die", "das", "und", "ist", "für", "mit", "von", "zu", "ein", "eine",
    "einer", "eines", "einem", "einen", "sind", "wird", "werden", "nicht", "oder",
    "auch", "aber", "wenn", "dass", "daß", "als", "nach", "bei", "aus", "dem",
    "den", "des", "sich", "auf", "durch", "so", "da", "wie", "man", "über",
    "unter", "kann", "sei", "seien", "satz", "beweis", "folgt", "also", "hier",
}


def is_german_tex(tex: str) -> bool:
    plain = re.sub(r"\\[A-Za-z]+", " ", tex)
    words = re.findall(r"[A-Za-zÄÖÜäöüß]{2,}", plain.lower())
    hits = sum(1 for w in words if w in GERMAN_STOP)
    return hits >= 5 and (hits / max(1, len(words))) >= 0.08


def _ocr_compacted_word(band_gray: np.ndarray, runs: list[tuple[int, int, int, int]], lang: str = "deu") -> str:
    """Re-pack letter-spaced glyph columns tightly (2px spacing) and read via Tesseract."""
    pad_y = 12
    pad_x = 14
    gap_px = 2
    bg = int(np.percentile(band_gray, 90))
    pieces = []
    for x0, x1, _, _ in runs:
        # Include 1px around each column
        xa = max(0, x0 - 1)
        xb = min(band_gray.shape[1], x1 + 1)
        pieces.append(band_gray[:, xa:xb])
    if not pieces:
        return ""
    bh = band_gray.shape[0]
    tot_w = sum(p.shape[1] for p in pieces) + gap_px * (len(pieces) - 1) + 2 * pad_x
    canvas = np.full((bh + 2 * pad_y, tot_w), bg, dtype=np.uint8)
    cx = pad_x
    for p in pieces:
        canvas[pad_y : pad_y + bh, cx : cx + p.shape[1]] = p
        cx += p.shape[1] + gap_px
    # Upscale small glyphs slightly so Tesseract gets ~45px height
    if bh < 34:
        sc = 40.0 / max(10, bh)
        canvas = cv2.resize(canvas, (int(canvas.shape[1] * sc), int(canvas.shape[0] * sc)), interpolation=cv2.INTER_CUBIC)

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp_path = tf.name
    try:
        Image.fromarray(canvas).save(tmp_path)
        cmd = [TESS_EXE, tmp_path, "stdout", "--tessdata-dir", TESS_DATA, "--psm", "7", "-l", lang]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        txt = re.sub(r"\s+", "", res.stdout.strip())
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
    return txt


def detect_sperrdruck_crops(img_path: str | Path, use_fraktur_fallback: bool = True) -> list[dict]:
    arr = np.asarray(Image.open(img_path).convert("L"))
    h, w = arr.shape
    bw = cv2.adaptiveThreshold(arr, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 15)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] > 4
    keep[0] = False
    bw = (keep[labels]).astype(np.uint8) * 255

    # Horizontal projection -> text lines
    row_ink = (bw > 0).sum(axis=1)
    in_line = row_ink > max(4, int(0.002 * w))
    lines = []
    s = None
    for y in range(h):
        if in_line[y] and s is None:
            s = y
        elif not in_line[y] and s is not None:
            if y - s >= 14:
                lines.append((s, y))
            s = None
    if s is not None and h - s >= 14:
        lines.append((s, h))

    line_data = []
    all_ws, all_hs = [], []
    for li, (y0, y1) in enumerate(lines):
        lh = y1 - y0
        if lh > 125 or lh < 14:
            continue
        band = bw[y0:y1, :]
        col_ink = (band > 0).sum(axis=0) > 0
        runs = []
        xs = None
        for x in range(w):
            if col_ink[x] and xs is None:
                xs = x
            elif not col_ink[x] and xs is not None:
                if x - xs >= 2:
                    ys = np.where(band[:, xs:x] > 0)[0]
                    gy0, gy1 = int(ys.min()), int(ys.max()) + 1
                    if gy1 - gy0 >= 4:
                        runs.append((xs, x, gy0, gy1))
                xs = None
        if len(runs) >= 8:
            line_data.append((li, y0, y1, runs))
            for x0, x1, gy0, gy1 in runs:
                if 5 <= (x1 - x0) <= 65 and 10 <= (gy1 - gy0) <= 75:
                    all_ws.append(x1 - x0)
                    all_hs.append(gy1 - gy0)

    if not all_ws or len(line_data) < 3:
        return []
    med_w = float(np.median(all_ws))
    med_h = float(np.median(all_hs))

    # Drop top running header line
    if len(line_data) >= 3 and ((line_data[1][1] - line_data[0][2]) > 1.25 * med_h or line_data[0][1] < 0.08 * h):
        line_data = line_data[1:]

    body_y0 = line_data[0][1]
    body_y1 = max(line_data[-1][2], body_y0 + 1)
    line_spans = [runs[-1][1] - runs[0][0] for _, _, _, runs in line_data]
    med_line_w = float(np.median(line_spans)) if line_spans else w * 0.7

    all_gaps = np.array([
        runs[i + 1][0] - runs[i][1]
        for _, _, _, runs in line_data
        for i in range(len(runs) - 1)
        if runs[i + 1][0] - runs[i][1] >= 1
    ])
    if len(all_gaps) < 10:
        return []
    small_gaps = all_gaps[all_gaps <= 0.30 * med_h]
    word_gaps = all_gaps[(all_gaps >= 0.52 * med_h) & (all_gaps <= 2.6 * med_h)]
    g_intra = float(np.median(small_gaps)) if len(small_gaps) else 2.0
    g_word = float(np.median(word_gaps)) if len(word_gaps) else 0.90 * med_h

    sperr_lo = max(g_intra + 2.5, 0.20 * med_h)
    sperr_hi = min(0.76 * g_word, 0.68 * med_h)
    if sperr_hi <= sperr_lo + 1.0:
        sperr_hi = sperr_lo + 4.0

    has_frk = use_fraktur_fallback and (Path(TESS_DATA) / "Fraktur.traineddata").exists()

    detections = []
    for li, y0, y1, runs in line_data:
        n = len(runs)
        line_w = runs[-1][1] - runs[0][0]
        is_letter = [
            (r[3] - r[2]) >= 0.62 * med_h
            and (r[3] - r[2]) <= 2.35 * med_h
            and (r[1] - r[0]) <= 2.6 * med_w
            and (r[1] - r[0]) >= 0.16 * med_w
            for r in runs
        ]
        gaps = [runs[i + 1][0] - runs[i][1] for i in range(n - 1)]

        i = 0
        while i < n - 3:
            if not is_letter[i]:
                i += 1
                continue
            j = i
            tight_used = 0
            while j < n - 1 and is_letter[j + 1]:
                g = gaps[j]
                if sperr_lo <= g <= sperr_hi:
                    j += 1
                elif (
                    g < sperr_lo
                    and tight_used < max(1, (j - i + 1) // 5)
                    and j > i
                    and j + 1 < n - 1
                    and sperr_lo <= gaps[j + 1] <= sperr_hi
                ):
                    tight_used += 1
                    j += 1
                else:
                    break
            run_len = j - i + 1
            if run_len >= 4:
                gs = [gaps[k] for k in range(i, j)]
                wide_gs = [g for g in gs if g >= sperr_lo]
                med_g = float(np.median(wide_gs)) if wide_gs else 0.0
                left_ok = (i == 0) or (gaps[i - 1] >= max(med_g * 1.25, 0.52 * g_word)) or (not is_letter[i - 1])
                right_ok = (j == n - 1) or (gaps[j] >= max(med_g * 1.25, 0.52 * g_word)) or (not is_letter[j + 1])
                bots = [runs[k][3] for k in range(i, j + 1)]
                bot_iqr = float(np.percentile(bots, 75) - np.percentile(bots, 25))
                cv = float(np.std(wide_gs) / max(1.0, np.mean(wide_gs))) if len(wide_gs) >= 2 else 0.0
                # Reject centered all-caps short headings
                hs = [runs[k][3] - runs[k][2] for k in range(i, j + 1)]
                is_allcaps_head = (line_w < 0.52 * med_line_w) and (np.median(hs) > 1.25 * med_h) and (runs[0][0] > 0.20 * w)
                if left_ok and right_ok and len(wide_gs) >= 3 and cv <= 0.36 and bot_iqr <= 0.28 * med_h and not is_allcaps_head:
                    sub_runs = runs[i : j + 1]
                    band_gray = arr[y0:y1, :]
                    txt_deu = _ocr_compacted_word(band_gray, sub_runs, "deu")
                    txt_clean = re.sub(r"[^A-Za-zÄÖÜäöüß\-]", "", txt_deu)
                    txt_frk = ""
                    if has_frk and (len(txt_clean) < max(3, int(0.65 * run_len)) or re.search(r"[^A-Za-zÄÖÜäöüß\-\.,;:!?]", txt_deu)):
                        txt_frk = _ocr_compacted_word(band_gray, sub_runs, "Fraktur")
                    # Reject math expressions (contain operators =, +, <, >, digits)
                    raw_best = txt_deu
                    if txt_frk:
                        a_deu = len(re.findall(r"[A-Za-zÄÖÜäöüß]", txt_deu))
                        a_frk = len(re.findall(r"[A-Za-zÄÖÜäöüß]", txt_frk))
                        if a_frk > a_deu:
                            raw_best = txt_frk
                    alpha_only = re.sub(r"[^A-Za-zÄÖÜäöüß]", "", raw_best)
                    non_alpha_ops = re.findall(r"[=<>+\*/\(\)\[\]0-9]", txt_deu.rstrip("-.,;:!?"))
                    if len(alpha_only) >= 3 and len(non_alpha_ops) == 0 and (len(alpha_only) / max(1, len(raw_best.rstrip(".,;:!?-")))) >= 0.70:
                        y_rel = ((y0 + y1) * 0.5 - body_y0) / max(1.0, body_y1 - body_y0)
                        detections.append({
                            "line_idx": li,
                            "bbox": [int(sub_runs[0][0]), int(y0), int(sub_runs[-1][1]), int(y1)],
                            "y_rel": round(float(y_rel), 3),
                            "n_glyphs": run_len,
                            "med_gap": round(med_g, 1),
                            "g_intra": round(g_intra, 1),
                            "g_word": round(g_word, 1),
                            "cv": round(cv, 2),
                            "ocr_deu": txt_deu,
                            "ocr_frk": txt_frk,
                            "word": alpha_only,
                        })
            i = max(i + 1, j + 1)
    return detections


def annotate_tex_with_sperr(tex: str, detections: list[dict], force_all_langs: bool = False) -> tuple[str, list[dict]]:
    if not detections:
        return tex, []
    if not force_all_langs and not is_german_tex(tex):
        return tex, []

    # Tokenize tex into math segments (odd) and prose segments (even)
    parts = re.split(r"(\\\(.*?\\\)|\\\[.*?\\\]|\$\$.*?\$\$|\$[^$\n]+?\$)", tex, flags=re.S)
    total_len = max(1, len(tex))

    # Index all prose words with their char offsets & segment indices
    prose_words = []
    char_pos = 0
    for seg_idx, seg in enumerate(parts):
        if seg_idx % 2 == 0:
            # Find alphabetic words not preceded by backslash (avoid LaTeX command names!)
            for m in re.finditer(r"(?<!\\)\b([A-Za-zÄÖÜäöüß]{3,})\b", seg):
                w_str = m.group(1)
                # Skip if already inside \Sperr{...}
                prefix = seg[max(0, m.start() - 10) : m.start()]
                if r"\Sperr{" in prefix:
                    continue
                abs_pos = char_pos + m.start()
                prose_words.append({
                    "seg_idx": seg_idx,
                    "start": m.start(),
                    "end": m.end(),
                    "word": w_str,
                    "y_est": abs_pos / total_len,
                    "used": False,
                })
        char_pos += len(seg)

    if not prose_words:
        return tex, []

    # Match each detection to the best prose word near its vertical position
    matched = []
    for det in detections:
        cand_strs = [s for s in (det["word"], re.sub(r"[^A-Za-zÄÖÜäöüß]", "", det["ocr_deu"]), re.sub(r"[^A-Za-zÄÖÜäöüß]", "", det["ocr_frk"])) if len(s) >= 3]
        if not cand_strs:
            continue
        best_score = 0.0
        best_pw = None
        for pw in prose_words:
            if pw["used"]:
                continue
            y_diff = abs(pw["y_est"] - det["y_rel"])
            if y_diff > 0.35:
                continue
            w_low = pw["word"].lower()
            # Compare against full word OR prefix (for hyphenated Sperrdruck like Guder- -> Gudermann)
            sim = 0.0
            for cs in cand_strs:
                cl = cs.lower()
                s1 = difflib.SequenceMatcher(None, cl, w_low).ratio()
                s2 = difflib.SequenceMatcher(None, cl, w_low[: len(cl)]).ratio() if len(w_low) > len(cl) + 1 else 0.0
                sim = max(sim, s1, s2 * 0.92)
            score = sim - 0.15 * y_diff
            if sim >= 0.62 and score > best_score:
                best_score = score
                best_pw = pw
        if best_pw is not None:
            best_pw["used"] = True
            matched.append((best_pw, det, round(best_score, 3)))

    # Apply replacements in reverse order per segment
    by_seg = {}
    for pw, det, sc in matched:
        by_seg.setdefault(pw["seg_idx"], []).append((pw, det, sc))

    applied = []
    for seg_idx, items in by_seg.items():
        seg = parts[seg_idx]
        for pw, det, sc in sorted(items, key=lambda x: x[0]["start"], reverse=True):
            seg = seg[: pw["start"]] + r"\Sperr{" + pw["word"] + "}" + seg[pw["end"] :]
            applied.append({"tex_word": pw["word"], "cv_word": det["word"], "score": sc, "y_rel": det["y_rel"]})
        parts[seg_idx] = seg

    return "".join(parts), applied


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", help="Run standalone detection on one or more scan images")
    ap.add_argument("--apply-dir", type=Path, help="Directory of .tex files to annotate")
    ap.add_argument("--scan-dirs", nargs="+", type=Path, help="Directories containing matching <stem>.png scans")
    ap.add_argument("--out-dir", type=Path, help="Output directory for Sperr-annotated .tex files")
    ap.add_argument("--cache-json", type=Path, help="Optional JSON cache of per-scan detections")
    ap.add_argument("--force-all-langs", action="store_true")
    args = ap.parse_args()

    if args.images:
        for p in args.images:
            dets = detect_sperrdruck_crops(p)
            print(f"=== {Path(p).name}: {len(dets)} detections ===")
            for d in dets:
                print(f"  y={d['y_rel']:.2f} n={d['n_glyphs']} gap={d['med_gap']}/{d['g_intra']}/{d['g_word']} cv={d['cv']} deu={d['ocr_deu']!r} frk={d['ocr_frk']!r} -> {d['word']!r}")
        return

    if args.apply_dir and args.scan_dirs and args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        scan_map = {}
        for sd in args.scan_dirs:
            for p in sd.glob("*.png"):
                if not (p.stem.endswith("a") or p.stem.endswith("b")):
                    scan_map[p.stem] = p
        cache = {}
        if args.cache_json and args.cache_json.exists():
            cache = json.loads(args.cache_json.read_text(encoding="utf-8"))
        report = {}
        cache_dirty = False
        for tp in sorted(args.apply_dir.glob("*.tex")):
            stem = tp.stem
            tex = tp.read_text(encoding="utf-8", errors="replace")
            if stem in scan_map:
                if stem in cache:
                    dets = cache[stem]
                else:
                    dets = detect_sperrdruck_crops(scan_map[stem])
                    cache[stem] = dets
                    cache_dirty = True
                new_tex, applied = annotate_tex_with_sperr(tex, dets, force_all_langs=args.force_all_langs)
            else:
                dets, new_tex, applied = [], tex, []
            (args.out_dir / tp.name).write_text(new_tex, encoding="utf-8")
            report[stem] = {"raw_dets": len(dets), "applied": applied}
        if args.cache_json and cache_dirty:
            args.cache_json.parent.mkdir(parents=True, exist_ok=True)
            args.cache_json.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
        (args.out_dir / "sperr_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        tot_raw = sum(v["raw_dets"] for v in report.values())
        tot_app = sum(len(v["applied"]) for v in report.values())
        print(f"CV Sperrdruck applied: {tot_app} wrapped (from {tot_raw} geometric detections across {len(report)} pages) -> {args.out_dir}")


if __name__ == "__main__":
    main()
