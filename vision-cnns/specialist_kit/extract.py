"""DPI-independent 2-channel glyph patch extraction & gold-LaTeX anchored harvester.

Extracts clean (isolated_cc, local_context, 6-float geometry) samples from native-DPI
historical math scans WITHOUT trusting Tesseract's character labels on confusable math/accent
symbols:
  1. Prose exact-anchor harvest: matches Tesseract word boxes accent-insensitively /
     u<->n-insensitively against verified .tex prose words, then segments the word box into
     connected components (merging vertical dots/accents) and keeps ONLY exact 1-to-1 CC-count
     matches. Yields near-100% pure gold labels for `é`, `è`, `e`, `u`, `n`, `v`, `w`, `o`, `l`, `I`.
  2. Inline sandwiched-math harvest: for inline math spans `\\( ... \\)` bracketed by two
     matched prose anchor words on the SAME scan line, extracts the connected components
     strictly between the two anchors and matches exact single/short-token sequences
     (`\\omega`, `\\nu`, `v`, `w`, `\\Gamma`, `\\delta`, `\\partial`, `0`, `o`, `1`, `I`, `l`,
     `\\mathfrak{...}`, etc.) — ZERO Tesseract guessing on math symbols!
  3. Equation-tag & isolated-digit harvest: matches right/left-margin equation numbers
     `(1)`, `(10)`, `(20)` and clean numeric tokens for `0`..`9`.

License: CC0 1.0 Universal (Public Domain Dedication).
"""
from __future__ import annotations

import collections
import os
import re
import subprocess
import tempfile
import unicodedata
from pathlib import Path
from typing import Any

import cv2
import numpy as np

TESS_EXE = os.environ.get("TESSERACT_EXE", r"C:\Program Files\Tesseract-OCR\tesseract.exe")


def strip_accents(s: str) -> str:
    nfkd = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def fold_for_anchor(s: str) -> str:
    """Accent- and u/n-tolerant lowercase ASCII key for matching printed words without label bias."""
    base = strip_accents(s).lower()
    base = re.sub(r"[^a-z]", "", base)
    return base.replace("u", "n")


def binarize_page(gray: np.ndarray) -> np.ndarray:
    """Adaptive binarization returning uint8 0/255 (ink=255), robust to yellowed/uneven scans."""
    h, w = gray.shape
    blk = max(31, (min(h, w) // 45) | 1)
    if blk > 91:
        blk = 91
    bw = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, blk, 16
    )
    # Remove tiny 1-4px dust specks
    num, lab, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    keep = st[:, cv2.CC_STAT_AREA] >= 5
    keep[0] = False
    return (keep[lab]).astype(np.uint8) * 255


def merge_vertical_components(
    bw_crop: np.ndarray,
    x_off: int,
    y_off: int,
    med_h: float,
) -> list[dict[str, Any]]:
    """Extract connected components from a line/word crop and merge vertical diacritics/i-dots/accents."""
    ch, cw = bw_crop.shape
    num, lab, st, _ = cv2.connectedComponentsWithStats(bw_crop, connectivity=8)
    raw = []
    for i in range(1, num):
        x, y, w1, h1, ar = [int(v) for v in st[i]]
        if ar < 4 or w1 < 2 or h1 < 2:
            continue
        if w1 > 5.0 * med_h or h1 > 4.5 * med_h:
            continue
        raw.append([x, y, x + w1, y + h1, [i]])
    if not raw:
        return []
    # Sort left to right by center x
    raw.sort(key=lambda r: (0.5 * (r[0] + r[2]), r[0]))
    merged: list[list[Any]] = []
    for item in raw:
        x0, y0, x1, y1, ids = item
        placed = False
        for m in reversed(merged):
            mx0, my0, mx1, my1, mids = m
            if x0 > mx1 + 0.15 * med_h:
                break
            ov = min(x1, mx1) - max(x0, mx0)
            min_w = max(1, min(x1 - x0, mx1 - mx0))
            cx = 0.5 * (x0 + x1)
            mcx = 0.5 * (mx0 + mx1)
            v_gap = max(0, max(y0, my0) - min(y1, my1))
            # Merge vertically aligned diacritic / accent / i-dot / broken stem
            same_col = (ov >= 0.35 * min_w) or (abs(cx - mcx) <= 0.35 * med_h and ov >= -2)
            # Do not merge two tall full letters side-by-side; at least one should be small or strongly overlapping
            one_small = (y1 - y0) < 0.72 * med_h or (my1 - my0) < 0.72 * med_h
            tall_ok = (max(y1, my1) - min(y0, my0)) <= 2.35 * med_h
            if same_col and v_gap <= 0.65 * med_h and tall_ok and (one_small or ov >= 0.60 * min_w):
                m[0] = min(mx0, x0)
                m[1] = min(my0, y0)
                m[2] = max(mx1, x1)
                m[3] = max(my1, y1)
                mids.extend(ids)
                placed = True
                break
        if not placed:
            merged.append(item)

    merged.sort(key=lambda m: (m[0], 0.5 * (m[0] + m[2])))
    out = []
    for x0, y0, x1, y1, ids in merged:
        w1, h1 = x1 - x0, y1 - y0
        if w1 < 3 or h1 < 4:
            continue
        mask = np.isin(lab[y0:y1, x0:x1], ids).astype(np.uint8) * 255
        out.append({
            "x": x_off + x0,
            "y": y_off + y0,
            "w": w1,
            "h": h1,
            "mask": mask,
        })
    return out


def make_2ch_patch(
    gray: np.ndarray,
    cc: dict[str, Any],
    med_h: float,
    line_y0: int,
    line_y1: int,
    out_size: int = 40,
) -> tuple[np.ndarray, np.ndarray]:
    """Build DPI-independent 2-channel 40x40 uint8 patch + 6-float geometry vector.

    Channel 0: isolated CC bitmap scaled relative to page `med_h` (so 1.0*med_h -> 18px)
               and centered in 40x40 (preserving true relative size!).
    Channel 1: unmasked inverted grayscale crop of a 2.4*med_h square centered on the glyph,
               resized to 40x40 (showing baseline, neighboring glyphs, accents, primes, subscripts).
    """
    H, W = gray.shape
    x, y, w1, h1 = cc["x"], cc["y"], cc["w"], cc["h"]
    mask = cc["mask"]
    med_h = max(10.0, float(med_h))

    # Channel 0: fixed page-relative scale (18 px per med_h), clamped only if huge
    scale = 18.0 / med_h
    tw = max(1, int(round(w1 * scale)))
    th = max(1, int(round(h1 * scale)))
    if max(tw, th) > out_size - 2:
        shrink = (out_size - 2) / float(max(tw, th))
        tw = max(1, int(round(tw * shrink)))
        th = max(1, int(round(th * shrink)))
    # Use grayscale ink intensity inside mask rather than hard binary to preserve antialiasing/stroke weight
    raw_sub = gray[y : y + h1, x : x + w1]
    bg = float(np.percentile(gray[max(0, y - 8) : min(H, y + h1 + 8), max(0, x - 8) : min(W, x + w1 + 8)], 90))
    inv_sub = np.clip((bg - raw_sub.astype(np.float32)) / max(40.0, bg * 0.85), 0.0, 1.0)
    iso_ink = (inv_sub * (mask > 0).astype(np.float32) * 255.0).astype(np.uint8)
    resized_iso = cv2.resize(iso_ink, (tw, th), interpolation=cv2.INTER_AREA)
    ch0 = np.zeros((out_size, out_size), dtype=np.uint8)
    oy = (out_size - th) // 2
    ox = (out_size - tw) // 2
    ch0[oy : oy + th, ox : ox + tw] = resized_iso

    # Channel 1: unmasked 2.4*med_h context square centered on glyph center
    half = int(round(1.20 * med_h))
    cx = x + w1 // 2
    cy = y + h1 // 2
    # Pad with local background if near image border
    win = np.full((2 * half, 2 * half), int(min(255, max(180, bg))), dtype=np.uint8)
    sy0, sy1 = max(0, cy - half), min(H, cy + half)
    sx0, sx1 = max(0, cx - half), min(W, cx + half)
    dy0, dx0 = sy0 - (cy - half), sx0 - (cx - half)
    win[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = gray[sy0:sy1, sx0:sx1]
    inv_win = np.clip((bg - win.astype(np.float32)) / max(40.0, bg * 0.85), 0.0, 1.0)
    ch1 = cv2.resize((inv_win * 255.0).astype(np.uint8), (out_size, out_size), interpolation=cv2.INTER_AREA)

    lh = max(1.0, float(line_y1 - line_y0))
    ink_mean = float(ch0.mean()) / 255.0
    geo = np.array([
        min(w1 / med_h, 4.0),
        min(h1 / med_h, 4.0),
        min(w1 / max(1.0, float(h1)), 4.0),
        float(np.clip((y - line_y0) / lh, -1.0, 2.0)),
        float(np.clip((y + h1 - line_y0) / lh, -1.0, 2.0)),
        ink_mean,
    ], dtype=np.float32)

    patch = np.stack([ch0, ch1], axis=0)  # [2, 40, 40] uint8
    return patch, geo


def run_tesseract_tsv(gray: np.ndarray, lang: str = "eng") -> list[dict[str, Any]]:
    """Run Tesseract TSV word-box detection on a downscaled copy (fast ~0.35s/page)."""
    H, W = gray.shape
    scale = min(1.0, 1400.0 / max(H, W))
    sm = cv2.resize(gray, (max(32, int(round(W * scale))), max(32, int(round(H * scale)))), interpolation=cv2.INTER_AREA) if scale < 1.0 else gray
    ok_enc, buf = cv2.imencode(".png", sm)
    if not ok_enc:
        return []
    try:
        proc = subprocess.run(
            [TESS_EXE, "stdin", "stdout", "--psm", "6", "-l", lang, "tsv"],
            input=buf.tobytes(),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
        txt = proc.stdout.decode("utf-8", errors="replace")
    except Exception:
        return []

    lines_map: dict[tuple[int, int, int], list[dict[str, Any]]] = collections.defaultdict(list)
    for row in txt.splitlines()[1:]:
        cols = row.split("\t")
        if len(cols) < 12:
            continue
        wtxt = cols[11].strip()
        if not wtxt:
            continue
        try:
            blk, par, ln = int(cols[2]), int(cols[3]), int(cols[4])
            left, top, bw, bh = int(cols[6]), int(cols[7]), int(cols[8]), int(cols[9])
            conf = float(cols[10])
        except ValueError:
            continue
        if bw <= 0 or bh <= 0:
            continue
        lines_map[(blk, par, ln)].append({
            "text": wtxt,
            "x0": int(round(left / scale)),
            "y0": int(round(top / scale)),
            "x1": int(round((left + bw) / scale)),
            "y1": int(round((top + bh) / scale)),
            "conf": conf,
        })

    out_lines = []
    for words in lines_map.values():
        words.sort(key=lambda w: w["x0"])
        y0 = min(w["y0"] for w in words)
        y1 = max(w["y1"] for w in words)
        x0 = min(w["x0"] for w in words)
        x1 = max(w["x1"] for w in words)
        out_lines.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "yc": 0.5 * (y0 + y1), "words": words})
    out_lines.sort(key=lambda ln: ln["yc"])
    return out_lines


def estimate_med_h(bw: np.ndarray, tsv_lines: list[dict[str, Any]]) -> float:
    """Robustly estimate page median body-letter height (x-height/ascender blend)."""
    hs = []
    for ln in tsv_lines:
        for w in ln["words"]:
            if len(re.sub(r"[^A-Za-z]", "", w["text"])) >= 3 and w["conf"] >= 50:
                bh = w["y1"] - w["y0"]
                if 10 <= bh <= 140:
                    hs.append(bh)
    if len(hs) >= 10:
        return float(np.median(hs)) * 0.78  # convert word box height (~ascender+descender) to approx letter height
    # Fallback from connected components
    num, _, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    c_hs = [int(st[i, cv2.CC_STAT_HEIGHT]) for i in range(1, num) if 10 <= st[i, cv2.CC_STAT_HEIGHT] <= 100 and st[i, cv2.CC_STAT_AREA] >= 25]
    return float(np.median(c_hs)) if len(c_hs) >= 20 else 28.0


# ---- Math token extraction for sandwiched inline math ----
_SIMPLE_MATH_TOK_RE = re.compile(
    r"\\(?:omega|varpi|nu|Gamma|delta|partial|alpha|beta|gamma|lambda|mu|phi|varphi|psi|theta|sigma|tau|rho|pi|xi|eta|zeta|chi|epsilon|varepsilon|Delta|Sigma|Omega|Pi|Phi|Psi|Theta|Lambda)"
    r"|\\mathfrak\s*\{([A-Za-z])\}|\\mathfrak\s+([A-Za-z])"
    r"|[A-Za-z0-9]"
    r"|[=+\-(),.;:]"
)


def parse_flat_math_tokens(math_body: str) -> list[str] | None:
    """Parse a 1D inline math span into ordered glyph tokens (left-to-right CCs).

    Allows simple single-glyph subscripts/superscripts like `v_0`, `\\omega_1`, `x^2`
    (since a subscript/superscript sits cleanly to the right of its base glyph in x-order!),
    while rejecting 2D vertically stacked constructs (`\\frac`, `\\sqrt`, `\\sum`, `\\int`,
    `\\overline`, `\\hat`, `\\dot`, `\\begin`, simultaneous `x_i^j` double scripts).
    """
    s = math_body.strip()
    if not s:
        return None
    # Reject 2D vertically stacked constructs or multi-part decorations
    if re.search(
        r"\\(?:frac|tfrac|dfrac|sqrt|sum|prod|int|iint|iiint|lim|overline|bar|hat|tilde|vec|dot|ddot|begin|end|left|right|stackrel|binom|choose|text|mathrm|mathbf|operatorname|mathcal|mathscr|mathbb)\b",
        s,
    ):
        return None
    # Reject simultaneous subscript+superscript on same base (reorders horizontally)
    if ("_" in s and "^" in s) or "'" in s:
        return None
    # Flatten benign spacing & simple single-char sub/superscript braces: `_0` or `_{0}` -> ` 0 `
    s = re.sub(r"\\[,;:! ]|\\q?quad\b", " ", s)
    s = re.sub(r"[_^]\s*\{([A-Za-z0-9])\}", r" \1 ", s)
    s = re.sub(r"[_^]\s*([A-Za-z0-9])", r" \1 ", s)
    # If any complex sub/sup remains, skip
    if "_" in s or "^" in s:
        return None
    # Strip braces around single non-mathfrak tokens only after capturing \mathfrak{X}
    toks = []
    pos = 0
    while pos < len(s):
        if s[pos].isspace():
            pos += 1
            continue
        m = _SIMPLE_MATH_TOK_RE.match(s, pos)
        if not m:
            return None
        g1 = m.group(1) or m.group(2)
        if g1:
            toks.append(f"\\mathfrak{{{g1}}}")
        else:
            tok = m.group(0)
            if tok == r"\varpi":
                tok = r"\omega"
            toks.append(tok)
        pos = m.end()
    # Allow up to 16 tokens for 1D display equations
    return toks if 1 <= len(toks) <= 16 else None


def extract_prose_words_gold(tex: str) -> dict[str, set[str]]:
    """Map accent+u/n-folded key -> set of exact gold word spellings on this page (outside math)."""
    prose = re.sub(r"\\\[.*?\\\]|\\\(.*?\\\)|\$\$.*?\$\$|\$[^$\n]+?\$", " ", tex, flags=re.S)
    prose = re.sub(r"\\(?:Sperr|emph|textit|textbf|textsc)\{([^{}]*)\}", r" \1 ", prose)
    prose = re.sub(r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?", " ", prose)
    by_fold: dict[str, set[str]] = collections.defaultdict(set)
    for m in re.finditer(r"\b([A-Za-zÀ-ÖØ-öø-ÿ]{3,})\b", prose):
        w = m.group(1)
        fk = fold_for_anchor(w)
        if len(fk) >= 3:
            by_fold[fk].add(w)
    return by_fold


def extract_sandwiched_inline_spans(tex: str) -> list[tuple[str, list[str], str]]:
    """Find (left_prose_word, flat_math_tokens, right_prose_word) triples in gold .tex.

    Also merges adjacent comma/semicolon-separated inline spans like `\\(u_0\\), \\(v_0\\), \\(w_0\\)`
    and captures standalone Italian/French 1-letter `è` between two prose words.
    """
    clean = re.sub(r"\\(?:Sperr|emph|textit|textbf|textsc)\{([^{}]*)\}", r"\1", tex)
    # Merge adjacent `\(A\), \(B\)` -> `\(A, B\)` so comma-separated variable lists anchor cleanly!
    clean = re.sub(r"\\\)\s*([,;])\s*\\\(", r"\1 ", clean)
    out = []
    # Match: word [optional punct/space] \( math \) [optional punct/space] word
    pat = re.compile(
        r"\b([A-Za-zÀ-ÖØ-öø-ÿ]{2,})[,;:\s]{1,6}\\\(([^\n]{1,90}?)\\\)[,;:.?\s]{1,6}([A-Za-zÀ-ÖØ-öø-ÿ]{2,})\b"
    )
    for m in pat.finditer(clean):
        wl, mb, wr = m.group(1), m.group(2), m.group(3)
        if r"\)" in mb or r"\(" in mb:
            continue
        toks = parse_flat_math_tokens(mb)
        if toks:
            out.append((fold_for_anchor(wl), toks, fold_for_anchor(wr)))
    return out


def extract_display_1d_equations(tex: str) -> list[tuple[set[str], list[str], set[str]]]:
    """Extract 1D display equations `\\[ ... \\]` along with anchor prose words immediately before & after."""
    clean = re.sub(r"\\(?:Sperr|emph|textit|textbf|textsc)\{([^{}]*)\}", r"\1", tex)
    out = []
    for m in re.finditer(r"\\\[([^\]]{1,180}?)\\\]", clean, flags=re.S):
        body = m.group(1).strip()
        # Strip trailing \tag{...} before parsing
        body = re.sub(r"\\tag\*?\{[^{}]*\}", "", body).strip()
        if "\n" in body or r"\\" in body:
            continue
        toks = parse_flat_math_tokens(body)
        if not toks or len(toks) > 16:
            continue
        pre_txt = clean[max(0, m.start() - 180) : m.start()]
        post_txt = clean[m.end() : min(len(clean), m.end() + 180)]
        pre_txt = re.sub(r"\\\(.*?\\\)|\\\[.*?\\\]", " ", pre_txt, flags=re.S)
        post_txt = re.sub(r"\\\(.*?\\\)|\\\[.*?\\\]", " ", post_txt, flags=re.S)
        pre_w = {fold_for_anchor(w) for w in re.findall(r"\b[A-Za-zÀ-ÖØ-öø-ÿ]{4,}\b", pre_txt)[-8:] if len(fold_for_anchor(w)) >= 4}
        post_w = {fold_for_anchor(w) for w in re.findall(r"\b[A-Za-zÀ-ÖØ-öø-ÿ]{4,}\b", post_txt)[:8] if len(fold_for_anchor(w)) >= 4}
        if pre_w and post_w:
            out.append((pre_w, toks, post_w))
    return out


def extract_standalone_e_grave(tex: str) -> list[tuple[str, str]]:
    """Find (left_word, right_word) around standalone Italian `è` in prose."""
    prose = re.sub(r"\\\[.*?\\\]|\\\(.*?\\\)", " ", tex, flags=re.S)
    prose = re.sub(r"\\(?:Sperr|emph|textit|textbf|textsc)\{([^{}]*)\}", r"\1", prose)
    out = []
    for m in re.finditer(r"\b([A-Za-zÀ-ÖØ-öø-ÿ]{3,})\s+è\s+([A-Za-zÀ-ÖØ-öø-ÿ]{3,})\b", prose):
        out.append((fold_for_anchor(m.group(1)), fold_for_anchor(m.group(2))))
    return out


def _tok_wanted(tok: str, math_targets: set[str]) -> bool:
    if tok in math_targets:
        return True
    if "__MATHFRAK__" in math_targets and tok.startswith("\\mathfrak{"):
        return True
    return False


def harvest_page(
    page_id: str,
    img_path: str,
    tex_path: str,
    prose_targets: set[str],
    math_targets: set[str],
    tess_lang: str = "eng",
) -> list[dict[str, Any]]:
    """Harvest high-purity 2-channel glyph crops from a single (scan, gold_tex) page."""
    gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return []
    tex = Path(tex_path).read_text(encoding="utf-8", errors="ignore")
    H, W = gray.shape
    bw = binarize_page(gray)
    tsv_lines = run_tesseract_tsv(gray, lang=tess_lang)
    if not tsv_lines:
        return []
    med_h = estimate_med_h(bw, tsv_lines)

    samples: list[dict[str, Any]] = []

    # ---- 1. Exact prose word-box harvest (ZERO Tesseract label bias on target chars!) ----
    if prose_targets:
        gold_words = extract_prose_words_gold(tex)
        for ln in tsv_lines:
            ly0, ly1 = ln["y0"], ln["y1"]
            for w in ln["words"]:
                if w["conf"] < 55:
                    continue
                raw_w = re.sub(r"^[^A-Za-zÀ-ÖØ-öø-ÿ]+|[^A-Za-zÀ-ÖØ-öø-ÿ]+$", "", w["text"])
                if len(raw_w) < 3:
                    continue
                fk = fold_for_anchor(raw_w)
                cands = gold_words.get(fk)
                if not cands or len(cands) != 1:
                    continue  # require unambiguous unique spelling on page!
                gw = next(iter(cands))
                if len(gw) != len(raw_w):
                    continue
                # Quick check: does gold word contain any target char?
                if not any(ch in prose_targets for ch in gw):
                    continue
                # Also reject common ligatures (fi, fl, ff, st, tz, ch, ck, ß) that merge CCs
                if any(lig in gw.lower() for lig in ("fi", "fl", "ff", "ß")):
                    continue
                x0 = max(0, w["x0"] - 3)
                y0 = max(0, w["y0"] - int(0.45 * med_h))
                x1 = min(W, w["x1"] + 3)
                y1 = min(H, w["y1"] + int(0.30 * med_h))
                ccs = merge_vertical_components(bw[y0:y1, x0:x1], x0, y0, med_h)
                # Filter out tiny stray punctuation/specks outside core word height
                ccs = [c for c in ccs if c["h"] >= 0.42 * med_h and c["w"] >= 0.12 * med_h]
                if len(ccs) != len(gw):
                    continue  # strict 1-to-1 CC match guarantees exact character localization!
                for ch, cc in zip(gw, ccs):
                    if ch in prose_targets:
                        patch, geo = make_2ch_patch(gray, cc, med_h, ly0, ly1)
                        samples.append({
                            "page_id": page_id,
                            "label": f"prose:{ch}",
                            "kind": "prose",
                            "word": gw,
                            "box": [cc["x"], cc["y"], cc["w"], cc["h"]],
                            "patch": patch,
                            "geo": geo,
                        })

    # ---- 1b. Standalone Italian `è` between two anchored prose words ----
    if "è" in prose_targets:
        eg_pairs = set(extract_standalone_e_grave(tex))
        if eg_pairs:
            for ln in tsv_lines:
                ly0, ly1 = ln["y0"], ln["y1"]
                ws = ln["words"]
                folds = [fold_for_anchor(re.sub(r"^[^A-Za-zÀ-ÖØ-öø-ÿ]+|[^A-Za-zÀ-ÖØ-öø-ÿ]+$", "", w["text"])) for w in ws]
                for i in range(len(ws) - 2):
                    if (folds[i], folds[i + 2]) in eg_pairs and ws[i]["conf"] >= 55 and ws[i + 2]["conf"] >= 55:
                        sx0, sx1 = ws[i]["x1"] + 1, ws[i + 2]["x0"] - 1
                        if 5 <= sx1 - sx0 <= int(3.0 * med_h):
                            sy0, sy1 = max(0, ly0 - int(0.45 * med_h)), min(H, ly1 + int(0.35 * med_h))
                            ccs = merge_vertical_components(bw[sy0:sy1, sx0:sx1], sx0, sy0, med_h)
                            ccs = [c for c in ccs if c["h"] >= 0.45 * med_h and c["w"] >= 0.14 * med_h]
                            if len(ccs) == 1:
                                patch, geo = make_2ch_patch(gray, ccs[0], med_h, ly0, ly1)
                                samples.append({
                                    "page_id": page_id,
                                    "label": "prose:è",
                                    "kind": "standalone_e_grave",
                                    "word": "è",
                                    "box": [ccs[0]["x"], ccs[0]["y"], ccs[0]["w"], ccs[0]["h"]],
                                    "patch": patch,
                                    "geo": geo,
                                })

    # ---- 2. Sandwiched inline math harvest (ZERO Tesseract guessing on math symbols!) ----
    if math_targets:
        spans = extract_sandwiched_inline_spans(tex)
        if spans:
            span_map: dict[tuple[str, str], list[list[str]]] = collections.defaultdict(list)
            for wl, toks, wr in spans:
                if len(toks) <= 10 and any(_tok_wanted(t, math_targets) for t in toks):
                    span_map[(wl, wr)].append(toks)
            unique_spans = {k: v[0] for k, v in span_map.items() if len(v) == 1}

            for ln in tsv_lines:
                ly0, ly1 = ln["y0"], ln["y1"]
                ws = ln["words"]
                folds = [fold_for_anchor(re.sub(r"^[^A-Za-zÀ-ÖØ-öø-ÿ]+|[^A-Za-zÀ-ÖØ-öø-ÿ]+$", "", w["text"])) for w in ws]
                n_w = len(ws)
                for i in range(n_w):
                    if len(folds[i]) < 2 or ws[i]["conf"] < 50:
                        continue
                    for j in range(i + 1, min(n_w, i + 9)):
                        if len(folds[j]) < 2 or ws[j]["conf"] < 50:
                            continue
                        toks = unique_spans.get((folds[i], folds[j]))
                        if toks is None:
                            continue
                        sx0 = ws[i]["x1"] + 1
                        sx1 = ws[j]["x0"] - 1
                        if sx1 - sx0 < 6 or sx1 - sx0 > int(med_h * (len(toks) * 4.0 + 6)):
                            continue
                        sy0 = max(0, ly0 - int(0.45 * med_h))
                        sy1 = min(H, ly1 + int(0.45 * med_h))
                        ccs = merge_vertical_components(bw[sy0:sy1, sx0:sx1], sx0, sy0, med_h)
                        non_punct_toks = [t for t in toks if t not in {",", ".", ";", ":", "-"}]
                        main_ccs = [c for c in ccs if c["h"] >= 0.36 * med_h and c["w"] >= 0.12 * med_h and not (c["h"] < 0.48 * med_h and c["w"] < 0.25 * med_h)]
                        if len(main_ccs) != len(non_punct_toks):
                            continue
                        for tok, cc in zip(non_punct_toks, main_ccs):
                            if _tok_wanted(tok, math_targets):
                                patch, geo = make_2ch_patch(gray, cc, med_h, ly0, ly1)
                                samples.append({
                                    "page_id": page_id,
                                    "label": f"math:{tok}",
                                    "kind": "math_sandwich",
                                    "word": " ".join(toks),
                                    "box": [cc["x"], cc["y"], cc["w"], cc["h"]],
                                    "patch": patch,
                                    "geo": geo,
                                })

        # ---- 2b. Clean 1D display equations sandwiched between two anchored prose lines ----
        disp_eqs = extract_display_1d_equations(tex)
        if disp_eqs:
            line_word_sets = [
                {fold_for_anchor(re.sub(r"^[^A-Za-zÀ-ÖØ-öø-ÿ]+|[^A-Za-zÀ-ÖØ-öø-ÿ]+$", "", w["text"])) for w in ln["words"] if w["conf"] >= 50}
                for ln in tsv_lines
            ]
            for pre_w, toks, post_w in disp_eqs:
                if not any(_tok_wanted(t, math_targets) for t in toks):
                    continue
                # Find tightest pair of prose lines (li_pre < li_post) matching pre_w and post_w
                pre_cands = [li for li, ws in enumerate(line_word_sets) if len(ws & pre_w) >= 2]
                post_cands = [li for li, ws in enumerate(line_word_sets) if len(ws & post_w) >= 2]
                if not pre_cands or not post_cands:
                    continue
                best_pair = None
                best_gap = 10**9
                for a in pre_cands:
                    for b in post_cands:
                        if 0 < b - a <= 4:
                            gap = tsv_lines[b]["y0"] - tsv_lines[a]["y1"]
                            if int(1.2 * med_h) <= gap <= int(6.5 * med_h) and gap < best_gap:
                                best_gap = gap
                                best_pair = (a, b)
                if best_pair is None:
                    continue
                ya = tsv_lines[best_pair[0]]["y1"] + 2
                yb = tsv_lines[best_pair[1]]["y0"] - 2
                if yb - ya < int(0.8 * med_h):
                    continue
                # Crop centered equation band (exclude outer 12% margins where equation tags `(10)` sit)
                mx0, mx1 = int(0.12 * W), int(0.88 * W)
                band = bw[ya:yb, mx0:mx1]
                # Require single horizontal ink line in band (no multi-line split)
                row_ink = (band > 0).sum(axis=1) > 2
                ys_ink = np.flatnonzero(row_ink)
                if len(ys_ink) < int(0.45 * med_h) or (ys_ink[-1] - ys_ink[0]) > int(2.6 * med_h):
                    continue
                ccs = merge_vertical_components(band, mx0, ya, med_h)
                non_punct_toks = [t for t in toks if t not in {",", ".", ";", ":", "-"}]
                main_ccs = [c for c in ccs if c["h"] >= 0.36 * med_h and c["w"] >= 0.12 * med_h and not (c["h"] < 0.48 * med_h and c["w"] < 0.25 * med_h)]
                if len(main_ccs) != len(non_punct_toks):
                    continue
                ly0_d, ly1_d = ya + int(ys_ink[0]), ya + int(ys_ink[-1]) + 1
                for tok, cc in zip(non_punct_toks, main_ccs):
                    if _tok_wanted(tok, math_targets):
                        patch, geo = make_2ch_patch(gray, cc, med_h, ly0_d, ly1_d)
                        samples.append({
                            "page_id": page_id,
                            "label": f"math:{tok}",
                            "kind": "display_1d",
                            "word": " ".join(toks),
                            "box": [cc["x"], cc["y"], cc["w"], cc["h"]],
                            "patch": patch,
                            "geo": geo,
                        })

    # ---- 1c. Standalone Roman numerals I, II, III and exact multi-digit numbers (0-9) ----
    if "I" in prose_targets:
        roman_gold = set(re.findall(r"(?<![A-Za-z])(I{1,3}|IV|VI{1,3}|IX)(?![A-Za-z])", re.sub(r"\\[A-Za-z]+", " ", tex)))
        if roman_gold:
            for ln in tsv_lines:
                ly0, ly1 = ln["y0"], ln["y1"]
                for w in ln["words"]:
                    if w["conf"] < 65:
                        continue
                    tok = w["text"].strip(".,;:()[]")
                    if tok not in roman_gold:
                        continue
                    x0, x1 = max(0, w["x0"] - 3), min(W, w["x1"] + 3)
                    y0, y1 = max(0, w["y0"] - int(0.35 * med_h)), min(H, w["y1"] + int(0.30 * med_h))
                    ccs = merge_vertical_components(bw[y0:y1, x0:x1], x0, y0, med_h)
                    ccs = [c for c in ccs if c["h"] >= 0.55 * med_h and c["w"] >= 0.12 * med_h]
                    if len(ccs) == len(tok):
                        for ch, cc in zip(tok, ccs):
                            if ch == "I":
                                patch, geo = make_2ch_patch(gray, cc, med_h, ly0, ly1)
                                samples.append({
                                    "page_id": page_id,
                                    "label": "prose:I",
                                    "kind": "roman_num",
                                    "word": tok,
                                    "box": [cc["x"], cc["y"], cc["w"], cc["h"]],
                                    "patch": patch,
                                    "geo": geo,
                                })

    # ---- 2c. One-sided unique prose anchor for single-token inline math (captures line wraps/ends!) ----
    if math_targets:
        clean_tex = re.sub(r"\\(?:Sperr|emph|textit|textbf|textsc)\{([^{}]*)\}", r"\1", tex)
        # Count prose words on page to find unique len>=4 anchor words
        prose_only = re.sub(r"\\\[.*?\\\]|\\\(.*?\\\)", " ", clean_tex, flags=re.S)
        w_cnt = collections.Counter(fold_for_anchor(w) for w in re.findall(r"\b[A-Za-zÀ-ÖØ-öø-ÿ]{4,}\b", prose_only))
        # Pattern: unique_word \( single_sym \)  OR  \( single_sym \) unique_word
        after_map: dict[str, str] = {}
        before_map: dict[str, str] = {}
        for m in re.finditer(r"\b([A-Za-zÀ-ÖØ-öø-ÿ]{4,})[,;:\s]{1,5}\\\(([^\n]{1,28}?)\\\)", clean_tex):
            fk = fold_for_anchor(m.group(1))
            if w_cnt[fk] != 1:
                continue
            toks = parse_flat_math_tokens(m.group(2))
            if toks and len(toks) == 1 and _tok_wanted(toks[0], math_targets):
                after_map[fk] = toks[0]
        for m in re.finditer(r"\\\(([^\n]{1,28}?)\\\)[,;:\s]{1,5}([A-Za-zÀ-ÖØ-öø-ÿ]{4,})\b", clean_tex):
            fk = fold_for_anchor(m.group(2))
            if w_cnt[fk] != 1:
                continue
            toks = parse_flat_math_tokens(m.group(1))
            if toks and len(toks) == 1 and _tok_wanted(toks[0], math_targets):
                before_map[fk] = toks[0]

        seen_boxes = {tuple(s["box"]) for s in samples}
        for ln in tsv_lines:
            ly0, ly1 = ln["y0"], ln["y1"]
            ws = ln["words"]
            folds = [fold_for_anchor(re.sub(r"^[^A-Za-zÀ-ÖØ-öø-ÿ]+|[^A-Za-zÀ-ÖØ-öø-ÿ]+$", "", w["text"])) for w in ws]
            for i, w in enumerate(ws):
                if w["conf"] < 60:
                    continue
                fk = folds[i]
                if fk in after_map and i + 1 < len(ws):
                    nxt = ws[i + 1]
                    if len(nxt["text"].strip(".,;:")) <= 3 and (nxt["x0"] - w["x1"]) <= int(2.5 * med_h):
                        sx0, sx1 = max(0, nxt["x0"] - 3), min(W, nxt["x1"] + 3)
                        sy0, sy1 = max(0, ly0 - int(0.45 * med_h)), min(H, ly1 + int(0.45 * med_h))
                        ccs = merge_vertical_components(bw[sy0:sy1, sx0:sx1], sx0, sy0, med_h)
                        ccs = [c for c in ccs if c["h"] >= 0.44 * med_h and c["w"] >= 0.14 * med_h]
                        if len(ccs) == 1 and (ccs[0]["x"], ccs[0]["y"], ccs[0]["w"], ccs[0]["h"]) not in seen_boxes:
                            seen_boxes.add((ccs[0]["x"], ccs[0]["y"], ccs[0]["w"], ccs[0]["h"]))
                            patch, geo = make_2ch_patch(gray, ccs[0], med_h, ly0, ly1)
                            samples.append({
                                "page_id": page_id,
                                "label": f"math:{after_map[fk]}",
                                "kind": "oneside_after",
                                "word": f"{w['text']} {after_map[fk]}",
                                "box": [ccs[0]["x"], ccs[0]["y"], ccs[0]["w"], ccs[0]["h"]],
                                "patch": patch,
                                "geo": geo,
                            })
                if fk in before_map and i - 1 >= 0:
                    prv = ws[i - 1]
                    if len(prv["text"].strip(".,;:")) <= 3 and (w["x0"] - prv["x1"]) <= int(2.5 * med_h):
                        sx0, sx1 = max(0, prv["x0"] - 3), min(W, prv["x1"] + 3)
                        sy0, sy1 = max(0, ly0 - int(0.45 * med_h)), min(H, ly1 + int(0.45 * med_h))
                        ccs = merge_vertical_components(bw[sy0:sy1, sx0:sx1], sx0, sy0, med_h)
                        ccs = [c for c in ccs if c["h"] >= 0.44 * med_h and c["w"] >= 0.14 * med_h]
                        if len(ccs) == 1 and (ccs[0]["x"], ccs[0]["y"], ccs[0]["w"], ccs[0]["h"]) not in seen_boxes:
                            seen_boxes.add((ccs[0]["x"], ccs[0]["y"], ccs[0]["w"], ccs[0]["h"]))
                            patch, geo = make_2ch_patch(gray, ccs[0], med_h, ly0, ly1)
                            samples.append({
                                "page_id": page_id,
                                "label": f"math:{before_map[fk]}",
                                "kind": "oneside_before",
                                "word": f"{before_map[fk]} {w['text']}",
                                "box": [ccs[0]["x"], ccs[0]["y"], ccs[0]["w"], ccs[0]["h"]],
                                "patch": patch,
                                "geo": geo,
                            })

    # ---- 3. Also harvest exact verified numbers (`0`..`9`) from tags & gold-matched numeric tokens ----
    if any(d in math_targets for d in "0123456789"):
        gold_nums = set(re.findall(r"(?<!\d)(\d{1,5})(?!\d)", tex))
        if gold_nums:
            seen_boxes = {tuple(s["box"]) for s in samples}
            for ln in tsv_lines:
                ly0, ly1 = ln["y0"], ln["y1"]
                for w in ln["words"]:
                    if w["conf"] < 65:
                        continue
                    raw = w["text"].strip()
                    m = re.fullmatch(r"(\(?)(\d{1,5})([).,;:]?)", raw)
                    if not m or m.group(2) not in gold_nums:
                        continue
                    num_s = m.group(2)
                    if not any(ch in math_targets for ch in num_s):
                        continue
                    # Require at least 2 digits OR parenthesized equation tag `(N)` for zero-ambiguity matching
                    if len(num_s) == 1 and not (m.group(1) == "(" and m.group(3) == ")"):
                        continue
                    x0 = max(0, w["x0"] - 3)
                    y0 = max(0, w["y0"] - int(0.35 * med_h))
                    x1 = min(W, w["x1"] + 3)
                    y1 = min(H, w["y1"] + int(0.30 * med_h))
                    ccs = merge_vertical_components(bw[y0:y1, x0:x1], x0, y0, med_h)
                    ccs = [c for c in ccs if c["h"] >= 0.45 * med_h and c["w"] >= 0.12 * med_h]
                    has_lp = 1 if m.group(1) == "(" else 0
                    has_rp = 1 if m.group(3) == ")" else 0
                    if len(ccs) == len(num_s) + has_lp + has_rp:
                        digit_ccs = ccs[has_lp : len(ccs) - has_rp if has_rp else len(ccs)]
                        for ch, cc in zip(num_s, digit_ccs):
                            if ch in math_targets and (cc["x"], cc["y"], cc["w"], cc["h"]) not in seen_boxes:
                                seen_boxes.add((cc["x"], cc["y"], cc["w"], cc["h"]))
                                patch, geo = make_2ch_patch(gray, cc, med_h, ly0, ly1)
                                samples.append({
                                    "page_id": page_id,
                                    "label": f"math:{ch}",
                                    "kind": "gold_num",
                                    "word": raw,
                                    "box": [cc["x"], cc["y"], cc["w"], cc["h"]],
                                    "patch": patch,
                                    "geo": geo,
                                })

    return samples
