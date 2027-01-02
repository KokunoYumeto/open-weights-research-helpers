r"""Zero-VRAM CPU Post-OCR Volume Auditor powered by Wave 1 Specialist Vision CNNs (CC0-1.0).

Sweeps every transcribed page of a volume (JP2 zip or page-PNG dir + `.tex` dir) using our
trained 3-fold Round-2 specialist CNN ensembles (~2 MB/fold, CPU-only, 0 MiB VRAM) to catch
real OCR/transcription errors at $0 API cost:
  1. `accent_eu_v1`           : catches French/Italian `é` <-> `è` <-> `e` accent flips (p >= 0.96).
  2. `turn_un_iso_v1`         : catches `u` <-> `n` misreads and original turned metal type (p >= 0.96).
  3. `cauchy_didot_0o_iso_v1` : verifies every isolated math `o` candidate (e.g. `= o`, `o/o`, `, o,`)
                                against Gauthier-Villars oldstyle `0` vs Roman `o`.
  4. `partial_delta_d_v22`    : verifies derivative fraction bars (`--math-deriv`, `\partial`/`\delta`/`d`;
                                falls back cleanly to `v21` -> `v2` if absent).
  5. `cauchy_didot_vw_greek_v1`: catches 1882 Gauthier-Villars Didot italic `v -> \nu` and `w -> \omega`
                                misreads (`--didot-vw`, 1-ch isolated ink).
  6. `fraktur_vs_roman_v2`    : cross-publisher (EN/DE/FR) missed Fraktur (`\mathfrak{A-Za-z}`) and
                                script (`\mathcal{E}`) detector on pages where `.tex` has zero
                                `\mathfrak`/`\mathcal`/`\mathscr` (`--fraktur`, peak-normalized 1-ch
                                isolated ink, exact 3-fold early-exit, falls back to `v1` if absent).

Outputs:
  - `specialist_cnn_audit.json`      : full structured audit ledger
  - `specialist_cnn_audit_sheet.png` : zoomed 1:1 visual verification contact sheet of flagged catches

Usage:
  python -I -B audit_transcribed_volume.py --source VOLUME_JP2.zip --tex-dir PAGES_TEX_DIR --out-dir AUDIT_OUT [--didot-0o] [--workers 6]

License: CC0 1.0 Universal (Public Domain Dedication).
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import io
import json
import os
import re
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
import extract as E
import harvest_wave2_math as H2
import oof_trainer as T

MODELS_ROOT = KIT_DIR.parent / "models"

ACCENT_MAP = {"é": "e_acute", "è": "e_grave", "e": "e_plain"}
ACCENT_REV = {v: k for k, v in ACCENT_MAP.items()}


IMG_EXTS = (".jp2", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp")


def _load_page_gray(source: Path, page_num: int, img_list: list[str] | None) -> np.ndarray | None:
    if img_list is not None:
        if not (1 <= page_num <= len(img_list)):
            return None
        try:
            with zipfile.ZipFile(source) as zf:
                raw = zf.read(img_list[page_num - 1])
            return np.asarray(Image.open(io.BytesIO(raw)).convert("L"))
        except Exception:
            return None
    # Directory of page images (`p0001.{png,jpg,...}` or `0001.{png,jpg,...}`)
    for ext in IMG_EXTS:
        for cand in (source / f"p{page_num:04d}{ext}", source / f"{page_num:04d}{ext}"):
            if cand.exists():
                return cv2.imread(str(cand), cv2.IMREAD_GRAYSCALE)
    return None


def _iter_balanced_fracs(tex: str):
    """Yield (num, den) for every \\frac/\\dfrac/\\tfrac with arbitrary nested braces."""
    i, n = 0, len(tex)
    pat = re.compile(r"\\(?:d|t)?frac\b")
    while True:
        m = pat.search(tex, i)
        if not m:
            break
        pos = m.end()
        args: list[str] = []
        ok = True
        for _ in range(2):
            while pos < n and tex[pos].isspace():
                pos += 1
            if pos >= n or tex[pos] != "{":
                ok = False
                break
            depth, start = 0, pos + 1
            while pos < n:
                ch = tex[pos]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        args.append(tex[start:pos])
                        pos += 1
                        break
                pos += 1
            else:
                ok = False
                break
        if ok and len(args) == 2:
            yield args[0].strip(), args[1].strip()
        i = m.end()


def _deriv_op_of(expr: str) -> str | None:
    s = re.sub(r"^\\(?:mathrm|operatorname|text)\{([^{}]+)\}", r"\1", expr.lstrip())
    if re.match(r"^\\partial\b", s):
        return "partial"
    if re.match(r"^\\delta\b", s):
        return "delta"
    if re.match(r"^d(?!(?:et|iv|im|eg|ist|ot|ots|elta|er|es|ie|as|em|en|el|al|am)\b)(?:[^A-Za-z]|[A-Za-z]{1,2}(?![A-Za-z]))", s):
        return "math_d"
    return None


def _count_tex_deriv_fracs(tex: str) -> tuple[dict[str, int], list[str]]:
    counts = {"partial": 0, "delta": 0, "math_d": 0}
    examples: list[str] = []
    for num, den in _iter_balanced_fracs(tex):
        n_op, d_op = _deriv_op_of(num), _deriv_op_of(den)
        # Also match integral-differential denominators such as `\frac{dx}{\int Xds}` (Mobius V03 p0417/p0423)
        if d_op is None and n_op == "math_d" and re.search(r"\\int\b", den) and re.search(r"d[A-Za-z](?![A-Za-z])", den):
            d_op = "math_d"
        if n_op or d_op:
            if len(examples) < 6:
                examples.append(f"\\frac{{{num[:24]}}}{{{den[:24]}}}".replace("\n", " "))
            if n_op == d_op and n_op is not None:
                counts[n_op] += 1
    return counts, examples


def _word_alignment_clean(gw: str, ccs: list[dict], med_h: float, raw_w: str, wt: str) -> bool:
    """Reject shifted 1-to-1 CC alignments caused by merged letter pairs, split `m`, or edge punctuation CCs."""
    if len(ccs) != len(gw):
        return False
    if wt != raw_w:
        if wt[-1] in ",.;:)!?'" and (ccs[-1]["h"] < 0.62 * med_h or ccs[-1]["w"] < 0.30 * med_h):
            return False
        if wt[0] in "([\"'„“" and (ccs[0]["h"] < 0.62 * med_h or ccs[0]["w"] < 0.30 * med_h):
            return False
    for ch, cc in zip(gw, ccs):
        if ch.islower() and ch not in ("m", "w") and cc["w"] > 1.38 * med_h:
            return False
        if ch == "m" and cc["w"] < 0.78 * med_h:
            return False
        if ch in ("i", "l") and cc["w"] > 0.95 * med_h:
            return False
    return True


def _extract_page_candidates(args: tuple) -> dict[str, Any]:
    """CPU worker: extracts prose accent, prose u/n, isolated-math-o, derivative-fraction, Didot v/w, and Fraktur candidates."""
    T.set_below_normal_priority()
    page_num, source_s, tex_s, jp2_name, check_didot_0o, check_math_deriv, check_didot_vw, skip_prose = args[:8]
    check_fraktur = bool(args[8]) if len(args) > 8 else False
    tex_p = Path(tex_s)
    tex = tex_p.read_text(encoding="utf-8", errors="ignore")
    if len(tex.strip()) < 40:
        return {"page": page_num, "skipped": True}

    tex_deriv_counts, tex_deriv_examples = _count_tex_deriv_fracs(tex) if check_math_deriv else ({"partial": 0, "delta": 0, "math_d": 0}, [])
    has_any_frac = bool(re.search(r"\\(?:d|t)?frac\s*\{", tex)) if check_math_deriv else False
    has_math = bool(re.search(r"\\\(|\\\[|\$", tex))
    # Only audit real math body pages (skips marbled endpapers, title/stamp flyleaves, and Google Books Color Charts!)
    run_fraktur_page = bool(
        check_fraktur and has_math and len(tex.strip()) >= 200 and "Color Chart" not in tex
        and not re.search(r"\\(?:mathfrak|mathcal|mathscr)(?:\{[A-Za-z]\}|\s+[A-Za-z]\b)", tex)
    )

    vw_meta = None
    if check_didot_vw:
        mb = " ".join(re.findall(r"\\\(.*?\\\)|\\\[.*?\\\]", tex, flags=re.S))
        mb_c = re.sub(r"\\[A-Za-z]+", " ", mb)
        cn = len(re.findall(r"\\nu\b", tex))
        co = len(re.findall(r"\\omega\b", tex))
        mv = len(re.findall(r"(?<![A-Za-z])v(?![A-Za-z])", mb_c))
        mw = len(re.findall(r"(?<![A-Za-z])w(?![A-Za-z])", mb_c))
        if cn > 0 or co > 0:
            vw_meta = {"tex_nu": cn, "tex_omega": co, "tex_v": mv, "tex_w": mw}

    math_o_contexts = []
    if check_didot_0o:
        for mb in re.findall(r"\\\(.*?\\\)|\\\[.*?\\\]", tex, flags=re.S):
            # Strip prose-inside-math (`\text{...}`, `\textrm{...}`, `\mbox{...}`), equation tags (`\tag{o}`, `\tag{\(o''\)}`),
            # primed alphabetical labels (`o'`, `o''`, `(o'')`), French ordinals (`1\textsuperscript{o}`, `1^{\text{o}}`,
            # `2^{\mathrm{o}}`, `4^{o}`, `3^o`), and styled `\mathfrak{o}` before scanning for isolated math `o`
            # (preserving `e^{o}`, `F(o)`, `= o`, etc.).
            cleaned = re.sub(r"\\tag\s*\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", " ", mb)
            cleaned = re.sub(r"\\textsuperscript\s*\{\s*o\s*\}", " ", cleaned)
            cleaned = re.sub(r"\\(?:text|textrm|mbox)\s*\{[^{}]*\}", " ", cleaned)
            cleaned = re.sub(r"\^\s*\{\s*\\(?:text|mathrm|rm|textrm)\s*\{\s*o\s*\}\s*\}", " ", cleaned)
            cleaned = re.sub(r"(?<=[0-9])\s*\^\s*\{\s*o\s*\}|(?<=[0-9])\s*\^\s*o(?![A-Za-zÀ-ÖØ-öø-ÿ])", " ", cleaned)
            cleaned = re.sub(r"\\(?:mathfrak|mathcal|mathscr|mathbb|mathsf|mathbf)\s*\{\s*o\s*\}", " ", cleaned)
            cleaned = re.sub(r"(?<![A-Za-zÀ-ÖØ-öø-ÿ0-9])o\s*(?:'+|\\prime\b|\^\s*\{\s*(?:'+|\\prime)\s*\})", " ", cleaned)
            cleaned = re.sub(r"\\[A-Za-z]+", " ", cleaned)
            for m in re.finditer(r"(?<![A-Za-zÀ-ÖØ-öø-ÿ0-9])o(?![A-Za-zÀ-ÖØ-öø-ÿ0-9])", cleaned):
                ctx = cleaned[max(0, m.start() - 20) : min(len(cleaned), m.end() + 20)].replace("\n", " ").strip()
                math_o_contexts.append(ctx)

    if skip_prose and (not math_o_contexts) and (not has_any_frac) and (vw_meta is None) and (not run_fraktur_page):
        return {"page": page_num, "skipped": True}

    source = Path(source_s)
    if jp2_name is not None:
        try:
            with zipfile.ZipFile(source) as zf:
                gray = np.asarray(Image.open(io.BytesIO(zf.read(jp2_name))).convert("L"))
        except Exception:
            return {"page": page_num, "skipped": True}
    else:
        gray = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            try:
                gray = np.asarray(Image.open(source).convert("L"))
            except Exception:
                return {"page": page_num, "skipped": True}

    H, W = gray.shape
    bw = E.binarize_page(gray)
    tsv_lines = E.run_tesseract_tsv(gray, lang="eng")
    if not tsv_lines:
        return {"page": page_num, "skipped": True}
    med_h = E.estimate_med_h(bw, tsv_lines)

    acc_items = []
    un_items = []
    if not skip_prose:
        # 1. Prose word candidates for accent (`e`/`é`/`è`) and `u`/`n`
        # IMPORTANT: keep separate folding keys so accent checks NEVER collide across u<->n
        # (e.g. 'donc' misread by Tesseract as 'done' must never match 'doué'!) and u/n checks
        # NEVER collide across accents!
        prose_plain = re.sub(r"\\\[.*?\\\]|\\\(.*?\\\)|\$\$.*?\$\$|\$[^$\n]+?\$", " ", tex, flags=re.S)
        prose_plain = re.sub(r"\\(?:Sperr|emph|textit|textbf|textsc)\{([^{}]*)\}", r" \1 ", prose_plain)
        prose_plain = re.sub(r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?", " ", prose_plain)
        by_acc_key: dict[str, set[str]] = collections.defaultdict(set)
        by_un_key: dict[str, set[str]] = collections.defaultdict(set)
        all_prose_lower: set[str] = set()
        for m in re.finditer(r"\b([A-Za-zÀ-ÖØ-öø-ÿ]{4,})\b", prose_plain):
            gw = m.group(1)
            all_prose_lower.add(gw.lower())
            by_acc_key[re.sub(r"[^a-z]", "", E.strip_accents(gw).lower())].add(gw)
            by_un_key[gw.lower().replace("u", "n")].add(gw)

        for li, ln in enumerate(tsv_lines):
            ly0, ly1 = ln["y0"], ln["y1"]
            prev_last_raw = ""
            if li > 0:
                for pw_tok in reversed(tsv_lines[li - 1]["words"]):
                    if re.search(r"[A-Za-zÀ-ÖØ-öø-ÿ]", pw_tok["text"]):
                        prev_last_raw = pw_tok["text"]
                        break
            prev_tail = re.sub(r"[^A-Za-zÀ-ÖØ-öø-ÿ]", "", prev_last_raw).lower()
            prev_hyphen = prev_last_raw.rstrip().endswith(("-", "‐", "—", "–"))
            next_first_raw = ""
            if li + 1 < len(tsv_lines):
                for nw_tok in tsv_lines[li + 1]["words"]:
                    if re.search(r"[A-Za-zÀ-ÖØ-öø-ÿ]", nw_tok["text"]):
                        next_first_raw = nw_tok["text"]
                        break
            next_head = re.sub(r"[^A-Za-zÀ-ÖØ-öø-ÿ]", "", next_first_raw).lower()
            last_alpha_wi = -1
            for _wi, _w in enumerate(ln["words"]):
                if re.search(r"[A-Za-zÀ-ÖØ-öø-ÿ]", _w["text"]):
                    last_alpha_wi = _wi
            seen_alpha = False
            for wi, w in enumerate(ln["words"]):
                is_first_alpha = not seen_alpha
                if re.search(r"[A-Za-zÀ-ÖØ-öø-ÿ]", w["text"]):
                    seen_alpha = True
                if w["conf"] < 60:
                    continue
                raw_w = re.sub(r"^[^A-Za-zÀ-ÖØ-öø-ÿ]+|[^A-Za-zÀ-ÖØ-öø-ÿ]+$", "", w["text"])
                if len(raw_w) < 4:
                    continue
                rl = raw_w.lower()
                # Skip line-wrapped hyphenated suffixes at left margin (even after a stray margin speck like ':'
                # in V12 p0463 'don- / : nons' -> 'donnons', or 'perpendiculaire- / ment' on V11 p0255).
                if is_first_alpha:
                    if (prev_tail and (prev_tail + rl) in all_prose_lower) or (
                        prev_hyphen and rl not in all_prose_lower and any(len(pw) > len(rl) and pw.endswith(rl) for pw in all_prose_lower)
                    ):
                        continue
                # Symmetric guard: skip line-wrapped hyphenated prefixes at right margin (e.g., Mobius V04 p0461
                # 'ange- / bracht' matching 'Auge' via u<->n folding).
                if wi == last_alpha_wi:
                    has_trail_hyph = w["text"].rstrip().endswith(("-", "‐", "—", "–"))
                    if (next_head and (rl + next_head) in all_prose_lower and (has_trail_hyph or rl not in all_prose_lower)) or (
                        has_trail_hyph and rl not in all_prose_lower and any(len(pw) > len(rl) and pw.startswith(rl) for pw in all_prose_lower)
                    ):
                        continue
                acc_cands = by_acc_key.get(re.sub(r"[^a-z]", "", E.strip_accents(raw_w).lower()))
                un_cands = by_un_key.get(raw_w.lower().replace("u", "n"))
                gw_acc = next(iter(acc_cands)) if (acc_cands and len(acc_cands) == 1) else None
                gw_un = next(iter(un_cands)) if (un_cands and len(un_cands) == 1) else None
                if gw_acc and (len(gw_acc) != len(raw_w) or any(lig in gw_acc.lower() for lig in ("fi", "fl", "ff", "ß")) or not any(ch in ACCENT_MAP for ch in gw_acc)):
                    gw_acc = None
                if gw_un and (len(gw_un) != len(raw_w) or any(lig in gw_un.lower() for lig in ("fi", "fl", "ff", "ß")) or not any(ch in ("u", "n") for ch in gw_un)):
                    gw_un = None
                if not (gw_acc or gw_un):
                    continue
                x0, x1 = max(0, w["x0"] - 3), min(W, w["x1"] + 3)
                y0, y1 = max(0, w["y0"] - int(0.45 * med_h)), min(H, w["y1"] + int(0.30 * med_h))
                ccs = E.merge_vertical_components(bw[y0:y1, x0:x1], x0, y0, med_h)
                ccs = [c for c in ccs if c["h"] >= 0.45 * med_h and c["w"] >= 0.14 * med_h]
                if gw_acc and _word_alignment_clean(gw_acc, ccs, med_h, raw_w, w["text"]):
                    for idx, (ch, cc) in enumerate(zip(gw_acc, ccs)):
                        # Reject skinny vertical letters/punctuation (`w/h < 0.46`, e.g., italic `t` / `;` shifts)
                        if ch in ACCENT_MAP and cc["w"] >= 0.46 * cc["h"]:
                            p2, g6 = E.make_2ch_patch(gray, cc, med_h, ly0, ly1)
                            acc_items.append({
                                "page": page_num, "word": gw_acc, "char_idx": idx, "draft_char": ch,
                                "box": [cc["x"], cc["y"], cc["w"], cc["h"]], "patch": p2, "geo": g6,
                            })
                if gw_un and _word_alignment_clean(gw_un, ccs, med_h, raw_w, w["text"]):
                    for idx, (ch, cc) in enumerate(zip(gw_un, ccs)):
                        # Skip wide 3-legged `m` boxes (`w/h > 1.35`, e.g., italic 'maximum') misaligned onto `u`/`n`.
                        if ch in ("u", "n") and cc["w"] <= 1.35 * cc["h"]:
                            p2, g6 = E.make_2ch_patch(gray, cc, med_h, ly0, ly1)
                            un_items.append({
                                "page": page_num, "word": gw_un, "char_idx": idx, "draft_char": ch,
                                "box": [cc["x"], cc["y"], cc["w"], cc["h"]], "patch": p2, "geo": g6,
                            })

    # 2. Isolated math `o` candidates in `.tex` (possible Gauthier-Villars oldstyle `0` misreads!)
    math_o_items = []
    if math_o_contexts:
        tess_boxes = []
        for ln in tsv_lines:
            ly0, ly1 = ln["y0"], ln["y1"]
            ltxt = " ".join(w["text"] for w in ln["words"])
            for wi, w in enumerate(ln["words"]):
                tok = w["text"].strip(",.;:()[]")
                if tok in ("0", "o", "O"):
                    if ly0 < 0.08 * H:
                        continue
                    x0, x1 = max(0, w["x0"] - 4), min(W, w["x1"] + 4)
                    y0, y1 = max(0, w["y0"] - int(0.45 * med_h)), min(H, w["y1"] + int(0.35 * med_h))
                    ccs = [c for c in E.merge_vertical_components(bw[y0:y1, x0:x1], x0, y0, med_h) if c["h"] >= 0.50 * med_h and c["w"] >= 0.35 * med_h]
                    if len(ccs) == 1:
                        cc = ccs[0]
                        p2, g6 = E.make_2ch_patch(gray, cc, med_h, ly0, ly1)
                        b_item = [cc["x"], cc["y"], cc["w"], cc["h"]]
                        tess_boxes.append(b_item)
                        math_o_items.append({
                            "page": page_num, "tess": w["text"], "line_txt": ltxt[:70],
                            "tex_contexts": math_o_contexts[:4],
                            "box": b_item, "patch": p2, "geo": g6,
                        })
        # Zero-Tesseract OpenCV round-loop fallback: catches centered display-equation `= 0`, `0 =`,
        # `\equiv 0`, `\frac{0}{0}`, and `F(0)` that Tesseract TSV skips, while rejecting superscript
        # ordinals (`h < 0.58*med_h`), multi-digit `10`/`20` (`gap < 0.45*med_h`), and asymmetric glyphs.
        num_o, lab_o, st_o, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
        char_boxes = []
        for ci in range(1, num_o):
            cx0, cy0, cw1, ch1, car = [int(v) for v in st_o[ci]]
            if car >= 16 and ch1 >= 0.48 * med_h:
                char_boxes.append((ci, cx0, cy0, cw1, ch1, cy0 + 0.5 * ch1))
        line_ys_o = [(ln["y0"], ln["y1"]) for ln in tsv_lines]
        for ci, cx0, cy0, cw1, ch1, ccy in char_boxes:
            if cy0 < int(0.08 * H) or (cy0 + ch1) > int(0.93 * H):
                continue
            if not (0.58 * med_h <= ch1 <= 0.90 * med_h) or not (0.45 * med_h <= cw1 <= 1.15 * med_h):
                continue
            if not (0.60 <= (cw1 / float(max(1, ch1))) <= 1.25) or int(st_o[ci, cv2.CC_STAT_AREA]) < 40:
                continue
            ccx = cx0 + 0.5 * cw1
            if any(tx - 4 <= ccx <= tx + tw + 4 and ty - 4 <= ccy <= ty + th + 4 for tx, ty, tw, th in tess_boxes):
                continue
            # Require >= 0.45*med_h horizontal clearance from character-height neighbors on the same row
            # (exempting tall thin parens `(` / `)` so `F(0)` stays detectable while `10`/`20`/`on` drop).
            min_l, min_r = 1e9, 1e9
            row_y0, row_y1 = cy0, cy0 + ch1
            for cj, bx, by, bw1, bh1, bcy in char_boxes:
                if cj == ci or abs(bcy - ccy) > 0.55 * med_h:
                    continue
                if abs(bx - cx0) <= 6.0 * med_h:
                    row_y0, row_y1 = min(row_y0, by), max(row_y1, by + bh1)
                if bh1 >= 1.15 * med_h and bw1 <= 0.45 * bh1:
                    continue
                if bx + bw1 <= cx0 + 2:
                    min_l = min(min_l, cx0 - (bx + bw1))
                elif bx >= cx0 + cw1 - 2:
                    min_r = min(min_r, bx - (cx0 + cw1))
                else:
                    min_l, min_r = 0.0, 0.0
            if min_l < 0.45 * med_h or min_r < 0.45 * med_h:
                continue
            mask_o = (lab_o[cy0 : cy0 + ch1, cx0 : cx0 + cw1] == ci).astype(np.uint8) * 255
            mpad = cv2.copyMakeBorder(mask_o, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
            cnts_o, hier_o = cv2.findContours(mpad, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if hier_o is None or not any(hier_o[0][k][3] != -1 and cv2.contourArea(cnts_o[k]) >= 6.0 for k in range(len(cnts_o))):
                continue
            raw_sub = gray[cy0 : cy0 + ch1, cx0 : cx0 + cw1].astype(np.float32)
            bg_o = float(np.percentile(gray[max(0, cy0 - 6) : min(H, cy0 + ch1 + 6), max(0, cx0 - 6) : min(W, cx0 + cw1 + 6)], 90))
            ink_o = np.clip(bg_o - raw_sub, 0.0, 255.0) * (mask_o > 0)
            arr_o = ink_o - ink_o.mean()
            denom_o = float(np.dot(arr_o.ravel(), arr_o.ravel())) + 1e-6
            lr_o = float(np.dot(arr_o.ravel(), arr_o[:, ::-1].ravel()) / denom_o)
            ud_o = float(np.dot(arr_o.ravel(), arr_o[::-1, :].ravel()) / denom_o)
            if lr_o < 0.72 or ud_o < 0.72:
                continue
            ly0_o, ly1_o = row_y0, row_y1
            for a, b in line_ys_o:
                if a - 0.5 * med_h <= ccy <= b + 0.5 * med_h:
                    ly0_o, ly1_o = a, b
                    break
            if (ly1_o - ly0_o) < 1.15 * ch1:
                ly0_o = max(0, cy0 - int(0.35 * med_h))
                ly1_o = min(H, cy0 + ch1 + int(0.15 * med_h))
            p2, g6 = E.make_2ch_patch(gray, {"x": cx0, "y": cy0, "w": cw1, "h": ch1, "mask": mask_o}, med_h, ly0_o, ly1_o)
            math_o_items.append({
                "page": page_num, "tess": "cv2_fallback", "line_txt": "(display eq / OpenCV fallback)",
                "tex_contexts": math_o_contexts[:4],
                "box": [cx0, cy0, cw1, ch1], "patch": p2, "geo": g6,
            })

    # 3. Wave 2 derivative-fraction bar extraction (numerator & denominator leftmost self-similar glyph)
    deriv_bars = []
    if check_math_deriv and has_any_frac:
        bars = H2.detect_fraction_bars(bw, med_h)
        for bx, by, bw1, bh1 in bars:
            ry0_n, ry1_n = max(0, by - int(2.0 * med_h)), max(0, by - 2)
            ry0_d, ry1_d = min(H, by + bh1 + 2), min(H, by + bh1 + int(2.0 * med_h))
            if (ry1_n - ry0_n) < int(0.65 * med_h) or (ry1_d - ry0_d) < int(0.65 * med_h):
                continue
            rx0, rx1 = max(0, bx - 4), min(W, bx + bw1 + 4)
            ccs_n = [c for c in E.merge_vertical_components(bw[ry0_n:ry1_n, rx0:rx1], rx0, ry0_n, med_h)
                     if 0.65 * med_h <= c["h"] <= 1.75 * med_h and 0.25 * med_h <= c["w"] <= 1.25 * med_h]
            ccs_d = [c for c in E.merge_vertical_components(bw[ry0_d:ry1_d, rx0:rx1], rx0, ry0_d, med_h)
                     if 0.65 * med_h <= c["h"] <= 1.75 * med_h and 0.25 * med_h <= c["w"] <= 1.25 * med_h]
            if not (2 <= len(ccs_n) <= 7 and 2 <= len(ccs_d) <= 7):
                continue
            cn, cd = ccs_n[0], ccs_d[0]
            if (by - (cn["y"] + cn["h"])) > 0.70 * med_h or (cd["y"] - (by + bh1)) > 0.70 * med_h:
                continue
            if abs(cn["w"] - cd["w"]) / max(1.0, float(max(cn["w"], cd["w"]))) > 0.30:
                continue
            if abs(cn["h"] - cd["h"]) / max(1.0, float(max(cn["h"], cd["h"]))) > 0.30:
                continue
            pn, gn = E.make_2ch_patch(gray, cn, med_h, ry0_n, ry1_n)
            pd, gd = E.make_2ch_patch(gray, cd, med_h, ry0_d, ry1_d)
            a0, b0 = pn[0].astype(np.float32).ravel(), pd[0].astype(np.float32).ravel()
            a0 -= a0.mean(); b0 -= b0.mean()
            denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
            if denom <= 1e-6 or float(np.dot(a0, b0) / denom) < 0.55:
                continue
            deriv_bars.append({
                "page": page_num,
                "bar_box": [int(bx), int(by), int(bw1), int(bh1)],
                "patch_num": pn, "geo_num": gn,
                "patch_den": pd, "geo_den": gd,
            })

    # 4. Foundry-adapted Cauchy Didot v/w vs \nu/\omega x-height CC extraction
    vw_ccs = None
    if vw_meta is not None:
        num_cc, lab_cc, st_cc, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
        line_ys = [(ln["y0"], ln["y1"]) for ln in tsv_lines]
        # Skip CCs inside confident 4+ letter strictly alphabetic prose words (e.g., italicized French 'dérivée',
        # 'trouver', 'relatives', 'développement') while preserving math formulas like 'Au+Bv=0' or 'u^2+v^2'.
        prose_boxes = [
            (w["x0"] - 2, w["y0"] - 2, w["x1"] + 2, w["y1"] + 2)
            for ln in tsv_lines
            for w in ln["words"]
            if w["conf"] >= 45 and re.fullmatch(r"[A-Za-zÀ-ÖØ-öø-ÿŒœ'-]{4,}", w["text"].strip(",.;:()[]"))
        ]
        v_xs, v_gs, v_bxs = [], [], []
        for i in range(1, num_cc):
            x, y, w1, h1, ar = [int(v) for v in st_cc[i]]
            if y < int(0.08 * H) or (y + h1) > int(0.93 * H):
                continue
            # Cap at 1.05*med_h to exclude capital italic `V` (e.g. Roman numeral `IV.` at 1.12*med_h on S2 V01 p0411)
            # while keeping all lowercase x-height & subscript Didot `v`/`w` (`0.48-0.90*med_h`).
            if ar < 25 or not (0.45 * med_h <= h1 <= 1.05 * med_h) or not (0.30 * med_h <= w1 <= 1.55 * med_h):
                continue
            # Reject tall narrow radicals `\sqrt{}` (`w/h <= 0.62`, e.g., 25x43) vs real Didot `v`/`w` (`w/h >= 0.74`).
            if w1 < 0.66 * h1:
                continue
            xc, yc = x + 0.5 * w1, y + 0.5 * h1
            if any(px0 <= xc <= px1 and py0 <= yc <= py1 for px0, py0, px1, py1 in prose_boxes):
                continue
            ly0, ly1 = y, y + h1
            for a, b in line_ys:
                if a - med_h <= yc <= b + med_h:
                    ly0, ly1 = a, b
                    break
            mask = (lab_cc[y : y + h1, x : x + w1] == i).astype(np.uint8) * 255
            p2, g6 = E.make_2ch_patch(gray, {"x": x, "y": y, "w": w1, "h": h1, "mask": mask}, med_h, ly0, ly1)
            v_xs.append(p2); v_gs.append(g6); v_bxs.append([x, y, w1, h1])
        if v_xs:
            vw_ccs = {"page": page_num, "meta": vw_meta, "X": np.stack(v_xs), "G": np.stack(v_gs), "boxes": v_bxs}

    # 5. Wave 2c Fraktur / script capital detection on pages with zero \mathfrak/\mathcal/\mathscr in .tex
    frak_ccs = None
    if run_fraktur_page and med_h >= 20.0:
        num_f, lab_f, st_f, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
        line_ys = [(ln["y0"], ln["y1"]) for ln in tsv_lines]
        # Skip giant chapter/section title banners (>= 4 large capitals in one horizontal row)
        huge = [(int(st_f[i, 1]), int(st_f[i, 3])) for i in range(1, num_f) if st_f[i, 3] >= 1.50 * med_h and st_f[i, 2] >= 0.8 * med_h and st_f[i, 4] >= 200]
        banner_ys = [y_a + 0.5 * h_a for y_a, h_a in huge if sum(1 for y_b, h_b in huge if abs((y_b + 0.5 * h_b) - (y_a + 0.5 * h_a)) <= 0.6 * med_h) >= 4]
        f_xs, f_gs, f_bxs = [], [], []
        for i in range(1, num_f):
            x, y, w1, h1, ar = [int(v) for v in st_f[i]]
            if y < int(0.08 * H) or (y + h1) > int(0.93 * H):
                continue
            if ar < 40 or not (0.78 * med_h <= h1 <= 2.3 * med_h) or not (0.35 * med_h <= w1 <= 2.3 * med_h):
                continue
            yc = y + 0.5 * h1
            if h1 >= 1.50 * med_h and any(abs(yc - by) <= 0.6 * med_h for by in banner_ys):
                continue
            ly0, ly1 = y, y + h1
            for a, b in line_ys:
                if a - med_h <= yc <= b + med_h:
                    ly0, ly1 = a, b
                    break
            mask = (lab_f[y : y + h1, x : x + w1] == i).astype(np.uint8) * 255
            p2, g6 = E.make_2ch_patch(gray, {"x": x, "y": y, "w": w1, "h": h1, "mask": mask}, med_h, ly0, ly1)
            f_xs.append(p2); f_gs.append(g6); f_bxs.append([x, y, w1, h1])
        if f_xs:
            frak_ccs = {"page": page_num, "X": np.stack(f_xs), "G": np.stack(f_gs), "boxes": f_bxs}

    return {
        "page": page_num,
        "skipped": False,
        "acc_items": acc_items,
        "un_items": un_items,
        "math_o_contexts": math_o_contexts,
        "math_o_items": math_o_items,
        "deriv_bars": deriv_bars,
        "tex_deriv_counts": tex_deriv_counts,
        "tex_deriv_examples": tex_deriv_examples,
        "vw_ccs": vw_ccs,
        "frak_ccs": frak_ccs,
    }


def _render_flag_sheet(flags: list[dict], out_path: Path, max_rows: int = 80) -> None:
    if not flags:
        return
    rows = []
    for f in flags[:max_rows]:
        strip = np.full((54, 780), 245, dtype=np.uint8)
        p2 = f["patch"]
        strip[7:47, 8:48] = 255 - p2[0]
        strip[7:47, 54:94] = 255 - p2[1]
        cv2.rectangle(strip, (7, 6), (48, 47), 160, 1)
        cv2.rectangle(strip, (53, 6), (94, 47), 100, 1)
        t1 = f"p{f['page']:04d} [{f['kind']}] {f['headline']}"
        t2 = f["detail"][:92]
        cv2.putText(strip, t1, (104, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.42, 0, 1, cv2.LINE_AA)
        cv2.putText(strip, t2, (104, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.37, 45, 1, cv2.LINE_AA)
        rows.append(strip)
    cv2.imwrite(str(out_path), np.vstack(rows))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True, help="JP2 zip archive or directory of page PNGs")
    ap.add_argument("--tex-dir", type=Path, required=True, help="Directory of transcribed pNNNN.tex files")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for JSON audit + visual sheet")
    ap.add_argument("--didot-0o", action="store_true", help="Enable Gauthier-Villars oldstyle 0 vs o specialist")
    ap.add_argument("--math-deriv", action="store_true", help="Enable Wave 2 partial_delta_d_v2 derivative-fraction auditor")
    ap.add_argument("--didot-vw", action="store_true", help="Enable foundry-adapted Cauchy Didot v->nu / w->omega auditor")
    ap.add_argument("--fraktur", action="store_true", help="Enable Wave 2c fraktur_vs_roman_v2 (fallback v1) missed Fraktur/script auditor")
    ap.add_argument("--skip-prose", action="store_true", help="Skip prose accent/u-n passes (fast standalone math sweep)")
    ap.add_argument("--accent-thresh", type=float, default=0.96, help="Min CNN confidence to flag accent disagreement")
    ap.add_argument("--un-thresh", type=float, default=0.96, help="Min CNN confidence to flag u/n disagreement")
    ap.add_argument("--zero-thresh", type=float, default=0.65, help="Min oldstyle_0 prob to flag math o -> 0")
    ap.add_argument("--deriv-thresh", type=float, default=0.94, help="Min CNN prob on BOTH num & den for derivative-fraction flags")
    ap.add_argument("--fraktur-thresh", type=float, default=None, help="Min Fraktur prob to flag missed \\mathfrak/\\mathcal pages (default: 0.94 for v2, 0.96 for v1)")
    ap.add_argument("--fraktur-model", type=str, default="", help="Override Fraktur model dir name under models/ (default: auto)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    T.set_below_normal_priority()
    import torch
    torch.set_num_threads(args.threads)
    t0 = time.time()

    tex_files = sorted(args.tex_dir.glob("p*.tex"))
    zip_img_list = None
    dir_img_list = None
    if args.source.is_file() and args.source.suffix.lower() == ".zip":
        with zipfile.ZipFile(args.source) as zf:
            zip_img_list = sorted(
                n for n in zf.namelist()
                if not n.endswith("/")
                and "__MACOSX" not in n
                and not Path(n).name.startswith(".")
                and Path(n).suffix.lower() in IMG_EXTS
            )
    elif args.source.is_dir():
        dir_img_list = sorted(
            p for p in args.source.iterdir()
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMG_EXTS
        )

    jobs = []
    for tf in tex_files:
        m = re.search(r"(\d+)", tf.stem)
        if not m:
            continue
        pg = int(m.group(1))
        if zip_img_list is not None:
            if 1 <= pg <= len(zip_img_list):
                jobs.append((pg, str(args.source), str(tf), zip_img_list[pg - 1], args.didot_0o, args.math_deriv, args.didot_vw, args.skip_prose, args.fraktur))
        else:
            img_p = None
            for ext in IMG_EXTS:
                cand = args.source / f"{tf.stem}{ext}"
                if cand.exists():
                    img_p = cand
                    break
            if img_p is None and dir_img_list is not None and 1 <= pg <= len(dir_img_list):
                img_p = dir_img_list[pg - 1]
            if img_p is not None and img_p.exists():
                jobs.append((pg, str(img_p), str(tf), None, args.didot_0o, args.math_deriv, args.didot_vw, args.skip_prose, args.fraktur))

    print(f"Auditing {len(jobs)} transcribed pages on {args.workers} CPU workers (0 MiB VRAM)...", flush=True)
    acc_all, un_all, mo_all, deriv_all, vw_pages, frak_pages = [], [], [], [], [], []
    pages_with_math_o = {}
    tex_deriv_by_page: dict[int, dict[str, int]] = {}
    tex_deriv_ex_by_page: dict[int, list[str]] = {}
    pages_done = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(_extract_page_candidates, jobs, chunksize=6), 1):
            if not res.get("skipped"):
                pages_done += 1
                acc_all.extend(res["acc_items"])
                un_all.extend(res["un_items"])
                mo_all.extend(res["math_o_items"])
                deriv_all.extend(res["deriv_bars"])
                if res.get("vw_ccs") is not None:
                    vw_pages.append(res["vw_ccs"])
                if res.get("frak_ccs") is not None:
                    frak_pages.append(res["frak_ccs"])
                tex_deriv_by_page[res["page"]] = res["tex_deriv_counts"]
                tex_deriv_ex_by_page[res["page"]] = res["tex_deriv_examples"]
                if res["math_o_contexts"]:
                    pages_with_math_o[res["page"]] = res["math_o_contexts"]
            if i % 100 == 0 or i == len(jobs):
                print(f"  extracted {i}/{len(jobs)} pp ({time.time()-t0:.1f}s) | acc={len(acc_all)} un={len(un_all)} math_o={len(mo_all)} deriv_bars={len(deriv_all)} vw_pgs={len(vw_pages)} frak_pgs={len(frak_pages)}", flush=True)

    flags_vis = []
    flags_json: dict[str, list[dict]] = {"accent_flags": [], "turn_un_flags": [], "didot_0o_flags": [], "math_deriv_flags": [], "didot_vw_flags": [], "fraktur_flags": []}

    # Score Pass A: accent_eu_v1
    if acc_all:
        m_ac, c_ac = T.load_ensemble(MODELS_ROOT / "accent_eu_v1", device="cpu")
        X = np.stack([x["patch"] for x in acc_all], axis=0)
        G = np.stack([x["geo"] for x in acc_all], axis=0)
        probs = T.ensemble_predict(m_ac, X, G, device="cpu")
        for it, pr in zip(acc_all, probs):
            pi = int(pr.argmax())
            pred_lbl = c_ac[pi]
            draft_lbl = ACCENT_MAP[it["draft_char"]]
            p_top = float(pr[pi])
            if pred_lbl != draft_lbl and p_top >= args.accent_thresh:
                rec = {
                    "page": it["page"], "word": it["word"], "char_idx": it["char_idx"],
                    "draft_char": it["draft_char"], "cnn_char": ACCENT_REV[pred_lbl],
                    "p_cnn": round(p_top, 5), "box": it["box"],
                }
                flags_json["accent_flags"].append(rec)
                flags_vis.append({
                    "page": it["page"], "kind": "accent", "patch": it["patch"],
                    "headline": f"'{it['word']}'[{it['char_idx']}]: draft '{it['draft_char']}' -> CNN '{ACCENT_REV[pred_lbl]}' (p={p_top:.4f})",
                    "detail": f"box={it['box']}",
                })
        print(f"[{time.time()-t0:.1f}s] accent_eu_v1 scored {len(acc_all)} glyphs -> {len(flags_json['accent_flags'])} flags (p>={args.accent_thresh})", flush=True)

    # Score Pass B: turn_un_iso_v1 (1-ch isolated ink, neutral y geo)
    if un_all:
        m_un, c_un = T.load_ensemble(MODELS_ROOT / "turn_un_iso_v1", device="cpu")
        X = np.stack([x["patch"][0:1] for x in un_all], axis=0)
        G = np.stack([x["geo"] for x in un_all], axis=0).copy()
        G[:, 3:5] = 0.5
        probs = T.ensemble_predict(m_un, X, G, device="cpu")
        for it, pr in zip(un_all, probs):
            pi = int(pr.argmax())
            pred_ch = c_un[pi]
            p_top = float(pr[pi])
            if pred_ch != it["draft_char"] and p_top >= args.un_thresh:
                rec = {
                    "page": it["page"], "word": it["word"], "char_idx": it["char_idx"],
                    "draft_char": it["draft_char"], "cnn_char": pred_ch,
                    "p_cnn": round(p_top, 5), "box": it["box"],
                }
                flags_json["turn_un_flags"].append(rec)
                flags_vis.append({
                    "page": it["page"], "kind": "u/n", "patch": it["patch"],
                    "headline": f"'{it['word']}'[{it['char_idx']}]: draft '{it['draft_char']}' -> CNN '{pred_ch}' (p={p_top:.4f})",
                    "detail": f"box={it['box']}",
                })
        print(f"[{time.time()-t0:.1f}s] turn_un_iso_v1 scored {len(un_all)} glyphs -> {len(flags_json['turn_un_flags'])} flags (p>={args.un_thresh})", flush=True)

    # Score Pass C: cauchy_didot_0o_iso_v1 on pages with isolated math `o` (cross-vetoed against \varpi via vw_greek_v1!)
    if args.didot_0o and mo_all:
        m_c0, c_c0 = T.load_ensemble(MODELS_ROOT / "cauchy_didot_0o_iso_v1", device="cpu")
        X = np.stack([x["patch"][0:1] for x in mo_all], axis=0)
        G = np.stack([x["geo"] for x in mo_all], axis=0)
        probs = T.ensemble_predict(m_c0, X, G, device="cpu")
        i0 = c_c0.index("oldstyle_0")
        p_varpi_arr = None
        if (MODELS_ROOT / "cauchy_didot_vw_greek_v1" / "round2" / "net_2.pt").exists():
            m_vw_veto, c_vw_veto = T.load_ensemble(MODELS_ROOT / "cauchy_didot_vw_greek_v1", device="cpu")
            if "didot_varpi" in c_vw_veto:
                p_varpi_arr = T.ensemble_predict(m_vw_veto, X, G, device="cpu")[:, c_vw_veto.index("didot_varpi")]
        by_pg_tess: dict[int, list[tuple[float, dict]]] = collections.defaultdict(list)
        by_pg_fb: dict[int, list[tuple[float, dict]]] = collections.defaultdict(list)
        for idx_mo, (it, pr) in enumerate(zip(mo_all, probs)):
            p0 = float(pr[i0])
            if p0 >= args.zero_thresh:
                # Reject Didot `\varpi` misread by Tesseract as `o`/`0` (measured chasm: real 0 <= 0.02 vs \varpi >= 0.79)
                if p_varpi_arr is not None and float(p_varpi_arr[idx_mo]) >= 0.50:
                    continue
                # Reject open-top upright `\omega` misread by Tesseract as `o,` (UD ~0.36 vs closed oldstyle 0 >=0.69)
                raw_o = it["patch"][0]
                ys_o, xs_o = np.nonzero(raw_o > 25)
                if len(ys_o) >= 16:
                    crop_o = raw_o[ys_o.min() : ys_o.max() + 1, xs_o.min() : xs_o.max() + 1].astype(np.float32)
                    arr_o = crop_o - crop_o.mean()
                    ud_o = float(np.dot(arr_o.ravel(), arr_o[::-1, :].ravel()) / (float(np.dot(arr_o.ravel(), arr_o.ravel())) + 1e-6))
                    if ud_o < 0.60:
                        continue
                if it["tess"] == "cv2_fallback":
                    by_pg_fb[it["page"]].append((p0, it))
                else:
                    by_pg_tess[it["page"]].append((p0, it))
        for pg in sorted(set(by_pg_tess) | set(by_pg_fb)):
            # Prefer Tesseract hits when present; activate OpenCV display-equation fallback (top 3/page) when Tesseract missed the page!
            chosen = by_pg_tess[pg] if by_pg_tess[pg] else sorted(by_pg_fb[pg], key=lambda t: -t[0])[:3]
            for p0, it in chosen:
                rec = {
                    "page": it["page"], "tess": it["tess"], "p_oldstyle_0": round(p0, 5),
                    "box": it["box"], "line_txt": it["line_txt"], "tex_contexts": it["tex_contexts"],
                }
                flags_json["didot_0o_flags"].append(rec)
                flags_vis.append({
                    "page": it["page"], "kind": "0_vs_o", "patch": it["patch"],
                    "headline": f"isolated math 'o' in .tex -> CNN oldstyle_0 (p={p0:.4f}) tess='{it['tess']}'",
                    "detail": f"tex: {it['tex_contexts'][0]} | scan: {it['line_txt'][:40]}",
                })
        print(f"[{time.time()-t0:.1f}s] cauchy_didot_0o_iso_v1 scored {len(mo_all)} candidates across {len(pages_with_math_o)} math-'o' pages -> {len(flags_json['didot_0o_flags'])} confirmed oldstyle_0 (p>={args.zero_thresh})", flush=True)

    # Score Pass D: Wave 2.2 partial_delta_d_v22 (fallback v21 -> v2) on self-similar derivative fraction bars
    pd_ops: tuple[str, ...] = ("partial", "delta", "math_d")
    if (MODELS_ROOT / "partial_delta_d_v22" / "round2" / "net_2.pt").exists():
        pd_dir = MODELS_ROOT / "partial_delta_d_v22"
    elif (MODELS_ROOT / "partial_delta_d_v21" / "round2" / "net_2.pt").exists():
        pd_dir = MODELS_ROOT / "partial_delta_d_v21"
    else:
        pd_dir = MODELS_ROOT / "partial_delta_d_v2"
        pd_ops = ("partial", "delta")
    if args.math_deriv and deriv_all and (pd_dir / "round2" / "net_2.pt").exists():
        m_pd, c_pd = T.load_ensemble(pd_dir, device="cpu")
        Xn = np.stack([x["patch_num"] for x in deriv_all], axis=0)
        Gn = np.stack([x["geo_num"] for x in deriv_all], axis=0)
        Xd = np.stack([x["patch_den"] for x in deriv_all], axis=0)
        Gd = np.stack([x["geo_den"] for x in deriv_all], axis=0)
        pr_n = T.ensemble_predict(m_pd, Xn, Gn, device="cpu")
        pr_d = T.ensemble_predict(m_pd, Xd, Gd, device="cpu")

        by_page_hits: dict[int, list[dict]] = collections.defaultdict(list)
        for it, pn, pd in zip(deriv_all, pr_n, pr_d):
            cn_i, cd_i = int(pn.argmax()), int(pd.argmax())
            op_n, op_d = c_pd[cn_i], c_pd[cd_i]
            if op_n == op_d and op_n in ("partial", "delta", "math_d") and float(pn[cn_i]) >= args.deriv_thresh and float(pd[cd_i]) >= args.deriv_thresh:
                by_page_hits[it["page"]].append({
                    "op": op_n, "p_num": round(float(pn[cn_i]), 4), "p_den": round(float(pd[cd_i]), 4),
                    "bar_box": it["bar_box"], "patch_num": it["patch_num"], "patch_den": it["patch_den"],
                })
        for pg, hits in sorted(by_page_hits.items()):
            cnn_cnt = collections.Counter(h["op"] for h in hits)
            tex_cnt = tex_deriv_by_page.get(pg, {"partial": 0, "delta": 0, "math_d": 0})
            tex_ex = tex_deriv_ex_by_page.get(pg, [])
            for op in pd_ops:
                if cnn_cnt[op] > tex_cnt.get(op, 0):
                    op_hits = [h for h in hits if h["op"] == op]
                    rec = {
                        "page": pg, "cnn_op": op, "cnn_confirmed_bars": int(cnn_cnt[op]),
                        "tex_counts": tex_cnt, "tex_examples": tex_ex[:4],
                        "bars": [{"box": h["bar_box"], "p_num": h["p_num"], "p_den": h["p_den"]} for h in op_hits[:6]],
                    }
                    flags_json["math_deriv_flags"].append(rec)
                    h0 = op_hits[0]
                    pair_vis = np.stack([h0["patch_num"][0], h0["patch_den"][1]], axis=0)
                    flags_vis.append({
                        "page": pg, "kind": "deriv", "patch": pair_vis,
                        "headline": f"CNN {cnn_cnt[op]}x {op} (p={h0['p_num']:.3f}/{h0['p_den']:.3f}) vs tex {tex_cnt}",
                        "detail": (" | ".join(tex_ex[:3]))[:92],
                    })
        print(f"[{time.time()-t0:.1f}s] {pd_dir.name} scored {len(deriv_all)} derivative bars -> {len(flags_json['math_deriv_flags'])} page discrepancies (p>={args.deriv_thresh})", flush=True)

    # Score Pass E: Foundry-adapted Cauchy Didot v/w vs \nu/\omega (1-ch isolated ink)
    if args.didot_vw and vw_pages and (MODELS_ROOT / "cauchy_didot_vw_greek_v1" / "round2" / "net_2.pt").exists():
        m_vw, _ = T.load_ensemble(MODELS_ROOT / "cauchy_didot_vw_greek_v1", device="cpu")
        for vp in vw_pages:
            pg, Xp, Gp, mt = vp["page"], vp["X"], vp["G"], vp["meta"]
            pr = T.ensemble_predict(m_vw, Xp[:, 0:1], Gp, device="cpu")
            w_idx = np.flatnonzero((pr.argmax(1) == 1) & (pr[:, 1] >= 0.88))
            v_idx = np.flatnonzero((pr.argmax(1) == 0) & (pr[:, 0] >= 0.96))
            om_idx = np.flatnonzero((pr.argmax(1) == 4) & (pr[:, 4] >= 0.90))
            nu_idx = np.flatnonzero((pr.argmax(1) == 2) & (pr[:, 2] >= 0.92))
            if mt["tex_omega"] > 0 and len(w_idx) > mt["tex_w"] and len(om_idx) < mt["tex_omega"]:
                top = w_idx[np.argsort(-pr[w_idx, 1])][0]
                rec = {"page": pg, "kind": "w_misread_as_omega", "cnn_w": int(len(w_idx)), "cnn_omega": int(len(om_idx)), "p_top": round(float(pr[top, 1]), 4), **mt}
                flags_json["didot_vw_flags"].append(rec)
                flags_vis.append({
                    "page": pg, "kind": "w->om", "patch": Xp[top],
                    "headline": f"CNN w={len(w_idx)} (p={pr[top,1]:.3f}), om={len(om_idx)} vs tex w={mt['tex_w']}, om={mt['tex_omega']}",
                    "detail": f"box={vp['boxes'][top]}",
                })
            if mt["tex_nu"] > 0 and len(v_idx) > mt["tex_v"] and len(nu_idx) == 0:
                top = v_idx[np.argsort(-pr[v_idx, 0])][0]
                rec = {"page": pg, "kind": "v_misread_as_nu", "cnn_v": int(len(v_idx)), "cnn_nu": int(len(nu_idx)), "p_top": round(float(pr[top, 0]), 4), **mt}
                flags_json["didot_vw_flags"].append(rec)
                flags_vis.append({
                    "page": pg, "kind": "v->nu", "patch": Xp[top],
                    "headline": f"CNN v={len(v_idx)} (p={pr[top,0]:.3f}), nu={len(nu_idx)} vs tex v={mt['tex_v']}, nu={mt['tex_nu']}",
                    "detail": f"box={vp['boxes'][top]}",
                })
        print(f"[{time.time()-t0:.1f}s] cauchy_didot_vw_greek_v1 audited {len(vw_pages)} nu/omega pages -> {len(flags_json['didot_vw_flags'])} flags", flush=True)

    # Score Pass F: Wave 2c fraktur_vs_roman_v2 (cross-publisher EN/DE/FR, fallback to v1) with exact 3-fold early-exit
    if args.fraktur_model:
        fr_dir = MODELS_ROOT / args.fraktur_model
    elif (MODELS_ROOT / "fraktur_vs_roman_v2" / "round2" / "net_2.pt").exists():
        fr_dir = MODELS_ROOT / "fraktur_vs_roman_v2"
    else:
        fr_dir = MODELS_ROOT / "fraktur_vs_roman_v1"
    fr_thresh = float(args.fraktur_thresh) if args.fraktur_thresh is not None else (0.94 if fr_dir.name == "fraktur_vs_roman_v2" else 0.96)
    if args.fraktur and frak_pages and (fr_dir / "round2" / "net_2.pt").exists():
        m_fr, _ = T.load_ensemble(fr_dir, device="cpu")
        # Exact mathematical early-exit: (p0 + p1 + p2)/3 >= T implies p0 >= 3*T - 2 (since p1,p2 <= 1).
        # Bit-for-bit identical to full 3-fold scoring while cutting CPU Pass F runtime by ~2.7x-3.5x!
        p0_gate = max(0.25, 3.0 * fr_thresh - 2.02) if len(m_fr) == 3 else 0.0
        for fp in frak_pages:
            pg, Xp, Gp = fp["page"], fp["X"], fp["G"]
            x1 = Xp[:, 0:1].astype(np.float32)
            mx = x1.reshape(len(x1), -1).max(axis=1)
            # Guard against faint gray library watermarks (raw peak <= 132 vs real print ink >= 230)
            dark = mx >= 145.0
            if not dark.any():
                continue
            scale = (255.0 / np.maximum(mx[dark], 1.0))[:, None, None, None]
            x1n = np.clip(x1[dark] * scale, 0.0, 255.0).astype(np.uint8)
            dark_idx = np.flatnonzero(dark)
            gd = Gp[dark]
            if len(m_fr) == 3:
                p0 = T._predict_probs(m_fr[0], x1n, gd, device="cpu")[:, 0]
                cand = np.flatnonzero(p0 >= p0_gate)
                if len(cand) == 0:
                    continue
                p1 = T._predict_probs(m_fr[1], x1n[cand], gd[cand], device="cpu")[:, 0]
                p2 = T._predict_probs(m_fr[2], x1n[cand], gd[cand], device="cpu")[:, 0]
                p_ens = (p0[cand] + p1 + p2) / 3.0
                hi_sub = np.flatnonzero(p_ens >= fr_thresh)
                if len(hi_sub) == 0:
                    continue
                hi_local = cand[hi_sub]
                hi_probs = p_ens[hi_sub]
            else:
                pr = T.ensemble_predict(m_fr, x1n, gd, device="cpu")
                hi_local = np.flatnonzero((pr.argmax(1) == 0) & (pr[:, 0] >= fr_thresh))
                hi_probs = pr[hi_local, 0]
            # Filter out bilaterally symmetric bold Roman/small-caps `O` headings (tight-cropped to ink
            # bbox so 1px padding shifts don't break symmetry; real Fraktur LR<=0.44/UD<=0.61 vs O >=0.91)
            kept_pairs = []
            for hl, hp in zip(hi_local, hi_probs):
                raw_a = x1n[hl, 0]
                ys, xs = np.nonzero(raw_a > 25)
                if len(ys) >= 16:
                    crop = raw_a[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].astype(np.float32)
                    arr = crop - crop.mean()
                    denom = float(np.dot(arr.ravel(), arr.ravel())) + 1e-6
                    lr_c = float(np.dot(arr.ravel(), arr[:, ::-1].ravel()) / denom)
                    ud_c = float(np.dot(arr.ravel(), arr[::-1, :].ravel()) / denom)
                    if lr_c >= 0.85 and ud_c >= 0.85:
                        continue
                kept_pairs.append((int(hl), float(hp)))
            if kept_pairs:
                kept_pairs.sort(key=lambda z: -z[1])
                top_l, top_p = kept_pairs[0]
                top = int(dark_idx[top_l])
                rec = {"page": pg, "n_hits": int(len(kept_pairs)), "p_top": round(top_p, 4), "box": fp["boxes"][top]}
                flags_json["fraktur_flags"].append(rec)
                flags_vis.append({
                    "page": pg, "kind": "fraktur", "patch": Xp[top],
                    "headline": f"tex has 0 \\mathfrak/\\mathcal -> CNN {len(kept_pairs)}x Fraktur/script (p={top_p:.4f})",
                    "detail": f"box={fp['boxes'][top]}",
                })
        print(f"[{time.time()-t0:.1f}s] {fr_dir.name} audited {len(frak_pages)} zero-Fraktur pages -> {len(flags_json['fraktur_flags'])} flags (p>={fr_thresh})", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "source": str(args.source.name),
        "tex_dir": str(args.tex_dir.name),
        "pages_total": len(jobs),
        "pages_audited": pages_done,
        "elapsed_sec": round(time.time() - t0, 1),
        "glyphs_checked": {"accent_eu": len(acc_all), "turn_un": len(un_all), "didot_0o_candidates": len(mo_all), "deriv_bars": len(deriv_all), "vw_pages": len(vw_pages), "fraktur_pages": len(frak_pages)},
        "pages_with_isolated_math_o_in_tex": {str(k): v for k, v in sorted(pages_with_math_o.items())},
        "counts": {k: len(v) for k, v in flags_json.items()},
        **flags_json,
    }
    out_json = args.out_dir / "specialist_cnn_audit.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if flags_vis:
        # Sort so didot_0o and highest-confidence flags appear first on the visual inspection sheet
        flags_vis.sort(key=lambda x: (0 if x["kind"] == "0_vs_o" else (1 if x["kind"] == "accent" else 2), x["page"]))
        _render_flag_sheet(flags_vis, args.out_dir / "specialist_cnn_audit_sheet.png", max_rows=200)
    print(f"Saved audit ledger -> {out_json} (counts={summary['counts']})", flush=True)


if __name__ == "__main__":
    main()
