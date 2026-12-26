"""Experiment D: Two-witness silent shared-error analyzer & native-DPI formula-crop extractor/tester.

Part 1 (analyze_two_witness):
  Aligns Model A, Model B, and macro-expanded canonical Gold at the mathematical-token level,
  separating every token position into:
    - BOTH_RIGHT
    - CAUGHT_DISAGREEMENT (A != B: either one is right, or both wrong differently)
    - SILENT_SHARED_ERROR (A == B != Gold: the exact residual error a 2-witness check misses!)
  Reports both overall and math-symbol-only (digits, signs, Greek, primes, sub/sup, frac, overline)
  silent error rates, plus disagreement flag volume (% of lines/displays flagged).

Part 2 (extract_display_crops):
  Segments native-resolution (2242x3016) Cayley scans into horizontal ink bands and extracts
  full-DPI crops of display equations / math blocks for zoomed-in VLM re-reading (Uni-MuMER / dots / chandra).
"""
import argparse
import json
import os
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\scripts")
from expC_finetune_cayley_ocr import semantic_normalize

# Atomic mathematical & prose tokenizer
TOK_PAT = re.compile(
    r"\\begin\{[a-zA-Z*]+\}|\\end\{[a-zA-Z*]+\}|\\[A-Za-z]+|\$\$|[A-Za-z]{2,}|\d+|['_^=+\-*/|&$,.;:()\[\]{}]"
)

MATH_OP_SET = {"+", "-", "=", "'", "_", "^", "|"}


def tokenize_math_prose(canon: str) -> list[str]:
    return TOK_PAT.findall(canon)


def is_math_token(tok: str) -> bool:
    if tok.startswith("\\"):
        return True
    if tok in MATH_OP_SET:
        return True
    if tok.isdigit():
        return True
    if len(tok) == 1 and tok.isalpha():
        return True
    return False


def align_hyp_to_gold(gold_toks: list[str], hyp_toks: list[str]) -> list[str]:
    """Map each gold token index i -> aligned hypothesis token string (or '' if deleted, or joined span if replaced)."""
    sm = SequenceMatcher(None, gold_toks, hyp_toks, autojunk=False)
    aligned = [""] * len(gold_toks)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                aligned[i1 + k] = hyp_toks[j1 + k]
        elif tag == "replace":
            g_len = i2 - i1
            h_len = j2 - j1
            if g_len == h_len:
                for k in range(g_len):
                    aligned[i1 + k] = hyp_toks[j1 + k]
            else:
                # Assign proportionally / span marker so identical wrong replacements still match across A & B!
                h_span = " ".join(hyp_toks[j1:j2])
                for k in range(g_len):
                    aligned[i1 + k] = h_span if k == 0 else "<SPAN_CONT>"
        elif tag == "delete":
            for k in range(i1, i2):
                aligned[k] = "<DEL>"
    return aligned


def analyze_two_witness(gold_dir: Path, dir_a: Path, dir_b: Path, pages: list[str], name_a: str, name_b: str) -> dict:
    tot = Counter()
    math_tot = Counter()
    per_page = []
    silent_math_examples = []
    silent_all_examples = []

    for key in pages:
        g_raw = (gold_dir / f"{key}.tex").read_text(encoding="utf-8")
        pa = dir_a / f"{key}.tex"
        pb = dir_b / f"{key}.tex"
        if not pa.exists() or not pb.exists():
            continue
        a_raw = pa.read_text(encoding="utf-8", errors="replace")
        b_raw = pb.read_text(encoding="utf-8", errors="replace")

        g_toks = tokenize_math_prose(semantic_normalize(g_raw))
        a_toks = tokenize_math_prose(semantic_normalize(a_raw))
        b_toks = tokenize_math_prose(semantic_normalize(b_raw))

        al_a = align_hyp_to_gold(g_toks, a_toks)
        al_b = align_hyp_to_gold(g_toks, b_toks)

        p_cnt = Counter()
        p_math = Counter()
        for i, gt in enumerate(g_toks):
            at, bt = al_a[i], al_b[i]
            if gt == "$$" or gt == "$":
                continue
            a_ok = (at == gt)
            b_ok = (bt == gt)
            m_flag = is_math_token(gt)

            if a_ok and b_ok:
                cat = "both_right"
            elif at != bt:
                if a_ok or b_ok:
                    cat = "caught_one_right"
                else:
                    cat = "caught_both_wrong_diff"
            else:
                # at == bt and neither equals gt!
                cat = "silent_shared_error"
                ctx = " ".join(g_toks[max(0, i - 3) : min(len(g_toks), i + 4)])
                ex = {"page": key, "gold": gt, "both_pred": at, "ctx": ctx}
                if len(silent_all_examples) < 80:
                    silent_all_examples.append(ex)
                if m_flag and len(silent_math_examples) < 80:
                    silent_math_examples.append(ex)

            p_cnt[cat] += 1
            p_cnt["total"] += 1
            tot[cat] += 1
            tot["total"] += 1
            if not a_ok:
                p_cnt["a_err"] += 1
                tot["a_err"] += 1
            if not b_ok:
                p_cnt["b_err"] += 1
                tot["b_err"] += 1
            if m_flag:
                p_math[cat] += 1
                p_math["total"] += 1
                math_tot[cat] += 1
                math_tot["total"] += 1
                if not a_ok:
                    math_tot["a_err"] += 1
                if not b_ok:
                    math_tot["b_err"] += 1

        per_page.append({
            "page": key,
            "tokens": p_cnt["total"],
            "a_err": p_cnt["a_err"],
            "b_err": p_cnt["b_err"],
            "disagree": p_cnt["caught_one_right"] + p_cnt["caught_both_wrong_diff"],
            "silent_shared": p_cnt["silent_shared_error"],
            "math_tokens": p_math["total"],
            "math_silent_shared": p_math["silent_shared_error"],
        })

    def rates(c):
        n = max(1, c["total"])
        dis = c["caught_one_right"] + c["caught_both_wrong_diff"]
        # Fraction of A's errors caught by disagreement with B
        a_err = max(1, c["a_err"])
        err_catch = (c["a_err"] - c["silent_shared_error"]) / a_err
        return {
            "total_tokens": c["total"],
            "model_a_err_rate": round(c["a_err"] / n, 4),
            "model_b_err_rate": round(c["b_err"] / n, 4),
            "both_right_rate": round(c["both_right"] / n, 4),
            "disagreement_rate": round(dis / n, 4),
            "silent_shared_err_rate": round(c["silent_shared_error"] / n, 4),
            "silent_shared_count": c["silent_shared_error"],
            "oracle_best_of_2_err_rate": round((c["caught_both_wrong_diff"] + c["silent_shared_error"]) / n, 4),
            "fraction_of_A_errors_flagged_by_B": round(err_catch, 4),
        }

    return {
        "model_a": name_a,
        "model_b": name_b,
        "n_pages": len(per_page),
        "all_tokens": rates(tot),
        "math_tokens": rates(math_tot),
        "per_page": per_page,
        "silent_math_examples": silent_math_examples[:40],
        "silent_all_examples": silent_all_examples[:40],
    }


def extract_display_crops(img_path: Path, out_dir: Path, page_key: str) -> list[dict]:
    """Segment a native-DPI Cayley scan into horizontal ink blocks (lines / display equations) via ink projection."""
    out_dir.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    H, W = img.shape
    # Adaptive / Otsu binary ink mask (crop out outer 4% border shadows!)
    mx, my = int(0.04 * W), int(0.03 * H)
    roi = img[my : H - my, mx : W - mx]
    _, bw = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Remove tiny 1-2px speckles
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    # Horizontal ink projection -> contiguous bands separated by >= 14px blank vertical gap
    row_ink = (bw > 0).sum(axis=1)
    active = row_ink >= 8
    bands = []
    in_band = False
    start = 0
    gap = 0
    for y in range(len(active)):
        if active[y]:
            if not in_band:
                start = y
                in_band = True
            gap = 0
        else:
            if in_band:
                gap += 1
                if gap >= 18:
                    bands.append((start, y - gap + 1))
                    in_band = False
    if in_band:
        bands.append((start, len(active)))

    # Filter out header/footer (top 6% or bottom 5%) and tiny bands (<24px tall)
    crops = []
    for idx, (y0, y1) in enumerate(bands):
        bh = y1 - y0
        if bh < 24:
            continue
        gy0, gy1 = y0 + my, y1 + my
        if gy1 < int(0.07 * H) or gy0 > int(0.95 * H):
            continue
        # Horizontal extent of ink in this band
        col_ink = (bw[y0:y1, :] > 0).sum(axis=0)
        xs = np.where(col_ink > 0)[0]
        if len(xs) == 0:
            continue
        gx0 = max(0, int(xs[0]) + mx - 24)
        gx1 = min(W, int(xs[-1]) + mx + 24)
        py0 = max(0, gy0 - 16)
        py1 = min(H, gy1 + 16)
        # Heuristic: display math blocks tend to be either tall (>85px, e.g. fractions/matrices/determinants)
        # OR noticeably indented on the left (>12% of ROI width)
        left_indent_frac = float(xs[0]) / roi.shape[1]
        is_likely_display = (bh >= 85) or (left_indent_frac >= 0.14 and bh >= 35)
        crop_im = img[py0:py1, gx0:gx1]
        cname = f"{page_key}_band{idx:02d}_{'disp' if is_likely_display else 'line'}.png"
        cpath = out_dir / cname
        cv2.imwrite(str(cpath), crop_im)
        crops.append({
            "page": page_key,
            "band_idx": idx,
            "likely_display": is_likely_display,
            "bbox": [gx0, py0, gx1 - gx0, py1 - py0],
            "left_indent_frac": round(left_indent_frac, 3),
            "path": str(cpath),
        })
    return crops


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["consensus", "crop"], required=True)
    ap.add_argument("--gold-dir", default=r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\data\cayley_canon\bench10_gold")
    ap.add_argument("--dir-a")
    ap.add_argument("--dir-b")
    ap.add_argument("--name-a", default="model_a")
    ap.add_argument("--name-b", default="model_b")
    ap.add_argument("--out-json")
    ap.add_argument("--img-dir", default=r"C:\Users\Floris\Documents\elf_workshop_20261225\cayley_lab\bench10\images")
    ap.add_argument("--crop-out", default=r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\data\bench10_native_crops")
    args = ap.parse_args()

    if args.mode == "consensus":
        gdir = Path(args.gold_dir)
        pages = sorted(p.stem for p in gdir.glob("*.tex"))
        res = analyze_two_witness(gdir, Path(args.dir_a), Path(args.dir_b), pages, args.name_a, args.name_b)
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"all_tokens": res["all_tokens"], "math_tokens": res["math_tokens"]}, indent=2))
        print("\nTop silent math shared errors:")
        for ex in res["silent_math_examples"][:15]:
            print(f"  {ex['page']}: GOLD={ex['gold']!r} BOTH={ex['both_pred']!r} | ctx: {ex['ctx']}")
    else:
        idir = Path(args.img_dir)
        cout = Path(args.crop_out)
        all_crops = []
        for p in sorted(idir.glob("*.png")):
            cs = extract_display_crops(p, cout / p.stem, p.stem)
            all_crops.extend(cs)
            n_disp = sum(1 for c in cs if c["likely_display"])
            print(f"  {p.stem}: {len(cs)} bands ({n_disp} likely display math)")
        (cout / "crops_manifest.json").write_text(json.dumps(all_crops, indent=2), encoding="utf-8")
        print(f"Total crops: {len(all_crops)} ({sum(c['likely_display'] for c in all_crops)} likely displays)")
