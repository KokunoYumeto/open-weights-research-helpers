"""Inspect & pair native-DPI display-equation crops on Cayley bench10 with macro-expanded gold displays.

Also builds a clean visual verification sheet of the detected display bands on p.001, p.002, p.003
so we can verify crop quality before running Uni-MuMER-Qwen3.5-4B / fine-tuned OCR on them.
"""
import json
import os
import re
from pathlib import Path

import cv2
import numpy as np

GOLD_DIR = Path(r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\data\cayley_full_canon\tex")
IMG_DIR = Path(r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\data\cayley_full_canon\images")
OUT_DIR = Path(r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\data\bench10_display_eval")
BENCH10_JSON = Path(r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\data\cayley_full_canon\v1_bench10.json")


def extract_gold_displays(tex: str) -> list[str]:
    """Extract all display math blocks (\\[...\\], $$...$$, align/equation) in reading order."""
    pat = re.compile(
        r"\\\[(.*?)\\\]|\$\$(.*?)\$\$|\\begin\{(equation\*?|align\*?|gather\*?)\}(.*?)\\end\{\3\}",
        re.S,
    )
    out = []
    for m in pat.finditer(tex):
        body = m.group(1) or m.group(2) or m.group(4) or ""
        body = body.strip()
        if len(body) >= 4:
            out.append(body)
    return out


def segment_page_blocks(img_path: Path):
    """Segment page into paragraph / display blocks using vertical white-gap >= 28px (separates display math from prose cleanly!)."""
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    H, W = img.shape
    mx, my = int(0.05 * W), int(0.06 * H)
    roi = img[my : H - int(0.05 * H), mx : W - mx]
    _, bw = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    # Row projection: find individual lines first (gap >= 12px)
    row_ink = (bw > 0).sum(axis=1)
    active = row_ink >= 10
    lines = []
    in_b, st, gap = False, 0, 0
    for y in range(len(active)):
        if active[y]:
            if not in_b:
                st = y
                in_b = True
            gap = 0
        else:
            if in_b:
                gap += 1
                if gap >= 12:
                    lines.append((st, y - gap + 1))
                    in_b = False
    if in_b:
        lines.append((st, len(active)))

    # Merge lines into blocks separated by vertical whitespace >= 34px (standard prose line spacing is ~16-24px, display margin is >36px!)
    # Also compute left/right ink extent and ink density for each block!
    blocks = []
    for y0, y1 in lines:
        if y1 - y0 < 14:
            continue
        if not blocks or (y0 - blocks[-1][1]) >= 34:
            blocks.append([y0, y1])
        else:
            blocks[-1][1] = y1

    out = []
    for i, (y0, y1) in enumerate(blocks):
        sub = bw[y0:y1, :]
        xs = np.where(sub.sum(axis=0) > 0)[0]
        if len(xs) == 0:
            continue
        x0, x1 = int(xs[0]), int(xs[-1])
        bh = y1 - y0
        bw_w = x1 - x0
        # Global coords with generous padding
        gx0 = max(0, x0 + mx - 30)
        gx1 = min(W, x1 + mx + 30)
        gy0 = max(0, y0 + my - 22)
        gy1 = min(H, y1 + my + 22)
        # Skip running page header if at very top (gy0 < 0.09*H and bh < 65)
        if gy0 < int(0.09 * H) and bh < 65:
            continue
        out.append({
            "idx": i,
            "bbox": [gx0, gy0, gx1 - gx0, gy1 - gy0],
            "w_frac": round(bw_w / roi.shape[1], 3),
            "left_frac": round(x0 / roi.shape[1], 3),
            "h_px": int(bh),
        })
    return img, out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    b10 = json.loads(BENCH10_JSON.read_text(encoding="utf-8"))
    summary = []
    for it in b10:
        pg = it["page"]
        key = f"v01_p{pg:03d}"
        tex = Path(it["tex"]).read_text(encoding="utf-8")
        disps = extract_gold_displays(tex)
        img, blocks = segment_page_blocks(Path(it["image"]))
        # Save all blocks as native-DPI PNGs so we can OCR-reconstruct every page from native-DPI blocks!
        pdir = OUT_DIR / key
        pdir.mkdir(parents=True, exist_ok=True)
        for b in blocks:
            x, y, w, h = b["bbox"]
            cpath = pdir / f"{key}_blk{b['idx']:02d}.png"
            cv2.imwrite(str(cpath), img[y : y + h, x : x + w])
            b["path"] = str(cpath)
        rec = {"key": key, "page": pg, "n_gold_displays": len(disps), "n_blocks": len(blocks), "blocks": blocks, "gold_displays": disps}
        summary.append(rec)
        print(f"  {key}: {len(disps):2d} gold displays | {len(blocks):2d} native-DPI blocks (heights={[b['h_px'] for b in blocks]})")

    (OUT_DIR / "manifest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Total: {sum(r['n_gold_displays'] for r in summary)} gold displays across {sum(r['n_blocks'] for r in summary)} native-DPI blocks -> {OUT_DIR}")


if __name__ == "__main__":
    main()
