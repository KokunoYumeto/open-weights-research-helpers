"""Experiment D (Part 2): Native-DPI Block-Sliced OCR vs Full-Page OCR on Cayley bench10.

Tests the resolution hypothesis directly: does slicing a 2242x3016 Cayley scan into horizontal
ink blocks (zero downscaling for every formula/line!) cut prime, subscript, exponent, and
vinculum errors compared to standard full-page (1536px) inference with the EXACT same model?
"""
import argparse
import gc
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\scripts")
from cayley_canon import extract_math_tokens, GREEK_PAT, lev_dist
from expC_finetune_cayley_ocr import (
    CAYLEY_PROMPT,
    generate_one,
    load_base_model,
    resize_image,
    semantic_normalize,
)

BLOCK_MANIFEST = Path(r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\data\bench10_display_eval\manifest.json")
BENCH10_JSON = Path(r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\data\cayley_full_canon\v1_bench10.json")

BLOCK_PROMPT = (
    "Transcribe this cropped excerpt from a 19th-century English mathematics page (Arthur Cayley) "
    "into faithful standard LaTeX. Preserve every mathematical symbol, Greek letter, prime (', '', '''), "
    "subscript, superscript, overline (\\overline{...}), fraction, determinant (\\begin{vmatrix}...\\end{vmatrix}), "
    "sign, and prose word verbatim. Output ONLY the transcription of this excerpt."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-kind", required=True, choices=["dots", "chandra"])
    ap.add_argument("--adapter", default="NONE")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-side", type=int, default=2242)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, processor, mpath = load_base_model(args.model_kind, load_4bit=False)
    if args.adapter and args.adapter != "NONE":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    torch.cuda.reset_peak_memory_stats()

    mf = json.loads(BLOCK_MANIFEST.read_text(encoding="utf-8"))
    b10 = json.loads(BENCH10_JSON.read_text(encoding="utf-8"))
    b10_by_key = {f"v{x['vol']:02d}_p{x['page']:03d}": x for x in b10}

    tot_ed = tot_len = tot_gref = tot_gerr = tot_wm = tot_wr = 0
    tot_deltas = Counter()
    per_page = []

    for rec in mf:
        key = rec["key"]
        it = b10_by_key[key]
        t0 = time.perf_counter()
        parts = []
        tot_tok = 0
        for b in rec["blocks"]:
            pil = resize_image(Image.open(b["path"]), args.max_side)
            # Small blocks need far fewer max tokens than full pages
            max_tok = 1024 if b["h_px"] >= 250 else 512
            raw, _, nt = generate_one(args.model_kind, model, processor, pil, BLOCK_PROMPT, max_tok)
            parts.append(raw.strip())
            tot_tok += nt
        dt = time.perf_counter() - t0
        full_pred = "\n\n".join(parts) + "\n"
        (out_dir / f"{key}.tex").write_text(full_pred, encoding="utf-8")

        g = semantic_normalize(Path(it["tex"]).read_text(encoding="utf-8"))
        h = semantic_normalize(full_pred)
        ed = lev_dist(g, h)
        tot_ed += ed
        tot_len += len(g)

        gg, hg = Counter(GREEK_PAT.findall(g)), Counter(GREEK_PAT.findall(h))
        g_ref = sum(gg.values())
        g_err = sum((gg - hg).values()) + sum((hg - gg).values())
        tot_gref += g_ref
        tot_gerr += g_err

        gm, hm = extract_math_tokens(g), extract_math_tokens(h)
        deltas = {k: abs(gm[k] - hm[k]) for k in gm}
        for k, v in deltas.items():
            tot_deltas[k] += v

        def words(s):
            return re.findall(r"[a-z]{2,}", re.sub(r"\\[A-Za-z]+", " ", s).lower())

        gw, hw = Counter(words(g)), Counter(words(h))
        wm = sum((gw & hw).values())
        tot_wm += wm
        tot_wr += sum(gw.values())

        p_rec = {
            "key": key, "n_blocks": len(rec["blocks"]), "sec": round(dt, 1), "tok": tot_tok,
            "sem_cer": round(ed / max(1, len(g)), 4),
            "word_rec": round(wm / max(1, sum(gw.values())), 4),
            "greek_err": g_err, "greek_ref": g_ref, "deltas": deltas,
        }
        per_page.append(p_rec)
        print(f"  [NATIVE-BLK] {key} ({len(rec['blocks']):2d} blks) | {dt:5.1f}s | sem_cer={p_rec['sem_cer']*100:5.2f}% | w_rec={p_rec['word_rec']*100:5.1f}% | greek={g_err}/{g_ref}", flush=True)

    summary = {
        "model_kind": args.model_kind,
        "adapter": args.adapter,
        "mode": "native_dpi_block_sliced",
        "max_side": args.max_side,
        "avg_sec_per_page": round(sum(r["sec"] for r in per_page) / max(1, len(per_page)), 2),
        "peak_vram_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "sem_cer": round(tot_ed / max(1, tot_len), 4),
        "word_rec": round(tot_wm / max(1, tot_wr), 4),
        "greek_err": tot_gerr,
        "greek_ref": tot_gref,
        "math_deltas": dict(tot_deltas),
        "per_page": per_page,
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== NATIVE-DPI SUMMARY: sem_cer={summary['sem_cer']*100:.2f}% | w_rec={summary['word_rec']*100:.2f}% | greek={tot_gerr}/{tot_gref} | avg={summary['avg_sec_per_page']}s/pg ===", flush=True)


if __name__ == "__main__":
    main()
