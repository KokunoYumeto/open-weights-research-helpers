"""Experiment H: FREE Local Tier-0 Zoomed-Crop Visual Verifier (Symmetrized First-Token Logprobs).

Tests whether a free local VLM (Qwen3-VL-8B-Instruct 4-bit NF4, single forward pass per
order = ~0.35s/place) inspecting native-DPI zoomed scan strips localized from chandra2
block bboxes can dismiss obvious single-model local OCR glitches while escalating true
Witness-A errors to the paid Gemini 4 Neon (Low) blind arbiter (~0.43 cents/place Batch).

Measures the full cost-vs-recall operating curve across Frontier-at-Low Witness A baselines:
  - carbon_low_2      (1.54 c/pg Batch)
  - helium_low_1_P1   (0.88 c/pg Batch)
  - neon_low_2_P1     (2.12 c/pg Batch)
  - hydrogen_low_2_P1
  - claude_opus_low_1
compared directly to 2-Frontier Batch (Carbon Low 2p + Helium Low 1p + arbiter = 2.63 c/pg)
and paid Claude Haiku 5.5 high (REF_HAIKU).
"""
import argparse
import collections
import difflib
import gc
import html
import json
import math
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from bs4 import BeautifulSoup
from PIL import Image

PILOT = Path(r"C:\Users\Floris\Documents_bulk\gemini_transcription_pilot_20261225")
LAB_ROOT = Path(r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225")
LAB_OUT = LAB_ROOT / "results" / "witness_b_18p"
HF_F = Path(r"F:\user\Documents\ag_reader\gemini\hf_models")

sys.path.insert(0, str(PILOT))
sys.path.insert(0, str(LAB_ROOT / "scripts"))
import eval_local_witness_b as ev
import eval_local_consensus as ec

ALL_PAGES = ec.ALL_PAGES
SCAN_MAP = {}
for sub in ("scans", r"pack_b\scans", r"pack_c\scans"):
    for p in (PILOT / sub).glob("*.png"):
        if not p.stem.endswith(("a", "b")):
            SCAN_MAP[p.stem] = p

BATCH_WA_CENTS = {
    "carbon_low_2": 1.54,
    "helium_low_1_P1": 0.88,
    "neon_low_2_P1": 2.12,
    "neon_low_1_P1": 1.89,
    "hydrogen_low_2_P1": 0.0,
    "claude_opus_low_1": 0.0,
}
ARBITER_CENTS_PER_PLACE = 0.43


def trim_margins_coords(pil: Image.Image, pad: int = 24):
    rgb = pil.convert("RGB")
    arr = np.asarray(rgb)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    ys, xs = np.where(gray < 235)
    if len(ys) < 100:
        return rgb
    h, w = gray.shape
    return rgb.crop((max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad), min(w, int(xs.max()) + pad), min(h, int(ys.max()) + pad)))


def parse_chandra_blocks(pid: str) -> list[dict]:
    raw_p = LAB_OUT / "chandra2" / "raw" / f"{pid}.raw.txt"
    raw = raw_p.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(raw, "html.parser")
    blocks = []
    for d in soup.find_all("div", attrs={"data-bbox": True}):
        label = (d.get("data-label") or "").strip()
        if label in ("Page-Header", "Page-Footer"):
            continue
        bb_str = (d.get("data-bbox") or "").strip().split()
        if len(bb_str) != 4:
            continue
        try:
            bbox = [int(float(x)) for x in bb_str]
        except ValueError:
            continue
        txt = html.unescape(d.get_text(" ", strip=True))
        toks = ev.toks(txt)
        blocks.append({"bbox": bbox, "label": label, "text": txt, "toks": toks, "tok_set": set(toks)})
    return blocks


def is_stage0_macro_noise(v_base: str, readings: list[str], base_full: str, loc_fulls: list[str]) -> bool:
    """Strictly generic Stage-0 filter for non-error custom-macro / footnote-relocation mismatches."""
    vb = v_base.strip()
    non_eq = [r.strip() for r in readings if ev.norm(r) != ev.norm(vb)]
    if not non_eq:
        return True
    # 1. Claude \Cb macro vs standard LaTeX \begin{Bmatrix} / \end{Bmatrix}
    def is_bmatrix_macro(a, b):
        if a == r"\Cb" and "Bmatrix" in b:
            return True
        if a == "" and b in (r"\end Bmatrix", r"\begin Bmatrix", "Bmatrix"):
            return True
        if a in (r"\Cb", "") and b in (r"\begin Bmatrix", r"\end Bmatrix"):
            return True
        return False

    if all(is_bmatrix_macro(vb, r) for r in non_eq):
        return True

    # 2. Inline \Fn N footnote marker vs ^(N) / (N)
    if re.fullmatch(r"\\Fn(?:\s+\d+)?", vb) and all(re.match(r"^\^?\s*\(?\s*\d*\)?", r) for r in non_eq):
        return True

    # 3. Pure footnote body relocation (long >6 token span deleted/inserted identically elsewhere on page)
    vb_toks = vb.split()
    if len(vb_toks) >= 8 and all(r == "" for r in non_eq):
        # Check if same multi-word sequence appears elsewhere in all local witnesses (relocated footnote)
        snippet = " ".join(vb_toks[:6]).lower()
        if all(snippet in " ".join(ev.toks(lf)).lower() for lf in loc_fulls):
            return True
    return False


def crop_strip_for_place(trimmed_img: Image.Image, blocks: list[dict], T: list[str], a: int, b: int, alt_v: str) -> Image.Image:
    w, h = trimmed_img.size
    pre = T[max(0, a - 8) : a]
    mid = T[a:b]
    post = T[b : min(len(T), b + 8)]
    ctx = pre + mid + post
    ctx_set = set(ctx)
    y_frac_est = (0.5 * (a + b)) / max(1, len(T))

    best_blk = None
    best_sc = -1e9
    for blk in blocks:
        if not blk["toks"]:
            continue
        ov = len(ctx_set & blk["tok_set"]) / max(1, len(ctx_set))
        by_mid = 0.5 * (blk["bbox"][1] + blk["bbox"][3]) / 1000.0
        sc = ov - 0.35 * abs(by_mid - y_frac_est)
        if sc > best_sc:
            best_sc = sc
            best_blk = blk

    if best_blk is not None and best_sc > 0.05:
        x0, y0, x1, y1 = best_blk["bbox"]
        py0 = int(y0 / 1000.0 * h)
        py1 = int(y1 / 1000.0 * h)
        bh = py1 - py0
        # If paragraph block is tall (>280px), locate approximate sub-line by token sequence match
        if bh > 280 and len(best_blk["toks"]) > 12:
            # Find best matching token position inside block
            bt = best_blk["toks"]
            best_pos, best_ov = 0, -1
            win = max(6, len(ctx))
            for idx in range(0, max(1, len(bt) - win + 1), 3):
                ov = len(ctx_set & set(bt[idx : idx + win]))
                if ov > best_ov:
                    best_ov = ov
                    best_pos = idx + win // 2
            sub_frac = best_pos / max(1, len(bt))
            yc = py0 + int(sub_frac * bh)
            cy0 = max(0, yc - 170)
            cy1 = min(h, yc + 170)
        else:
            cy0 = max(0, py0 - 65)
            cy1 = min(h, py1 + 65)
    else:
        yc = int(y_frac_est * h)
        cy0 = max(0, yc - 200)
        cy1 = min(h, yc + 200)

    # Ensure sensible minimum & maximum crop height at full native width
    if cy1 - cy0 < 120:
        mid_y = (cy0 + cy1) // 2
        cy0, cy1 = max(0, mid_y - 75), min(h, mid_y + 75)
    if cy1 - cy0 > 460:
        mid_y = (cy0 + cy1) // 2
        cy0, cy1 = max(0, mid_y - 230), min(h, mid_y + 230)

    crop = trimmed_img.crop((0, cy0, w, cy1))
    # Keep crisp native width up to 1450px (avoid OOM / slowness on 2070px wide M2_p052)
    if crop.width > 1450:
        sc = 1450.0 / crop.width
        crop = crop.resize((1450, max(48, int(round(crop.height * sc)))), Image.Resampling.LANCZOS)
    return crop


def load_tier0_vlm(model_choice: str = "qwen3_vl_8b"):
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    mpath = str(HF_F / "Qwen__Qwen3-VL-8B-Instruct")
    proc = AutoProcessor.from_pretrained(mpath)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        mpath, dtype=torch.bfloat16, device_map="cuda:0", quantization_config=bnb
    ).eval()

    tok = proc.tokenizer
    id_1 = tok.encode("1", add_special_tokens=False)[-1]
    id_2 = tok.encode("2", add_special_tokens=False)[-1]
    id_q = tok.encode("?", add_special_tokens=False)[-1]
    choice_ids = torch.tensor([id_1, id_2, id_q], device="cuda:0", dtype=torch.long)

    def score_pair(crop: Image.Image, pre: str, post: str, va: str, vb: str):
        def _one_dir(opt1: str, opt2: str):
            prompt = (
                "Inspect this zoomed horizontal strip from a scanned 19th-century mathematics page.\n"
                "Two candidate transcriptions disagree ONLY at the bracketed [[...]] span:\n"
                f"  Option 1: {pre} [[{opt1}]] {post}\n"
                f"  Option 2: {pre} [[{opt2}]] {post}\n"
                "Compare ONLY against the actual printed ink in the scan (do not auto-correct misprints, "
                "preserve exact spelling, exponents, subscripts, primes, and Greek/Latin letters).\n"
                "Reply with a single character: 1 (if Option 1 matches ink), 2 (if Option 2 matches ink), "
                "or ? (if unclear, missing from crop, or neither matches)."
            )
            conv = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": prompt}]}]
            p_txt = proc.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
            inp = proc(text=[p_txt], images=[crop], return_tensors="pt").to("cuda:0")
            with torch.inference_mode():
                out = model(**inp, use_cache=False)
                logits3 = out.logits[0, -1, choice_ids].float()
                probs = F.softmax(logits3, dim=-1).cpu().tolist()
            del inp, out
            return probs  # [p1, p2, pq]

        pf = _one_dir(va, vb)  # 1=A, 2=B, ?=U
        pr = _one_dir(vb, va)  # 1=B, 2=A, ?=U
        p_a = 0.5 * (pf[0] + pr[1])
        p_b = 0.5 * (pf[1] + pr[0])
        p_u = 0.5 * (pf[2] + pr[2])
        agree_a = (pf[0] > pf[1] and pf[0] > pf[2]) and (pr[1] > pr[0] and pr[1] > pr[2])
        return {
            "p_a": round(p_a, 4),
            "p_b": round(p_b, 4),
            "p_u": round(p_u, 4),
            "agree_a": agree_a,
            "pf": [round(x, 4) for x in pf],
            "pr": [round(x, 4) for x in pr],
        }

    return model, score_pair


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--witness-a", nargs="+", default=["carbon_low_2", "helium_low_1_P1", "neon_low_2_P1", "hydrogen_low_2_P1", "claude_opus_low_1"])
    ap.add_argument("--union", choices=["2model", "3model"], default="2model", help="2model=dots2b+ch1x, 3model=+glm_ocr")
    ap.add_argument("--suffix", default="norm2_ita_sperr")
    args = ap.parse_args()

    gold = ev.load_witness_a("gold")
    loc_names = ["dots_mocr_2bands", "chandra2"] if args.union == "2model" else ["dots_mocr_2bands", "chandra2", "glm_ocr"]
    loc_sets = [ec.load_local(f"{m}_{args.suffix}") for m in loc_names]

    # Preload trimmed native-DPI images and chandra2 bboxes
    trimmed_imgs = {pid: trim_margins_coords(Image.open(SCAN_MAP[pid]), pad=24) for pid in ALL_PAGES}
    blocks_by_page = {pid: parse_chandra_blocks(pid) for pid in ALL_PAGES}

    t0_load = time.perf_counter()
    model, score_pair = load_tier0_vlm()
    print(f"Loaded Qwen3-VL-8B-4bit Tier-0 verifier in {time.perf_counter()-t0_load:.1f}s | vram={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    # Cache VLM scores by (pid, a, b, va, vb) across different Witness A baselines so identical spans aren't re-scored!
    score_cache = {}
    all_results = {}

    for wa_name in args.witness_a:
        wa = ev.load_witness_a(wa_name)
        t_start = time.perf_counter()
        raw_total = 0
        s0_kept_total = 0
        scored_places = []
        tot_gold_errs = 0
        raw_caught = 0
        s0_caught = 0
        gold_errs_by_page = {}

        for pid in ALL_PAGES:
            T, places = ec.align_others_to_base(wa[pid], [ls[pid] for ls in loc_sets])
            gerrs = ec.gold_error_spans(wa[pid], gold[pid])
            gold_errs_by_page[pid] = gerrs
            tot_gold_errs += len(gerrs)
            raw_total += len(places)

            # Stage 0 filter
            kept = []
            for p in places:
                if is_stage0_macro_noise(p["v_base"], p["readings"], wa[pid], [ls[pid] for ls in loc_sets]):
                    continue
                kept.append(p)
            s0_kept_total += len(kept)

            def count_caught(plist):
                c = 0
                for ge in gerrs:
                    ga, gb = ge["a"], ge["b"]
                    if ga == gb:
                        hit = any(fp["a"] <= ga <= fp["b"] for fp in plist)
                    else:
                        hit = any(fp["a"] < gb and fp["b"] > ga for fp in plist)
                    if hit:
                        c += 1
                return c

            raw_caught += count_caught(places)
            s0_caught += count_caught(kept)

            for p in kept:
                a, b = p["a"], p["b"]
                va = p["v_base"]
                # Pick primary local alternative (prefer consensus reading, else first disagreeing model)
                dis_rs = [r for r in p["readings"] if ev.norm(r) != ev.norm(va)]
                vb = collections.Counter(dis_rs).most_common(1)[0][0] if dis_rs else ""
                pre = " ".join(T[max(0, a - 6) : a])
                post = " ".join(T[b : min(len(T), b + 6)])
                ckey = (pid, pre, va, vb, post)
                if ckey in score_cache:
                    sc = score_cache[ckey]
                else:
                    crop = crop_strip_for_place(trimmed_imgs[pid], blocks_by_page[pid], T, a, b, vb)
                    sc = score_pair(crop, pre, post, va or "(empty)", vb or "(empty)")
                    score_cache[ckey] = sc
                scored_places.append({
                    "pid": pid, "a": a, "b": b, "va": va, "vb": vb,
                    "n_dis": p["n_dis"], "top_agree": p["top_agree"],
                    **sc,
                })

        dt = time.perf_counter() - t_start
        wa_c = BATCH_WA_CENTS.get(wa_name, 0.0)
        print(f"\n================ TIER-0 FILTER ({args.union}): WITNESS A = {wa_name} ({tot_gold_errs} true errs, scored in {dt:.1f}s) ================", flush=True)
        print(f"  Raw union  : {raw_total/18:.2f}/pg | caught {raw_caught}/{tot_gold_errs} ({raw_caught/max(1,tot_gold_errs)*100:.1f}%)")
        print(f"  Stage-0 CPU: {s0_kept_total/18:.2f}/pg | caught {s0_caught}/{tot_gold_errs} ({s0_caught/max(1,tot_gold_errs)*100:.1f}%)")
        print(f"  {'Rule (escalate if NOT confident A)':38s} | {'Esc/pg':>6s} | {'p004':>4s} | {'Caught':>7s} | {'Recall':>6s} | {'Batch c/pg':>10s}")
        print("  " + "-" * 86)

        sweep = []
        rules = [
            ("p_a < 0.995 or not agree_A", lambda x: not (x["agree_a"] and x["p_a"] >= 0.995)),
            ("p_a < 0.98  or not agree_A", lambda x: not (x["agree_a"] and x["p_a"] >= 0.98)),
            ("p_a < 0.95  or not agree_A", lambda x: not (x["agree_a"] and x["p_a"] >= 0.95)),
            ("p_a < 0.90  or not agree_A", lambda x: not (x["agree_a"] and x["p_a"] >= 0.90)),
            ("p_a < 0.85  or not agree_A", lambda x: not (x["agree_a"] and x["p_a"] >= 0.85)),
            ("p_a < 0.75  or not agree_A", lambda x: not (x["agree_a"] and x["p_a"] >= 0.75)),
            ("p_a < 0.60  or not agree_A", lambda x: not (x["agree_a"] and x["p_a"] >= 0.60)),
            ("p_a < 0.50 (B or U wins)", lambda x: x["p_a"] < 0.50),
            ("p_b >= 0.50 (B strictly wins)", lambda x: x["p_b"] >= 0.50),
            ("n_dis>=2 OR p_a < 0.85", lambda x: x["n_dis"] >= 2 or x["p_a"] < 0.85),
            ("n_dis>=2 OR p_a < 0.60", lambda x: x["n_dis"] >= 2 or x["p_a"] < 0.60),
        ]
        for rname, fn in rules:
            esc = [x for x in scored_places if fn(x)]
            by_p = collections.defaultdict(list)
            for x in esc:
                by_p[x["pid"]].append(x)
            caught = 0
            for pid, gerrs in gold_errs_by_page.items():
                plist = by_p[pid]
                for ge in gerrs:
                    ga, gb = ge["a"], ge["b"]
                    if ga == gb:
                        hit = any(fp["a"] <= ga <= fp["b"] for fp in plist)
                    else:
                        hit = any(fp["a"] < gb and fp["b"] > ga for fp in plist)
                    if hit:
                        caught += 1
            epg = len(esc) / 18.0
            p004 = len(by_p["B2_p004"])
            tot_c = (wa_c + epg * ARBITER_CENTS_PER_PLACE) if wa_c > 0 else 0.0
            c_str = f"{tot_c:6.2f} c" if wa_c > 0 else "     —"
            print(f"  {rname:38s} | {epg:6.2f} | {p004:4d} | {caught:2d}/{tot_gold_errs:<4d} | {caught/max(1,tot_gold_errs)*100:5.1f}% | {c_str:>10s}", flush=True)
            sweep.append({"rule": rname, "esc_per_pg": round(epg, 2), "p004": p004, "caught": caught, "total": tot_gold_errs, "recall": round(caught / max(1, tot_gold_errs), 4), "batch_cents_pg": round(tot_c, 2) if wa_c > 0 else None})

        all_results[wa_name] = {
            "raw_per_pg": round(raw_total / 18.0, 2),
            "raw_caught": raw_caught,
            "s0_per_pg": round(s0_kept_total / 18.0, 2),
            "s0_caught": s0_caught,
            "tot_gold_errs": tot_gold_errs,
            "sweep": sweep,
            "scored_places": scored_places,
        }

    out_p = LAB_ROOT / "results" / f"expH_tier0_filter_{args.union}.json"
    out_p.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Tier-0 results -> {out_p} | unique crops scored: {len(score_cache)}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
