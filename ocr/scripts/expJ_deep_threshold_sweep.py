"""Extended threshold & per-place diagnostic sweep for Experiment J Tier-0 QLoRA verifier.

1. Evaluates the full extended operating-point curve (down to <= 1.50 places/pg!) on strictly blind
   benchmark_18p for 1/2-union (dots_i3a_2bands + chandra_i3b_1x) using BOTH chandra bbox and
   standalone Tesseract equation-aware crops, saving exact per-place probabilities so every
   dismissed error or retained false positive can be audited directly.
2. Evaluates Experiment J QLoRA (standalone Tesseract cropper) on the 98 real 2-architecture
   disagreements of unseen 1882 French Cauchy S1 Vol. 1 pp. 25-45 (dots_i3a_2bands vs chandra_i3b_2bands)
   to quantify resolution rate on real Didot w/omega, nu/v, o/0 glyphs.
"""
import collections
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

PILOT = Path(r"C:\Users\Floris\Documents_bulk\gemini_transcription_pilot_20261225")
LAB = Path(r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225")
HF_F = Path(r"F:\user\Documents\ag_reader\gemini\hf_models")

sys.path.insert(0, str(PILOT))
sys.path.insert(0, str(LAB / "scripts"))
import eval_local_witness_b as ev
import eval_local_consensus as ec
import eval_finetuned_pair as fp
import expH_tier0_crop_filter as eh
import build_expJ_crop_dataset as bj
import expJ_train_and_eval_tier0 as ej

ALL_PAGES = ec.ALL_PAGES
WA_NAMES = ["helium_low_1_P1", "carbon_low_2", "neon_low_2_P1", "neon_low_1_P1", "hydrogen_low_2_P1", "claude_opus_low_1"]


def score_pair(model, proc, choice_ids, device, crop: Image.Image, pre: str, post: str, va: str, vb: str) -> dict:
    with torch.inference_mode():
        inp1 = ej.make_inputs(proc, crop, pre, post, va, vb, device)
        out1 = model(**inp1, use_cache=False, logits_to_keep=1)
        pf = F.softmax(out1.logits[0, -1, choice_ids].float(), dim=-1).cpu().tolist()
        del inp1, out1

        inp2 = ej.make_inputs(proc, crop, pre, post, vb, va, device)
        out2 = model(**inp2, use_cache=False, logits_to_keep=1)
        pr = F.softmax(out2.logits[0, -1, choice_ids].float(), dim=-1).cpu().tolist()
        del inp2, out2

    p_a = 0.5 * (pf[0] + pr[1])
    p_b = 0.5 * (pf[1] + pr[0])
    p_u = 0.5 * (pf[2] + pr[2])
    agree_a = (pf[0] > pf[1] and pf[0] > pf[2]) and (pr[1] > pr[0] and pr[1] > pr[2])
    agree_b = (pf[1] > pf[0] and pf[1] > pf[2]) and (pr[0] > pr[1] and pr[0] > pr[2])
    return {
        "p_a": round(p_a, 4),
        "p_b": round(p_b, 4),
        "p_u": round(p_u, 4),
        "agree_a": agree_a,
        "agree_b": agree_b,
        "pf": [round(x, 4) for x in pf],
        "pr": [round(x, 4) for x in pr],
    }


def sweep_union(model, proc, choice_ids, device, loc_sets: list[dict], use_tess: bool, label: str) -> dict:
    gold = ev.load_witness_a("gold")
    trimmed_imgs = {pid: eh.trim_margins_coords(Image.open(eh.SCAN_MAP[pid]), pad=24) for pid in ALL_PAGES}
    if use_tess:
        tsv_by_page = {pid: bj.extract_tsv_lines(trimmed_imgs[pid]) for pid in ALL_PAGES}
    else:
        blocks_by_page = {pid: eh.parse_chandra_blocks(pid) for pid in ALL_PAGES}

    score_cache = {}
    per_wa_places = {}
    gerrs_by_wa = {}

    for wa_name in WA_NAMES:
        wa = ev.load_witness_a(wa_name)
        per_wa_places[wa_name] = {}
        gerrs_by_wa[wa_name] = {}
        for pid in ALL_PAGES:
            T, places = ec.align_others_to_base(wa[pid], [ls[pid] for ls in loc_sets])
            gerrs = ec.gold_error_spans(wa[pid], gold[pid])
            gerrs_by_wa[wa_name][pid] = gerrs
            kept = [p for p in places if not eh.is_stage0_macro_noise(p["v_base"], p["readings"], wa[pid], [ls[pid] for ls in loc_sets])]
            sp = []
            for p in kept:
                a, b = p["a"], p["b"]
                va = p["v_base"]
                dis_rs = [r for r in p["readings"] if ev.norm(r) != ev.norm(va)]
                vb = collections.Counter(dis_rs).most_common(1)[0][0] if dis_rs else ""
                pre = " ".join(T[max(0, a - 6) : a])
                post = " ".join(T[b : min(len(T), b + 6)])
                ckey = (pid, pre, va, vb, post)
                if ckey not in score_cache:
                    crop = bj.localize_strip(trimmed_imgs[pid], tsv_by_page[pid], T, a, b, vb) if use_tess else eh.crop_strip_for_place(trimmed_imgs[pid], blocks_by_page[pid], T, a, b, vb)
                    score_cache[ckey] = score_pair(model, proc, choice_ids, device, crop, pre, post, va or "(empty)", vb or "(empty)")
                is_err = any((a <= ge["a"] <= b if ge["a"] == ge["b"] else a < ge["b"] and b > ge["a"]) for ge in gerrs)
                sp.append({
                    "a": a, "b": b, "va": va, "vb": vb, "pre": pre, "post": post,
                    "n_dis": p["n_dis"], "top_agree": p["top_agree"], "is_gold_err": is_err,
                    **score_cache[ckey],
                })
            per_wa_places[wa_name][pid] = sp

    # Extended rule sweep down to <= 1.50 places/pg!
    rules = [
        ("ALL_RAW", lambda x: True),
        ("2/2_ONLY", lambda x: x["n_dis"] >= 2),
        ("2/2_AGREE_ONLY", lambda x: x["n_dis"] >= 2 and x["top_agree"] >= 2),
        ("2/2 OR p_a<0.55", lambda x: x["n_dis"] >= 2 or x["p_a"] < 0.55),
        ("2/2 OR p_a<0.50", lambda x: x["n_dis"] >= 2 or x["p_a"] < 0.50),
        ("2/2 OR p_a<0.45", lambda x: x["n_dis"] >= 2 or x["p_a"] < 0.45),
        ("2/2 OR p_a<0.40", lambda x: x["n_dis"] >= 2 or x["p_a"] < 0.40),
        ("2/2 OR p_a<0.35", lambda x: x["n_dis"] >= 2 or x["p_a"] < 0.35),
        ("2/2 OR p_a<0.30", lambda x: x["n_dis"] >= 2 or x["p_a"] < 0.30),
        ("2/2 OR p_a<0.25", lambda x: x["n_dis"] >= 2 or x["p_a"] < 0.25),
        ("2/2 OR p_b>=0.40", lambda x: x["n_dis"] >= 2 or x["p_b"] >= 0.40),
        ("2/2 OR p_b>=0.50", lambda x: x["n_dis"] >= 2 or x["p_b"] >= 0.50),
        ("2/2 OR p_b>=0.60", lambda x: x["n_dis"] >= 2 or x["p_b"] >= 0.60),
        ("2/2 OR agree_b", lambda x: x["n_dis"] >= 2 or x["agree_b"]),
        ("(2/2 & p_a<0.75) OR p_a<0.40", lambda x: (x["n_dis"] >= 2 and x["p_a"] < 0.75) or x["p_a"] < 0.40),
        ("(2/2 & p_a<0.70) OR p_a<0.35", lambda x: (x["n_dis"] >= 2 and x["p_a"] < 0.70) or x["p_a"] < 0.35),
        ("(2/2 & p_a<0.70) OR p_b>=0.50", lambda x: (x["n_dis"] >= 2 and x["p_a"] < 0.70) or x["p_b"] >= 0.50),
        ("(2/2 & p_a<0.65) OR p_b>=0.55", lambda x: (x["n_dis"] >= 2 and x["p_a"] < 0.65) or x["p_b"] >= 0.55),
        ("(2/2 & not agree_a) OR p_b>=0.50", lambda x: (x["n_dis"] >= 2 and not x["agree_a"]) or x["p_b"] >= 0.50),
        ("(2/2 & not agree_a) OR agree_b", lambda x: (x["n_dis"] >= 2 and not x["agree_a"]) or x["agree_b"]),
        ("(2/2_AGREE) OR p_b>=0.50", lambda x: (x["n_dis"] >= 2 and x["top_agree"] >= 2) or x["p_b"] >= 0.50),
        ("(2/2_AGREE) OR p_a<0.35", lambda x: (x["n_dis"] >= 2 and x["top_agree"] >= 2) or x["p_a"] < 0.35),
        ("p_b >= 0.50", lambda x: x["p_b"] >= 0.50),
        ("agree_b ONLY", lambda x: x["agree_b"]),
    ]

    by_wa = {w: {} for w in WA_NAMES}
    agg = {}
    print(f"\n=== EXTENDED SWEEP: {label} (unique crops={len(score_cache)}) ===", flush=True)
    for rname, rfn in rules:
        c_sum, t_sum, f_sum = 0, 0, 0.0
        for wa_name in WA_NAMES:
            fl_tot, ca_tot, g_tot = 0, 0, 0
            for pid in ALL_PAGES:
                fl = [x for x in per_wa_places[wa_name][pid] if rfn(x)]
                fl_tot += len(fl)
                gerrs = gerrs_by_wa[wa_name][pid]
                g_tot += len(gerrs)
                for ge in gerrs:
                    ga, gb = ge["a"], ge["b"]
                    hit = any(x["a"] <= ga <= x["b"] for x in fl) if ga == gb else any(x["a"] < gb and x["b"] > ga for x in fl)
                    if hit:
                        ca_tot += 1
            fpg = round(fl_tot / 18.0, 2)
            wa_c = eh.BATCH_WA_CENTS.get(wa_name, 0.0)
            bc = round(wa_c + fpg * eh.ARBITER_CENTS_PER_PLACE, 2) if wa_c > 0 else None
            by_wa[wa_name][rname] = {"flags_per_pg": fpg, "caught": ca_tot, "total": g_tot, "recall": round(ca_tot / max(1, g_tot), 4), "batch_cpg": bc}
            c_sum += ca_tot
            t_sum += g_tot
            f_sum += fpg
        f_avg = round(f_sum / 6.0, 2)
        he = by_wa["helium_low_1_P1"][rname]
        ca = by_wa["carbon_low_2"][rname]
        hy = by_wa["hydrogen_low_2_P1"][rname]
        op = by_wa["claude_opus_low_1"][rname]
        agg[rname] = {
            "avg_flags_per_pg": f_avg,
            "caught": c_sum,
            "total": t_sum,
            "recall": round(c_sum / max(1, t_sum), 4),
            "helium": f"{he['caught']}/{he['total']} ({he['flags_per_pg']}/pg, {he['batch_cpg']}c)",
            "carbon": f"{ca['caught']}/{ca['total']} ({ca['flags_per_pg']}/pg, {ca['batch_cpg']}c)",
            "hydrogen": f"{hy['caught']}/{hy['total']} ({hy['flags_per_pg']}/pg)",
            "opus_low": f"{op['caught']}/{op['total']} ({op['flags_per_pg']}/pg)",
        }
        print(
            f"  {rname:32s} | avg={f_avg:4.2f}/pg | 6-base={c_sum:2d}/{t_sum} ({100*c_sum/t_sum:5.1f}%) | "
            f"He={he['caught']}/{he['total']} ({he['flags_per_pg']:4.2f}, {he['batch_cpg']:4.2f}c) | "
            f"Ca={ca['caught']}/{ca['total']} ({ca['flags_per_pg']:4.2f}, {ca['batch_cpg']:4.2f}c)",
            flush=True,
        )
    return {"aggregate": agg, "by_wa": by_wa, "places_helium": per_wa_places["helium_low_1_P1"], "places_carbon": per_wa_places["carbon_low_2"]}


def eval_cauchy_didot(model, proc, choice_ids, device) -> dict:
    """Apply Exp J QLoRA (standalone Tesseract cropper) to unseen 1882 French Cauchy S1 V01 pp. 25-45."""
    import difflib, zipfile, io
    zip_p = Path(r"C:\Users\Floris\Documents_bulk\high_dpi_multicopy_scans\Cauchy_Oeuvres\oeuvresdaugusti101caucrich\oeuvresdaugusti101caucrich_jp2.zip")
    d_dir = LAB / "runs/expI3a_dots_4lang_lora/eval_french/cauchy_s1v1_p25_45"
    c_dir = LAB / "runs/expI3b_chandra_4lang_qlora/eval_french/cauchy_s1v1_p25_45"
    zf = zipfile.ZipFile(zip_p, "r")
    jp2s = sorted(m for m in zf.namelist() if m.lower().endswith(".jp2") and not m.startswith("__MACOSX"))

    rows = []
    counts = collections.Counter()
    didot_cats = collections.defaultdict(lambda: collections.Counter())
    for pnum in range(25, 46):
        dp = d_dir / f"p{pnum:04d}.tex"
        cp = c_dir / f"p{pnum:04d}.tex"
        if not (dp.exists() and cp.exists()):
            continue
        td, tc = dp.read_text(encoding="utf-8"), cp.read_text(encoding="utf-8")
        T, U = ev.toks(td), ev.toks(tc)
        diffs = []
        for tag, a, b, c, d in difflib.SequenceMatcher(None, T, U, autojunk=False).get_opcodes():
            if tag == "equal":
                continue
            vd, vc = " ".join(T[a:b]), " ".join(U[c:d])
            if ev.norm(vd) == ev.norm(vc):
                continue
            if {vd, vc} == {"-", ""} and ev.is_prose_hyphen(T[max(0, a - 1) : a], T[b : b + 1]):
                continue
            diffs.append((a, b, vd, vc))
        if not diffs:
            continue
        im = Image.open(io.BytesIO(zf.read(jp2s[pnum - 1]))).convert("RGB")
        trimmed = bj.trim_margins_img(im, pad=24)
        tsv = bj.extract_tsv_lines(trimmed)
        for a, b, vd, vc in diffs:
            pre = " ".join(T[max(0, a - 6) : a])
            post = " ".join(T[b : min(len(T), b + 6)])
            crop = bj.localize_strip(trimmed, tsv, T, a, b, vc)
            sc = score_pair(model, proc, choice_ids, device, crop, pre, post, vd or "(empty)", vc or "(empty)")
            if sc["agree_a"] and sc["p_a"] >= 0.70:
                dec = "PICK_DOTS"
            elif sc["agree_b"] and sc["p_b"] >= 0.70:
                dec = "PICK_CHANDRA"
            else:
                dec = "ESCALATE"
            counts[dec] += 1
            pair_set = {vd, vc}
            if pair_set == {"w", "\\omega"}:
                didot_cats["w_vs_omega"][dec] += 1
            elif pair_set == {"v", "\\nu"}:
                didot_cats["v_vs_nu"][dec] += 1
            elif pair_set == {"o", "0"}:
                didot_cats["o_vs_0"][dec] += 1
            rows.append({"page": pnum, "vd": vd, "vc": vc, "pre": pre, "post": post, "decision": dec, **sc})
    zf.close()
    n = len(rows)
    res = {
        "n_diffs": n,
        "pages": 21,
        "raw_per_pg": round(n / 21.0, 2),
        "decisions": dict(counts),
        "escalated_per_pg": round(counts["ESCALATE"] / 21.0, 2),
        "resolved_pct": round(100.0 * (counts["PICK_DOTS"] + counts["PICK_CHANDRA"]) / max(1, n), 1),
        "didot_breakdown": {k: dict(v) for k, v in didot_cats.items()},
        "sample_rows": rows[:30],
    }
    print(f"\n=== UNSEEN 1882 FRENCH CAUCHY S1 V01 pp.25-45 (dots_i3a vs chandra_i3b) ===", flush=True)
    print(json.dumps({k: v for k, v in res.items() if k != "sample_rows"}, indent=2, ensure_ascii=False), flush=True)
    return res


def main():
    t0 = time.perf_counter()
    mpath = str(HF_F / "Qwen__Qwen3-VL-8B-Instruct")
    proc = AutoProcessor.from_pretrained(mpath)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    base = Qwen3VLForConditionalGeneration.from_pretrained(mpath, dtype=torch.bfloat16, device_map="cuda:0", quantization_config=bnb)
    model = PeftModel.from_pretrained(base, str(LAB / "runs/expJ_tier0_crop_verifier_qlora/best")).eval()
    tok = proc.tokenizer
    choice_ids = torch.tensor(
        [tok.encode("1", add_special_tokens=False)[-1], tok.encode("2", add_special_tokens=False)[-1], tok.encode("?", add_special_tokens=False)[-1]],
        device="cuda:0", dtype=torch.long,
    )

    d_i3_2b = fp.load_dir(LAB / "runs/expI3a_dots_4lang_lora/eval_bench18_2bands")
    c_i3_1x = fp.load_dir(LAB / "runs/expI3b_chandra_4lang_qlora/eval_bench18_1x")

    sw_ch = sweep_union(model, proc, choice_ids, "cuda:0", [d_i3_2b, c_i3_1x], use_tess=False, label="EXP-J BEST (chandra bbox)")
    sw_ts = sweep_union(model, proc, choice_ids, "cuda:0", [d_i3_2b, c_i3_1x], use_tess=True, label="EXP-J BEST (standalone tesseract)")
    cauchy = eval_cauchy_didot(model, proc, choice_ids, "cuda:0")

    out = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "expJ_chandra_bbox_extended": sw_ch,
        "expJ_tesseract_extended": sw_ts,
        "cauchy_s1v1_p25_45_tier0": cauchy,
    }
    out_p = LAB / "results/expJ_extended_and_cauchy_audit.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved -> {out_p} ({out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
