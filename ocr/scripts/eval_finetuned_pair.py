"""Strict CPU-only audit of Experiment I1 (dots.mocr LoRA) + Experiment I2 (chandra-ocr-2 QLoRA)
and their 2-architecture fine-tuned combinations on the 18-page scan-verified benchmark.

Checks:
1. Per-page token completeness ratio vs gold (explicitly flagging any truncation <0.85 or >1.20)
2. Exact phrase-level German \\Sperr{...} recall & FP count across all 18 pages
3. Strict zero-padding true-error recall & exact Gemini Batch API cost (cents/page) on all 6 Witness A baselines:
   - Pricing verified by d144e497:
     * Carbon Low 2p = 1.54 c/pg
     * Helium Low 1p = 0.88 c/pg
     * Hydrogen Low 2p = 0.48 c/pg (or check actual rates; we print exact formula too)
     * Blind Neon Low arbiter = 0.43 c/place
     * 2-Frontier Batch benchmark (Carbon Low 2p + Helium Low 1p + 0.50 places * 0.43) = 2.63 c/pg
4. Pure-Local 2-Architecture Self-Audit (dots_i1_2bands vs chandra_i2_2bands, $0 full-page cost):
   - Disagreement rate (places/page)
   - True-error capture rate (how many of dots_i1_2bands's real errors vs gold are caught by chandra_i2_2bands, and vice versa)
   - Residual shared errors (errors BOTH local architectures make identically vs gold!)
"""
import collections
import difflib
import json
import re
import sys
from pathlib import Path

PILOT = Path(r"C:\Users\Floris\Documents_bulk\gemini_transcription_pilot_20261225")
LAB = Path(r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225")
sys.path.insert(0, str(PILOT))
sys.path.insert(0, str(LAB / "scripts"))

import eval_local_witness_b as ev
import eval_local_consensus as cons

ALL_PAGES = [pid for _, _, ps in ev.PACKS for pid in ps]

WA_COSTS_BATCH_CPG = {
    "helium_low_1_P1": 0.88,
    "carbon_low_2": 1.54,
}
ARBITER_CENTS_PER_PLACE = 0.43
TWO_FRONTIER_BENCH_CPG = 2.63


def load_dir(p: Path) -> dict[str, str]:
    return {pid: (p / f"{pid}.tex").read_text(encoding="utf-8", errors="replace") for pid in ALL_PAGES}


def extract_sperr_phrases(txt: str) -> list[str]:
    """Brace-balanced extractor for \\Sperr{...} so nested braces (e.g. u_{11}) are never silently missed."""
    out = []
    token = r"\Sperr{"
    i = 0
    n = len(txt)
    while i < n:
        pos = txt.find(token, i)
        if pos == -1:
            break
        start = pos + len(token)
        depth = 1
        j = start
        while j < n and depth > 0:
            ch = txt[j]
            if ch == "\\" and j + 1 < n:
                j += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            j += 1
        inner = txt[start : j - 1] if depth == 0 else txt[start:]
        out.append(re.sub(r"\s+", " ", inner).strip())
        i = j
    return out


def audit_completeness_and_sperr(name: str, preds: dict[str, str], gold: dict[str, str]):
    ratios = []
    outliers = []
    gold_sperr_total = 0
    exact_sperr_hits = 0
    sperr_fps = 0
    sperr_details = {}
    for pid in ALL_PAGES:
        gt = ev.toks(gold[pid])
        pt = ev.toks(preds[pid])
        r = len(pt) / max(1, len(gt))
        ratios.append((pid, len(pt), len(gt), r))
        if r < 0.85 or r > 1.20:
            outliers.append((pid, len(pt), len(gt), round(r, 3)))

        gs = extract_sperr_phrases(gold[pid])
        ps = extract_sperr_phrases(preds[pid])
        gold_sperr_total += len(gs)
        # Multiset exact phrase match (case/punct preserved)
        gc = collections.Counter(gs)
        pc = collections.Counter(ps)
        hits = sum((gc & pc).values())
        fps = sum((pc - gc).values())
        exact_sperr_hits += hits
        sperr_fps += fps
        if gs or ps:
            sperr_details[pid] = {"gold": gs, "pred": ps, "exact_hits": hits, "fps": fps}

    min_r = min(ratios, key=lambda x: x[3])
    max_r = max(ratios, key=lambda x: x[3])
    print(f"\n[AUDIT: {name}]")
    print(f"  Token ratio vs gold: min={min_r[3]:.3f} ({min_r[0]}: {min_r[1]}/{min_r[2]}), "
          f"max={max_r[3]:.3f} ({max_r[0]}: {max_r[1]}/{max_r[2]}), outliers([0.85,1.20])={len(outliers)}")
    for o in outliers:
        print(f"    OUTLIER: {o[0]} pred={o[1]} gold={o[2]} ratio={o[3]}")
    print(f"  Native \\Sperr exact phrases: {exact_sperr_hits}/{gold_sperr_total} exact, FPs={sperr_fps}")
    for pid, d in sperr_details.items():
        if d["gold"] != d["pred"]:
            print(f"    {pid}: gold={d['gold']} | pred={d['pred']}")
    return {
        "min_ratio": min_r, "max_ratio": max_r, "outliers": outliers,
        "sperr_exact": f"{exact_sperr_hits}/{gold_sperr_total}", "sperr_fps": sperr_fps,
        "sperr_details": sperr_details,
    }


def main():
    gold = ev.load_witness_a("gold")
    haiku = ev.load_witness_a("claude_haiku_high_2")
    wa_names = ["helium_low_1_P1", "hydrogen_low_2_P1", "neon_low_1_P1", "neon_low_2_P1", "carbon_low_2", "claude_opus_low_1"]
    was = {n: ev.load_witness_a(n) for n in wa_names}

    dots_1x = load_dir(LAB / "runs/expI1_dots_multiauthor_19c_lora/eval_bench18_1x")
    dots_2b = load_dir(LAB / "runs/expI1_dots_multiauthor_19c_lora/eval_bench18_2bands")
    ch_1x = load_dir(LAB / "runs/expI2_chandra2_multiauthor_19c_qlora/eval_bench18_1x")
    ch_2b = load_dir(LAB / "runs/expI2_chandra2_multiauthor_19c_qlora/eval_bench18_2bands")

    print("=" * 95)
    print("PART 1: TOKEN COMPLETENESS & EXACT \\Sperr{...} PHRASE AUDIT (RAW OUTPUTS, ZERO POST-NORMALIZER)")
    print("=" * 95)
    audits = {}
    for nm, pr in [
        ("dots_i1_1x", dots_1x),
        ("dots_i1_2bands", dots_2b),
        ("chandra_i2_1x", ch_1x),
        ("chandra_i2_2bands", ch_2b),
    ]:
        audits[nm] = audit_completeness_and_sperr(nm, pr, gold)

    print("\n" + "=" * 95)
    print("PART 2: WITNESS B COMPARISON ON ALL 6 FRONTIER-AT-LOW BASELINES (STRICT ZERO-PADDING OVERLAP)")
    print("=" * 95)
    configs = [
        ("REF_HAIKU (paid 2p)", [haiku], "disagree", 1),
        ("dots_i1_1x (RAW)", [dots_1x], "disagree", 1),
        ("dots_i1_2bands (RAW)", [dots_2b], "disagree", 1),
        ("chandra_i2_1x (RAW*)", [ch_1x], "disagree", 1),
        ("chandra_i2_2bands (RAW)", [ch_2b], "disagree", 1),
        ("2/2-dis: dots2b+ch2b", [dots_2b, ch_2b], "disagree", 2),
        ("2/2-agr: dots2b+ch2b", [dots_2b, ch_2b], "agree", 2),
        ("1/2-union: dots2b+ch2b", [dots_2b, ch_2b], "disagree", 1),
        ("2/2-dis: dots2b+ch1x*", [dots_2b, ch_1x], "disagree", 2),
        ("1/2-union: dots2b+ch1x*", [dots_2b, ch_1x], "disagree", 1),
    ]

    all_res = {}
    for focus_wa in wa_names:
        g_tot = sum(len(cons.gold_error_spans(was[focus_wa][p], gold[p])) for p in ALL_PAGES)
        wa_c = WA_COSTS_BATCH_CPG.get(focus_wa)
        hdr_cost = f" | Batch c/pg (vs 2.63)" if wa_c is not None else ""
        print(f"\n--- WITNESS A = {focus_wa} (true errors vs gold = {g_tot}) ---")
        print(f"{'Comparator':28s} | {'Flags/pg':>8s} | {'p004':>4s} | {'Caught':>8s} | {'Recall':>7s}{hdr_cost}")
        print("-" * (66 + (22 if wa_c is not None else 0)))
        all_res[focus_wa] = {}
        for label, lsets, rule, mv in configs:
            r = cons.eval_comparator(focus_wa, was[focus_wa], gold, lsets, rule, mv)
            all_res[focus_wa][label] = r
            cost_str = ""
            if wa_c is not None:
                if label.startswith("REF_HAIKU"):
                    cost_str = " | (paid Haiku ref)"
                else:
                    tot_c = wa_c + r["flags_per_pg"] * ARBITER_CENTS_PER_PLACE
                    delta = tot_c - TWO_FRONTIER_BENCH_CPG
                    cost_str = f" | {tot_c:5.2f} ({delta:+.2f})"
            print(f"{label:28s} | {r['flags_per_pg']:8.2f} | {r['b2_p004_flags']:4d} | "
                  f"{r['gold_errs_caught']:3d}/{r['gold_errs_total']:<4d} | {r['gold_err_recall']*100:6.1f}%{cost_str}")

    print("\n" + "=" * 95)
    print("PART 3: PURE-LOCAL 2-ARCHITECTURE SELF-AUDIT (ZERO FRONTIER WITNESS A!)")
    print("        dots_i1_2bands (base) vs chandra_i2_2bands (comparator), and vice versa")
    print("=" * 95)
    local_self = {}
    for base_nm, base_d, cmp_nm, cmp_d in [
        ("dots_i1_2bands", dots_2b, "chandra_i2_2bands", ch_2b),
        ("chandra_i2_2bands", ch_2b, "dots_i1_2bands", dots_2b),
    ]:
        r = cons.eval_comparator(base_nm, base_d, gold, [cmp_d], "disagree", 1)
        arb_c = r["flags_per_pg"] * ARBITER_CENTS_PER_PLACE
        shared_unflagged = r["gold_errs_total"] - r["gold_errs_caught"]
        print(f"\nBase={base_nm} vs Comparator={cmp_nm}:")
        print(f"  Base true errors vs gold : {r['gold_errs_total']} ({r['gold_errs_total']/18.0:.2f}/pg)")
        print(f"  Disagreements (arbiter)  : {r['flags_total']} ({r['flags_per_pg']:.2f}/pg) | B2_p004={r['b2_p004_flags']}")
        print(f"  True errors FLAGGED      : {r['gold_errs_caught']}/{r['gold_errs_total']} ({r['gold_err_recall']*100:.1f}%)")
        print(f"  Residual SHARED errors   : {shared_unflagged} ({shared_unflagged/18.0:.2f}/pg) — BOTH local models agree wrongly!")
        print(f"  PURE-LOCAL + Blind Neon Low Batch Arbiter cost: {arb_c:.2f} c/pg (vs 2.63 c/pg 2-Frontier = {arb_c - 2.63:+.2f} c/pg!)")
        print(f"  List of ALL {shared_unflagged} residual shared errors ({base_nm} missed by {cmp_nm}):")
        for pid in ALL_PAGES:
            for ge in r["per_page"][pid]["missed"]:
                print(f"    {pid:8s} | local='{ge['v_a']}' vs gold='{ge['v_gold']}'")
        local_self[f"{base_nm}_vs_{cmp_nm}"] = {
            "flags_total": r["flags_total"], "flags_per_pg": r["flags_per_pg"],
            "b2_p004_flags": r["b2_p004_flags"],
            "gold_errs_total": r["gold_errs_total"], "gold_errs_caught": r["gold_errs_caught"],
            "gold_err_recall": r["gold_err_recall"],
            "shared_unflagged": shared_unflagged,
            "shared_per_pg": round(shared_unflagged / 18.0, 2),
            "arbiter_batch_cpg": round(arb_c, 2),
        }

    # Check exact trap union between dots_i1_2bands and chandra_i2_2bands
    print("\n" + "=" * 95)
    print("PART 4: COMBINED HARD TRAP CHECKLIST (dots_i1_2bands vs chandra_i2_2bands vs REF_HAIKU)")
    print("=" * 95)
    traps_d = ev.check_hard_traps(dots_2b)
    traps_c = ev.check_hard_traps(ch_2b)
    traps_c1 = ev.check_hard_traps(ch_1x)
    traps_h = ev.check_hard_traps(haiku)
    for k in traps_d:
        vd, vc, vc1, vh = traps_d[k], traps_c[k], traps_c1[k], traps_h[k]
        if isinstance(vd, bool):
            u = vd or vc
            print(f"  {k:52s} | dots2b={str(vd):5s} | ch2b={str(vc):5s} | union={str(u):5s} | ch1x={str(vc1):5s} | haiku={str(vh):5s}")
        else:
            print(f"  {k:52s} | dots2b={str(vd):5s} | ch2b={str(vc):5s} | max={max(vd,vc):<5d} | ch1x={str(vc1):5s} | haiku={str(vh):5s}")

    out_p = LAB / "results/expI_finetuned_pair_audit.json"
    out_p.write_text(json.dumps({"audits": audits, "witness_a_eval": all_res, "pure_local_self": local_self}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
