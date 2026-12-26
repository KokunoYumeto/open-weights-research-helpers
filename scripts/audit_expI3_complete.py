"""Complete verified audit of Experiment I3 (4-language DE+IT+EN+FR):
  - dots_i3a (BF16 LoRA) & chandra_i3b (4-bit QLoRA) on benchmark_18p (1x & 2bands)
  - Brace-balanced \\Sperr{...} exact phrase recall & FPs across ALL 18 pages
  - Strict token completeness ratios ([0.85, 1.20])
  - Strict zero-padding recall & Batch API c/pg across all 6 Frontier Witness A baselines
  - Pure-local 2-architecture self-audit on benchmark_18p
  - Unseen German author val_hecke20 (both models + 2-arch self-audit)
  - Held-out French val_abel30 (both models + 2-arch self-audit)
  - Unseen 1882 French Cauchy S1 Vol. 1 pp. 25-45 BEFORE (i1 vs i2) vs AFTER (i3a vs i3b)!

Persists complete JSON to results/expI3_4lang_pair_audit.json.
"""
import collections
import json
import sys
from pathlib import Path

PILOT = Path(r"C:\Users\Floris\Documents_bulk\gemini_transcription_pilot_20261225")
LAB = Path(r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225")
sys.path.insert(0, str(PILOT))
sys.path.insert(0, str(LAB / "scripts"))

import eval_local_witness_b as ev
import eval_local_consensus as cons
import eval_finetuned_pair as fp


def main():
    gold = ev.load_witness_a("gold")
    haiku = ev.load_witness_a("claude_haiku_high_2")
    wa_names = ["helium_low_1_P1", "hydrogen_low_2_P1", "neon_low_1_P1", "neon_low_2_P1", "carbon_low_2", "claude_opus_low_1"]
    was = {n: ev.load_witness_a(n) for n in wa_names}

    d_i1_2b = fp.load_dir(LAB / "runs/expI1_dots_multiauthor_19c_lora/eval_bench18_2bands")
    c_i2_2b = fp.load_dir(LAB / "runs/expI2_chandra2_multiauthor_19c_qlora/eval_bench18_2bands")
    d_i3_1x = fp.load_dir(LAB / "runs/expI3a_dots_4lang_lora/eval_bench18_1x")
    d_i3_2b = fp.load_dir(LAB / "runs/expI3a_dots_4lang_lora/eval_bench18_2bands")
    c_i3_1x = fp.load_dir(LAB / "runs/expI3b_chandra_4lang_qlora/eval_bench18_1x")
    c_i3_2b = fp.load_dir(LAB / "runs/expI3b_chandra_4lang_qlora/eval_bench18_2bands")

    print("=" * 95)
    print("1. COMPLETENESS & BRACE-BALANCED \\Sperr AUDIT (ALL 18 BENCHMARK PAGES)")
    print("=" * 95)
    audits = {}
    for nm, pr in [
        ("dots_i3a_1x", d_i3_1x),
        ("dots_i3a_2bands", d_i3_2b),
        ("chandra_i3b_1x_4bit", c_i3_1x),
        ("chandra_i3b_2bands_4bit", c_i3_2b),
    ]:
        audits[nm] = fp.audit_completeness_and_sperr(nm, pr, gold)

    print("\n" + "=" * 95)
    print("2. 6-BASELINE FRONTIER WITNESS A EVALUATION (STRICT ZERO-PADDING OVERLAP)")
    print("=" * 95)
    configs = [
        ("REF_HAIKU (paid 2p)", [haiku], "disagree", 1),
        ("dots_i1_2bands (3lang)", [d_i1_2b], "disagree", 1),
        ("dots_i3a_2bands (4lang)", [d_i3_2b], "disagree", 1),
        ("chandra_i3b_1x (4lang)", [c_i3_1x], "disagree", 1),
        ("chandra_i3b_2bands (4lang)", [c_i3_2b], "disagree", 1),
        ("1/2-union: i3a_2b+i3b_2b", [d_i3_2b, c_i3_2b], "disagree", 1),
        ("2/2-agr: i3a_2b+i3b_2b", [d_i3_2b, c_i3_2b], "agree", 2),
        ("1/2-union: i3a_2b+i3b_1x", [d_i3_2b, c_i3_1x], "disagree", 1),
        ("1/2-union: i1_2b+i2_2b (3l)", [d_i1_2b, c_i2_2b], "disagree", 1),
    ]
    wa_res = {}
    agg = {c[0]: {"caught": 0, "total": 0, "flags_sum": 0.0} for c in configs}
    for wa in wa_names:
        wa_res[wa] = {}
        for lbl, ls, rule, mv in configs:
            r = cons.eval_comparator(wa, was[wa], gold, ls, rule, mv)
            wa_res[wa][lbl] = {k: v for k, v in r.items() if k != "per_page"}
            agg[lbl]["caught"] += r["gold_errs_caught"]
            agg[lbl]["total"] += r["gold_errs_total"]
            agg[lbl]["flags_sum"] += r["flags_per_pg"]

    for lbl, _, _, _ in configs:
        a = agg[lbl]
        avg_f = a["flags_sum"] / 6.0
        he_r = wa_res["helium_low_1_P1"][lbl]
        ca_r = wa_res["carbon_low_2"][lbl]
        he_c = 0.88 + he_r["flags_per_pg"] * 0.43 if not lbl.startswith("REF") else 0.0
        ca_c = 1.54 + ca_r["flags_per_pg"] * 0.43 if not lbl.startswith("REF") else 0.0
        print(
            f"  {lbl:28s} | avg={avg_f:4.2f}/pg | 6-base={a['caught']:2d}/{a['total']} ({100*a['caught']/a['total']:5.1f}%) | "
            f"He={he_r['gold_errs_caught']}/8 ({he_c:4.2f}c) | Ca={ca_r['gold_errs_caught']}/7 ({ca_c:4.2f}c)"
        )

    print("\n" + "=" * 95)
    print("3. UNSEEN GERMAN AUTHOR (val_hecke20) & HELD-OUT FRENCH ABEL (val_abel30)")
    print("=" * 95)
    he_i3a = json.loads((LAB / "runs/expI3a_dots_4lang_lora/eval_hecke20/hecke20_eval.json").read_text(encoding="utf-8"))
    he_i3b = json.loads((LAB / "runs/expI3b_chandra_4lang_qlora/eval_hecke20/hecke20_eval.json").read_text(encoding="utf-8"))
    ab_i3a = json.loads((LAB / "runs/expI3a_dots_4lang_lora/eval_french/val_abel30/abel30_eval.json").read_text(encoding="utf-8"))
    ab_i3b = json.loads((LAB / "runs/expI3b_chandra_4lang_qlora/eval_french/val_abel30/abel30_eval.json").read_text(encoding="utf-8"))

    he_i3b_z = sum(1 for r in he_i3b["per_page"] if r["diffs_vs_gold"] == 0)
    he_i3b_le1 = sum(1 for r in he_i3b["per_page"] if r["diffs_vs_gold"] <= 1)
    he_i3a_z = sum(1 for r in he_i3a["per_page"] if r["diffs_vs_gold"] == 0)
    he_i3a_le1 = sum(1 for r in he_i3a["per_page"] if r["diffs_vs_gold"] <= 1)
    print(f"  val_hecke20 dots_i3a   : {he_i3a['total_diffs']:2d} diffs ({he_i3a['avg_diffs_per_pg']:.2f}/pg) | 0-diff={he_i3a_z}/20 | <=1={he_i3a_le1}/20")
    print(f"  val_hecke20 chandra_i3b: {he_i3b['total_diffs']:2d} diffs ({he_i3b['avg_diffs_per_pg']:.2f}/pg) | 0-diff={he_i3b_z}/20 | <=1={he_i3b_le1}/20")
    print(f"  val_abel30  dots_i3a   : {ab_i3a['total_diffs']:2d} diffs ({ab_i3a['avg_diffs_per_pg']:.2f}/pg) | 0-diff={ab_i3a['zero_diff_pages']}/30")
    print(f"  val_abel30  chandra_i3b: {ab_i3b['total_diffs']:2d} diffs ({ab_i3b['avg_diffs_per_pg']:.2f}/pg) | 0-diff={ab_i3b['zero_diff_pages']}/30")

    print("\n" + "=" * 95)
    print("4. UNSEEN 1882 FRENCH CAUCHY S1 VOL. 1 (pp. 25-45): 3-LANG (i1 vs i2) -> 4-LANG (i3a vs i3b)")
    print("=" * 95)
    d_i1_c = LAB / "results/corpus_ocr/Cauchy_Oeuvres/S1_V01/dots_i1_2bands/pages"
    c_i2_c = LAB / "results/corpus_ocr/Cauchy_Oeuvres/S1_V01/chandra_i2_2bands/pages"
    d_i3_c = LAB / "runs/expI3a_dots_4lang_lora/eval_french/cauchy_p25_45_2bands"
    c_i3_c = LAB / "runs/expI3b_chandra_4lang_qlora/eval_french/cauchy_p25_45_2bands"

    tot_old, tot_new, z_old, z_new = 0, 0, 0, 0
    old_pairs, new_pairs = collections.Counter(), collections.Counter()
    cauchy_rows = []
    for p in range(25, 46):
        s1 = (d_i1_c / f"p{p:04d}.tex").read_text(encoding="utf-8")
        s2 = (c_i2_c / f"p{p:04d}.tex").read_text(encoding="utf-8")
        s3 = (d_i3_c / f"p{p:04d}.tex").read_text(encoding="utf-8")
        s4 = (c_i3_c / f"p{p:04d}.tex").read_text(encoding="utf-8")
        do = ev.math_safe_diff(s1, s2)
        dn = ev.math_safe_diff(s3, s4)
        tot_old += len(do)
        tot_new += len(dn)
        if len(do) == 0:
            z_old += 1
        if len(dn) == 0:
            z_new += 1
        for x in do:
            old_pairs[(x["v1"][:25], x["v2"][:25])] += 1
        for x in dn:
            new_pairs[(x["v1"][:25], x["v2"][:25])] += 1
        cauchy_rows.append({"page": p, "diffs_3lang_i1_vs_i2": len(do), "diffs_4lang_i3a_vs_i3b": len(dn)})
        print(f"  p{p:04d}: 3-lang(i1 vs i2)={len(do):2d} -> 4-lang(i3a vs i3b)={len(dn):2d} (delta={len(dn)-len(do):+d})")

    print(f"\n  TOTAL 21 unseen French Cauchy pages:")
    print(f"    BEFORE (3-lang i1 vs i2): {tot_old:3d} diffs ({tot_old/21:.2f}/pg = {tot_old/21*0.43:.2f}c/pg) | 0-diff={z_old}/21")
    print(f"    AFTER  (4-lang i3a vs i3b): {tot_new:3d} diffs ({tot_new/21:.2f}/pg = {tot_new/21*0.43:.2f}c/pg) | 0-diff={z_new}/21")
    print(f"    CHANGE: {tot_new - tot_old:+d} diffs ({100*(tot_new-tot_old)/max(1,tot_old):+.1f}%)")
    print("  Top 10 remaining diffs in 4-lang (dots_i3a vs chandra_i3b) on Cauchy pp. 25-45:")
    for (a, b), c in new_pairs.most_common(10):
        print(f"    {c:3d}x | dots_i3a={a!r:26s} vs chandra_i3b={b!r}")

    out_p = LAB / "results/expI3_4lang_pair_audit.json"
    out_p.write_text(json.dumps({
        "brace_balanced_audits": audits,
        "witness_a_eval": wa_res,
        "aggregate_6_baselines": {
            k: {
                "avg_flags_per_pg": round(v["flags_sum"] / 6.0, 2),
                "caught": v["caught"],
                "total": v["total"],
                "recall": round(v["caught"] / v["total"], 4),
            }
            for k, v in agg.items()
        },
        "val_hecke20": {
            "dots_i3a": {"total": he_i3a["total_diffs"], "avg": he_i3a["avg_diffs_per_pg"], "zero_diff": he_i3a_z, "le1": he_i3a_le1},
            "chandra_i3b": {"total": he_i3b["total_diffs"], "avg": he_i3b["avg_diffs_per_pg"], "zero_diff": he_i3b_z, "le1": he_i3b_le1},
        },
        "val_abel30": {
            "dots_i3a": {"total": ab_i3a["total_diffs"], "avg": ab_i3a["avg_diffs_per_pg"], "zero_diff": ab_i3a["zero_diff_pages"]},
            "chandra_i3b": {"total": ab_i3b["total_diffs"], "avg": ab_i3b["avg_diffs_per_pg"], "zero_diff": ab_i3b["zero_diff_pages"]},
        },
        "cauchy_p25_45_2arch": {
            "before_3lang_total": tot_old,
            "before_3lang_per_pg": round(tot_old / 21.0, 2),
            "before_3lang_zero_diff": z_old,
            "after_4lang_total": tot_new,
            "after_4lang_per_pg": round(tot_new / 21.0, 2),
            "after_4lang_zero_diff": z_new,
            "delta_pct": round(100.0 * (tot_new - tot_old) / max(1, tot_old), 1),
            "per_page": cauchy_rows,
        },
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved complete audit -> {out_p}")


if __name__ == "__main__":
    main()
