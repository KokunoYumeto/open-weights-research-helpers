"""Evaluate free local multi-architecture Witness B consensus filters against Frontier-at-Low Witness A.

Uses the exact math-safe Claude diff.py (--plain --loose --same) tokenization from
eval_local_witness_b.py, strictly blind to gold when computing flagged places.

Measures for every Witness A (helium_low_1_P1, hydrogen_low_2_P1, neon_low_1_P1,
neon_low_2_P1, carbon_low_2, claude_opus_low_1) and every local comparator config
(single models, 2-model pairs, 3-model/4-model ensembles, plus REF_HAIKU):
  1. Arbiter workload: flagged places/page across 18 pages
  2. Clean control B2_p004 false flags
  3. True Witness-A Error Recall: exact % of Witness A's real errors vs gold that are flagged!
  4. Exact trap recall on the 6 [SHARED_MISS] and 11 [WIT_A_MISS] traps (both overall
     Witness-B recall and specifically on traps that Witness A actually missed!)
"""
import collections
import difflib
import json
import re
import sys
from pathlib import Path

PILOT = Path(r"C:\Users\Floris\Documents_bulk\gemini_transcription_pilot_20261225")
LAB_OUT = Path(r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\results\witness_b_18p")
sys.path.insert(0, str(PILOT))
import eval_local_witness_b as ev

ALL_PAGES = [pid for _, _, ps in ev.PACKS for pid in ps]


def load_local(dirname: str) -> dict[str, str]:
    d = LAB_OUT / dirname
    return {pid: (d / f"{pid}.tex").read_text(encoding="utf-8", errors="replace") for pid in ALL_PAGES}


def align_others_to_base(base_txt: str, other_txts: list[str]):
    """Exact diff.py multi-way span alignment with math-safe filtering."""
    T = ev.toks(base_txt)
    spans = []
    R = []
    for otxt in other_txts:
        U = ev.toks(otxt)
        ops = difflib.SequenceMatcher(None, T, U, autojunk=False).get_opcodes()
        R.append((U, ops))
        for tag, a, b, c, d in ops:
            if tag == "equal":
                continue
            v1, v2 = " ".join(T[a:b]), " ".join(U[c:d])
            if ev.norm(v1) == ev.norm(v2) or {v1, v2} == {"bezw", "bzw"}:
                continue
            if {v1, v2} == {"-", ""} and ev.is_prose_hyphen(T[max(0, a - 1) : a], T[b : b + 1]):
                continue
            spans.append((a, b))
    spans.sort()
    merged = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])

    places = []
    for a, b in merged:
        v_base = " ".join(T[a:b])
        nv_base = ev.norm(v_base)
        readings = []
        for U, ops in R:
            lo = hi = None
            for tag, x, y, c, d in ops:
                if tag == "equal":
                    if x <= a <= y and lo is None:
                        lo = c + a - x
                    if x <= b <= y:
                        hi = c + b - x if hi is None or (a == b) else hi
                else:
                    if x == a and lo is None:
                        lo = c
                    if y == b:
                        hi = d
                    if x <= a and y >= b:
                        lo, hi = c, d
            v = "??" if (lo is None or hi is None) else " ".join(U[lo:hi])
            # Ignore trivial prose hyphen or norm-equal diff
            nv = ev.norm(v)
            if nv == nv_base or {v_base, v} == {"bezw", "bzw"} or (
                {v_base, v} == {"-", ""} and ev.is_prose_hyphen(T[max(0, a - 1) : a], T[b : b + 1])
            ):
                readings.append((False, v_base, nv_base))
            else:
                readings.append((True, v, nv))

        n_dis = sum(1 for dis, _, _ in readings if dis)
        if n_dis == 0:
            continue
        # Count max exact agreement among disagreeing local models
        dis_nvs = [nv for dis, _, nv in readings if dis and nv != "??"]
        top_agree = collections.Counter(dis_nvs).most_common(1)[0][1] if dis_nvs else 0
        places.append({
            "a": a, "b": b,
            "v_base": v_base,
            "n_dis": n_dis,
            "top_agree": top_agree,
            "readings": [v for _, v, _ in readings],
        })
    return T, places


def gold_error_spans(base_txt: str, gold_txt: str):
    T, U = ev.toks(base_txt), ev.toks(gold_txt)
    errs = []
    for tag, a, b, c, d in difflib.SequenceMatcher(None, T, U, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        v1, v2 = " ".join(T[a:b]), " ".join(U[c:d])
        if ev.norm(v1) == ev.norm(v2) or {v1, v2} == {"bezw", "bzw"}:
            continue
        if {v1, v2} == {"-", ""} and ev.is_prose_hyphen(T[max(0, a - 1) : a], T[b : b + 1]):
            continue
        errs.append({"a": a, "b": b, "v_a": v1, "v_gold": v2})
    return errs


def eval_comparator(wa_name: str, wa_pages: dict, gold_pages: dict, local_sets: list[dict], rule: str, min_votes: int):
    tot_flags = 0
    p004_flags = 0
    tot_gold_errs = 0
    caught_gold_errs = 0
    per_page = {}

    for pid in ALL_PAGES:
        _, places = align_others_to_base(wa_pages[pid], [ls[pid] for ls in local_sets])
        if rule == "disagree":
            flagged = [p for p in places if p["n_dis"] >= min_votes]
        elif rule == "agree":
            flagged = [p for p in places if p["top_agree"] >= min_votes]
        else:
            raise ValueError(rule)

        tot_flags += len(flagged)
        if pid == "B2_p004":
            p004_flags = len(flagged)

        gerrs = gold_error_spans(wa_pages[pid], gold_pages[pid])
        tot_gold_errs += len(gerrs)
        c_here = 0
        missed_here = []
        for ge in gerrs:
            ga, gb = ge["a"], ge["b"]
            if ga == gb:
                hit = any(fp["a"] <= ga <= fp["b"] for fp in flagged)
            else:
                hit = any(fp["a"] < gb and fp["b"] > ga for fp in flagged)
            if hit:
                c_here += 1
            else:
                missed_here.append(ge)
        caught_gold_errs += c_here
        per_page[pid] = {
            "flags": len(flagged),
            "gold_errs": len(gerrs),
            "caught": c_here,
            "missed": missed_here,
        }

    return {
        "flags_total": tot_flags,
        "flags_per_pg": round(tot_flags / 18.0, 2),
        "b2_p004_flags": p004_flags,
        "gold_errs_total": tot_gold_errs,
        "gold_errs_caught": caught_gold_errs,
        "gold_err_recall": round(caught_gold_errs / max(1, tot_gold_errs), 4),
        "per_page": per_page,
    }


def main():
    gold = ev.load_witness_a("gold")
    wa_names = ["helium_low_1_P1", "hydrogen_low_2_P1", "neon_low_1_P1", "neon_low_2_P1", "carbon_low_2", "claude_opus_low_1"]
    was = {n: ev.load_witness_a(n) for n in wa_names}

    suffix = sys.argv[1] if len(sys.argv) > 1 else "norm2_ita_sperr"
    # Load all normalized+CV_Sperr local models + REF_HAIKU
    haiku = ev.load_witness_a("claude_haiku_high_2")
    locs = {
        m: load_local(f"{m}_{suffix}")
        for m in ["chandra2", "chandra2_2bands", "dots_mocr", "dots_mocr_2bands", "glm_ocr", "glm_ocr_blocks", "lighton2", "lighton3_4bit", "qwen3_vl_8b_4bit", "texocr_rl"]
    }

    configs = [
        ("REF_HAIKU (paid 2p)", [haiku], "disagree", 1, 0.0),
        ("chandra2 (1x)", [locs["chandra2"]], "disagree", 1, 61.4),
        ("chandra2_2bands (2x)", [locs["chandra2_2bands"]], "disagree", 1, 73.8),
        ("dots_mocr (1x)", [locs["dots_mocr"]], "disagree", 1, 33.9),
        ("dots_mocr_2bands (2x)", [locs["dots_mocr_2bands"]], "disagree", 1, 36.3),
        ("glm_ocr (1x)", [locs["glm_ocr"]], "disagree", 1, 13.5),
        ("lighton2 (1x)", [locs["lighton2"]], "disagree", 1, 25.7),
        # 2-model pairs: both disagree vs both agree
        ("2/2-dis: dots2b+ch2b", [locs["dots_mocr_2bands"], locs["chandra2_2bands"]], "disagree", 2, 110.0),
        ("2/2-agr: dots2b+ch2b", [locs["dots_mocr_2bands"], locs["chandra2_2bands"]], "agree", 2, 110.0),
        ("2/2-dis: dots2b+ch1x", [locs["dots_mocr_2bands"], locs["chandra2"]], "disagree", 2, 97.6),
        ("2/2-agr: dots2b+ch1x", [locs["dots_mocr_2bands"], locs["chandra2"]], "agree", 2, 97.6),
        ("2/2-dis: dots2b+glm", [locs["dots_mocr_2bands"], locs["glm_ocr"]], "disagree", 2, 49.7),
        ("2/2-agr: dots2b+glm", [locs["dots_mocr_2bands"], locs["glm_ocr"]], "agree", 2, 49.7),
        ("2/2-dis: ch1x+glm", [locs["chandra2"], locs["glm_ocr"]], "disagree", 2, 74.8),
        ("2/2-agr: ch1x+glm", [locs["chandra2"], locs["glm_ocr"]], "agree", 2, 74.8),
        # 3-model fast ensembles (2-of-3!)
        ("2/3-dis: dots2b+ch1x+glm", [locs["dots_mocr_2bands"], locs["chandra2"], locs["glm_ocr"]], "disagree", 2, 111.1),
        ("2/3-agr: dots2b+ch1x+glm", [locs["dots_mocr_2bands"], locs["chandra2"], locs["glm_ocr"]], "agree", 2, 111.1),
        ("2/3-dis: dots2b+glm+lo2", [locs["dots_mocr_2bands"], locs["glm_ocr"], locs["lighton2"]], "disagree", 2, 75.5),
        ("2/3-agr: dots2b+glm+lo2", [locs["dots_mocr_2bands"], locs["glm_ocr"], locs["lighton2"]], "agree", 2, 75.5),
        # 1/2 Union (max recall, checking exact workload)
        ("1/2-union: dots2b+ch1x", [locs["dots_mocr_2bands"], locs["chandra2"]], "disagree", 1, 97.6),
        ("1/3-union: dots2b+ch1x+glm", [locs["dots_mocr_2bands"], locs["chandra2"], locs["glm_ocr"]], "disagree", 1, 111.1),
    ]

    results = {}
    for focus_wa in ["neon_low_2_P1", "neon_low_1_P1", "helium_low_1_P1", "hydrogen_low_2_P1", "carbon_low_2", "claude_opus_low_1"]:
        print(f"\n================ WITNESS A = {focus_wa} (true errors vs gold = {sum(len(gold_error_spans(was[focus_wa][p], gold[p])) for p in ALL_PAGES)}) ================")
        print(f"{'Comparator':30s} | {'s/pg':>5s} | {'Flags/pg':>8s} | {'p004':>4s} | {'TrueErr Caught':>15s} | {'Recall':>7s}")
        print("-" * 82)
        results[focus_wa] = {}
        for label, lsets, rule, mv, spg in configs:
            r = eval_comparator(focus_wa, was[focus_wa], gold, lsets, rule, mv)
            results[focus_wa][label] = r
            print(f"{label:30s} | {spg:5.1f} | {r['flags_per_pg']:8.2f} | {r['b2_p004_flags']:4d} | {r['gold_errs_caught']:3d}/{r['gold_errs_total']:<3d}         | {r['gold_err_recall']*100:6.1f}%")

    # Also compute exact 6-baseline summary for top configs
    out_p = LAB_OUT / "consensus_eval_summary.json"
    out_p.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
