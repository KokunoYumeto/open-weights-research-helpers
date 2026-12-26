"""Batch evaluator for all 18-page Local Witness B models (raw, norm, norm+CV Sperr, and 2-model consensus).

Calls C:/Users/Floris/Documents_bulk/gemini_transcription_pilot_20261225/eval_local_witness_b.py
unmodified so every number is apples-to-apples with REF_HAIKU.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

PY = r"C:\Users\Floris\miniconda3\envs\ocr_consolidate\python.exe"
PILOT_ROOT = Path(r"C:\Users\Floris\Documents_bulk\gemini_transcription_pilot_20261225")
EVAL_SCRIPT = PILOT_ROOT / "eval_local_witness_b.py"
LAB_ROOT = Path(r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225")
OUT_ROOT = LAB_ROOT / "results" / "witness_b_18p"
NORM_SCRIPT = LAB_ROOT / "scripts" / "norm_witness_b.py"
SPERR_SCRIPT = LAB_ROOT / "scripts" / "cv_sperrdruck_detector.py"
SCAN_DIRS = [PILOT_ROOT / "scans", PILOT_ROOT / "pack_b" / "scans", PILOT_ROOT / "pack_c" / "scans"]


def parse_eval_stdout(txt: str) -> dict:
    rec = {"raw_output": txt, "traps": {}}
    m = re.search(r"Individual math-safe diff vs gold:\s*total=(\d+)\s*\(([\d.]+)/pg\)", txt)
    if m:
        rec["vs_gold_total"] = int(m.group(1))
        rec["vs_gold_per_pg"] = float(m.group(2))
    m = re.search(r"Clean control B2_p004 diffs vs gold:\s*(\d+)", txt)
    if m:
        rec["b2_p004_diffs"] = int(m.group(1))
    for w_name in ("helium_low_1_P1", "hydrogen_low_2_P1", "neon_low_1_P1", "neon_low_2_P1", "carbon_low_2", "claude_opus_low_1"):
        m = re.search(rf"vs {re.escape(w_name)}\s*:\s*(\d+)\s*places\s*\(([\d.]+)/pg\)", txt)
        if m:
            rec[f"vs_{w_name}_total"] = int(m.group(1))
            rec[f"vs_{w_name}_per_pg"] = float(m.group(2))
    for m in re.finditer(r"\[(SHARED_MISS|WIT_A_MISS)\]\s+(.+?)\s+:\s*(\S+)\s*$", txt, flags=re.M):
        kind, label, val = m.group(1), m.group(2).strip(), m.group(3).strip()
        if val in ("True", "False"):
            parsed = val == "True"
        else:
            try:
                parsed = int(val)
            except ValueError:
                parsed = val
        rec["traps"][f"{kind}|{label}"] = parsed
    m = re.search(r"Shared-miss blind spots caught.*?:\s*(\d+)/(\d+)", txt)
    if m:
        rec["shared_miss_caught"] = int(m.group(1))
        rec["shared_miss_total"] = int(m.group(2))
    wit_a_hits = sum(1 for k, v in rec["traps"].items() if k.startswith("WIT_A_MISS|") and v is True)
    wit_a_tot = sum(1 for k in rec["traps"] if k.startswith("WIT_A_MISS|"))
    rec["wit_a_caught"] = wit_a_hits
    rec["wit_a_total"] = wit_a_tot
    return rec


def run_eval(target: str, label: str) -> dict:
    cmd = [PY, str(EVAL_SCRIPT), target, "--label", label]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        return {"error": res.stderr or res.stdout}
    return parse_eval_stdout(res.stdout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", help="Model directory names under results/witness_b_18p (default: all with 18 .tex)")
    ap.add_argument("--skip-sperr", action="store_true")
    args = ap.parse_args()

    cache_p = OUT_ROOT / "cv_sperr_cache.json"
    summary = {"REF_HAIKU": run_eval("REF_HAIKU", "claude_haiku_high_2 (REF)")}

    if args.models:
        model_dirs = [OUT_ROOT / m for m in args.models]
    else:
        model_dirs = [
            d for d in sorted(OUT_ROOT.iterdir())
            if d.is_dir()
            and not d.name.endswith("_norm")
            and not d.name.endswith("_sperr")
            and len(list(d.glob("*.tex"))) == 18
        ]

    for mdir in model_dirs:
        name = mdir.name
        n_tex = len(list(mdir.glob("*.tex")))
        if n_tex != 18:
            print(f"SKIP {name}: only {n_tex}/18 .tex files")
            continue
        meta_p = mdir / "run_meta.json"
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}

        # 1. Raw eval
        r_raw = run_eval(str(mdir), f"{name} (raw)")

        # 2. Normalized v1 eval (delimiters/Unicode/markdown/header only)
        norm_dir = OUT_ROOT / f"{name}_norm"
        subprocess.run([PY, str(NORM_SCRIPT), str(mdir), str(norm_dir)], check=True, capture_output=True)
        r_norm = run_eval(str(norm_dir), f"{name} (norm_v1)")

        # 3. Normalized v2 eval (+ universal display \tag{N} & starred ref normalization)
        norm2_dir = OUT_ROOT / f"{name}_norm2"
        subprocess.run([PY, str(NORM_SCRIPT), "--tag-norm", str(mdir), str(norm2_dir)], check=True, capture_output=True)
        r_norm2 = run_eval(str(norm2_dir), f"{name} (norm_v2)")

        # 4. Normalized v2 + CV Sperr eval
        r_sperr = None
        r_ita_sperr = None
        if not args.skip_sperr:
            sperr_dir = OUT_ROOT / f"{name}_norm2_sperr"
            cmd = [
                PY, str(SPERR_SCRIPT),
                "--apply-dir", str(norm2_dir),
                "--scan-dirs", *[str(s) for s in SCAN_DIRS],
                "--out-dir", str(sperr_dir),
                "--cache-json", str(cache_p),
            ]
            subprocess.run(cmd, check=True, capture_output=True)
            r_sperr = run_eval(str(sperr_dir), f"{name} (norm_v2+CV_Sperr)")

            # 5. Normalized v2 + Italian trig ablation + CV Sperr
            norm2_ita_dir = OUT_ROOT / f"{name}_norm2_ita"
            subprocess.run([PY, str(NORM_SCRIPT), "--tag-norm", "--ita-trig", str(mdir), str(norm2_ita_dir)], check=True, capture_output=True)
            ita_sperr_dir = OUT_ROOT / f"{name}_norm2_ita_sperr"
            cmd2 = [
                PY, str(SPERR_SCRIPT),
                "--apply-dir", str(norm2_ita_dir),
                "--scan-dirs", *[str(s) for s in SCAN_DIRS],
                "--out-dir", str(ita_sperr_dir),
                "--cache-json", str(cache_p),
            ]
            subprocess.run(cmd2, check=True, capture_output=True)
            r_ita_sperr = run_eval(str(ita_sperr_dir), f"{name} (norm_v2+ita+CV_Sperr)")

        summary[name] = {
            "avg_sec_per_page": meta.get("avg_sec_per_page"),
            "peak_vram_alloc_gb": meta.get("peak_vram_alloc_gb"),
            "peak_vram_res_gb": meta.get("peak_vram_res_gb"),
            "raw": r_raw,
            "norm_v1": r_norm,
            "norm_v2": r_norm2,
            "norm_v2_sperr": r_sperr,
            "norm_v2_ita_sperr": r_ita_sperr,
        }
        def fmt(r):
            if not r or "error" in r:
                return "ERR"
            return (
                f"gold={r.get('vs_gold_per_pg', -1):.2f}/pg p004={r.get('b2_p004_diffs', -1)} "
                f"vsHe={r.get('vs_helium_low_1_P1_per_pg', -1):.2f} vsHy={r.get('vs_hydrogen_low_2_P1_per_pg', -1):.2f} "
                f"vsNe2={r.get('vs_neon_low_2_P1_per_pg', -1):.2f} vsOp={r.get('vs_claude_opus_low_1_per_pg', -1):.2f} "
                f"SM={r.get('shared_miss_caught', -1)}/6 WA={r.get('wit_a_caught', -1)}/11 "
                f"Sperr={r.get('traps', {}).get('SHARED_MISS|M3_p312/M2_p052/M3_p313: Sperr', 0)}"
            )
        print(f"\n=== {name} ({meta.get('avg_sec_per_page')}s/pg, {meta.get('peak_vram_res_gb')}GB VRAM) ===")
        print("  RAW            :", fmt(r_raw))
        print("  NORM_V1        :", fmt(r_norm))
        print("  NORM_V2        :", fmt(r_norm2))
        if r_sperr:
            print("  NORM2+SPERR    :", fmt(r_sperr))
        if r_ita_sperr:
            print("  NORM2+ITA+SPERR:", fmt(r_ita_sperr))

    out_json = OUT_ROOT / "all_eval_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full summary -> {out_json}")


if __name__ == "__main__":
    main()
