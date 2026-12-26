"""Pure-CPU 2-Architecture Local Consensus Volume Auditor.

Compares two independent fine-tuned local OCR runs (e.g., dots_i1_2bands vs chandra_i2_2bands)
across an entire historical mathematics volume using Claude's math-safe diff.py tokenizer
(eval_local_witness_b.math_safe_diff).

Outputs:
  - CONSENSUS_AUDIT.json: exact summary stats (zero-diff pages, 1-3 diff pages, >=4 diff pages,
    anomaly counts, total disagreements/pg, estimated Batch blind arbiter cost @ 0.43 c/place,
    and list of clean zero-diff candidate pages for cross-language LoRA training)
  - DISAGREEMENTS_SAMPLE.txt: compact inspection log of disagreements on sample pages
"""
import argparse
import json
import sys
from pathlib import Path

PILOT = Path(r"C:\Users\Floris\Documents_bulk\gemini_transcription_pilot_20261225")
sys.path.insert(0, str(PILOT))
import eval_local_witness_b as ev

ARBITER_CENTS_PER_PLACE = 0.43


def load_manifest(run_dir: Path) -> dict[int, dict]:
    mp = run_dir / "manifest.jsonl"
    out = {}
    if mp.exists():
        for line in mp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[int(r["page"])] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir-a", type=Path, required=True, help="Witness 1 run dir (contains pages/ & manifest.jsonl)")
    ap.add_argument("--dir-b", type=Path, required=True, help="Witness 2 run dir (contains pages/ & manifest.jsonl)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--label", default="volume")
    args = ap.parse_args()

    pa_dir = args.dir_a / "pages"
    pb_dir = args.dir_b / "pages"
    ma = load_manifest(args.dir_a)
    mb = load_manifest(args.dir_b)

    pages_a = {int(p.stem[1:]): p for p in pa_dir.glob("p*.tex")}
    pages_b = {int(p.stem[1:]): p for p in pb_dir.glob("p*.tex")}
    common = sorted(set(pages_a) & set(pages_b))
    if not common:
        raise SystemExit(f"No common pages found between {pa_dir} and {pb_dir}")

    per_page = []
    zero_diff_pages = []
    tot_diffs = 0
    nonblank_compared = 0
    blanks = 0
    either_anom = 0
    buckets = {"0": 0, "1_3": 0, "4_10": 0, "gt10": 0}
    sample_lines = []

    for pnum in common:
        ta = pages_a[pnum].read_text(encoding="utf-8", errors="replace").strip()
        tb = pages_b[pnum].read_text(encoding="utf-8", errors="replace").strip()
        if ta == "% BLANK_PAGE" or tb == "% BLANK_PAGE":
            blanks += 1
            continue
        nonblank_compared += 1
        fa = ma.get(pnum, {}).get("anomalies", [])
        fb = mb.get(pnum, {}).get("anomalies", [])
        has_anom = bool(fa or fb)
        if has_anom:
            either_anom += 1

        diffs = ev.math_safe_diff(ta, tb)
        nd = len(diffs)
        tot_diffs += nd
        if nd == 0:
            buckets["0"] += 1
            if not has_anom and len(ta) >= 400:
                zero_diff_pages.append(pnum)
        elif nd <= 3:
            buckets["1_3"] += 1
        elif nd <= 10:
            buckets["4_10"] += 1
        else:
            buckets["gt10"] += 1

        per_page.append({
            "page": pnum,
            "diffs": nd,
            "chars_a": len(ta),
            "chars_b": len(tb),
            "anom_a": fa,
            "anom_b": fb,
            "sample_diffs": diffs[:8],
        })
        if 1 <= nd <= 5 and len(sample_lines) < 80:
            sample_lines.append(f"=== p{pnum:04d} ({nd} diffs) ===")
            for d in diffs:
                sample_lines.append(f"  A={d['v1']!r} vs B={d['v2']!r}  | ...{d['pre']} [HERE] {d['post']}...")

    avg_d = tot_diffs / max(1, nonblank_compared)
    # Also compute trimmed mean excluding flagged anomaly pages
    clean_rows = [r for r in per_page if not r["anom_a"] and not r["anom_b"]]
    avg_clean = sum(r["diffs"] for r in clean_rows) / max(1, len(clean_rows))

    summary = {
        "label": args.label,
        "dir_a": str(args.dir_a),
        "dir_b": str(args.dir_b),
        "common_pages": len(common),
        "blanks": blanks,
        "nonblank_compared": nonblank_compared,
        "either_anomaly_pages": either_anom,
        "total_diffs": tot_diffs,
        "avg_diffs_per_nonblank_pg": round(avg_d, 2),
        "avg_diffs_excl_anomalies": round(avg_clean, 2),
        "est_arbiter_batch_cpg_all": round(avg_d * ARBITER_CENTS_PER_PLACE, 2),
        "est_arbiter_batch_cpg_clean": round(avg_clean * ARBITER_CENTS_PER_PLACE, 2),
        "buckets": buckets,
        "zero_diff_clean_body_pages_count": len(zero_diff_pages),
        "zero_diff_clean_body_pages": zero_diff_pages,
        "per_page": per_page,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_j = args.out_dir / "CONSENSUS_AUDIT.json"
    out_j.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out_dir / "DISAGREEMENTS_SAMPLE.txt").write_text("\n".join(sample_lines), encoding="utf-8")

    print(f"=== 2-ARCH CONSENSUS AUDIT: {args.label} ===")
    print(f"  Common pages={len(common)} | blanks={blanks} | nonblank={nonblank_compared} | anomalies={either_anom}")
    print(f"  Buckets: 0={buckets['0']} ({100*buckets['0']/max(1,nonblank_compared):.1f}%), "
          f"1-3={buckets['1_3']}, 4-10={buckets['4_10']}, >10={buckets['gt10']}")
    print(f"  Avg diffs/pg: ALL={avg_d:.2f} ({avg_d*ARBITER_CENTS_PER_PLACE:.2f} c/pg Batch) | "
          f"CLEAN(no-anom)={avg_clean:.2f} ({avg_clean*ARBITER_CENTS_PER_PLACE:.2f} c/pg Batch)")
    print(f"  Zero-diff clean body pages (>=400ch): {len(zero_diff_pages)}")
    print(f"  Saved -> {out_j}")


if __name__ == "__main__":
    main()
