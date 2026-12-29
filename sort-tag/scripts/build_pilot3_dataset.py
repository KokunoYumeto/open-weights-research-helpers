#!/usr/bin/env python3
"""Build strictly leak-free Train/Val dataset for Sort/Tag Pilot #3 (v0.7.0).

Design (100% apples-to-apples against Pilot #2 v0.6.0 + new held-out Track B4 markdown math-audit bench):
  - Frozen Pilot #2 Val (`val.jsonl`, 425 rows across Tracks A, B1, B2, B3): copied bit-for-bit
    untouched for exact 1:1 progression tracking vs v0.6.0-sort-tag-pilot2.
  - New Held-Out Track B4 Val (`val_b4_markdown_audit.jsonl`, 19 rows):
      * 13 substantive_math_audit_markdown_v3 rows overlapping Pilot #2 Val Track B3 repos
        (`safe_for_pilot3_train_vs_pilot2_val == False`) — strictly excluded from Train.
      * 6 preamble-stripped CODEX_FOLLOWUP_08/09 turns from codex_gemini_conference_turns_v3.jsonl
        (matching Pilot #2's held-out B2_VAL_SUBPATHS).
  - Pilot #3 Train (`train.jsonl`): starts from Pilot #2's exact Train split, then:
      1. Replaces the 40 v2 codex_gemini_conference_turns train rows with preamble-stripped v3 rows,
         upsampling the substantive (non-ops) math/refutation/calibration turns x2 to fix the
         1.0% vs 22.0% class imbalance against Track B1 ops markdown.
      2. Adds the 37 strictly non-Val substantive_math_audit_markdown_v3 rows (x2 in Train) across
         sparse mathematical audit domains (algebraic geometry, number theory, motives, complexity,
         tame topology, derivateurs, S6 complex geometry, classical analysis).
      3. Adds the 10 strictly non-Val pilot3_10_nonval_edge_cases_gold rows (x2 in Train: 9 sparse
         domain:s6_complex_geometry GLOBAL_03 settlements + 1 Fable docs row), strictly excluding
         all 19 GEMINI_G1_ALL_461_RUNS_SUPERSTRUCTURE.tsv rows (held out in B1_VAL_FILES).
"""
import argparse
import collections
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sort_tag_pilot1 as p1
import build_pilot2_dataset as bp2


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    home = Path.home()
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot2-dir", type=Path, default=home / "Documents/local_math_ocr_lab_20261225/data/sort_tag_pilot2_dataset")
    ap.add_argument("--pilot3-inputs", type=Path, default=home / "Documents/local_math_ocr_lab_20261225/data/sort_tag_pilot3_inputs")
    ap.add_argument("--schema", type=Path, default=home / "Documents/open-weights-research-helpers/sort-tag/tags_schema_v2.1.json")
    ap.add_argument("--out-dir", type=Path, default=home / "Documents/local_math_ocr_lab_20261225/data/sort_tag_pilot3_dataset")
    ap.add_argument("--upsample-substantive", type=int, default=2, help="Replication factor in Train for substantive markdown/codex math turns and 10 non-Val gold edge cases")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    schema_axes = p1.load_schema(args.schema)
    valid_vocab = {ax: set(vals) for ax, vals in schema_axes.items()}

    # 1. Load frozen Pilot #2 Train & Val
    p2_val_path = args.pilot2_dir / "val.jsonl"
    p2_train_path = args.pilot2_dir / "train.jsonl"
    p2_val = [json.loads(l) for l in p2_val_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    p2_train = [json.loads(l) for l in p2_train_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    val_ids = {r["id"] for r in p2_val}
    val_groups = {r["group"] for r in p2_val}
    val_b1_files = set(bp2.B1_VAL_FILES.keys())
    val_b2_subs = set(bp2.B2_VAL_SUBPATHS)
    val_b3_repos = {r["group"].split("repo::", 1)[1] for r in p2_val if r["track"] == "track_b3_external_audits"}

    # Remove old v2 codex_gemini turns from Pilot #2 Train (to be replaced by preamble-stripped v3)
    kept_train = [
        r for r in p2_train
        if not r["group"].startswith("conf_file::coord_202612_codex_gemini_tomes::")
    ]
    n_removed_v2_codex = len(p2_train) - len(kept_train)
    assert n_removed_v2_codex == 40, f"Expected 40 v2 codex_gemini train turns, found {n_removed_v2_codex}"

    # 2. Load preamble-stripped codex_gemini_conference_turns_v3.jsonl
    cg_v3_path = args.pilot3_inputs / "codex_gemini_conference_turns_v3.jsonl"
    cg_rows = [json.loads(l) for l in cg_v3_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    added_cg_train = []
    val_b4_cg = []
    n_cg_substantive = 0
    for r in cg_rows:
        assert r.get("visibility") == "visibility:public_cc0_safe"
        sub_raw = (r.get("source_subpath") or r.get("source_rel") or "").replace("\\", "/")
        sub_file = sub_raw.split("#", 1)[0]
        tid = r.get("thread_id", "coord_202612_codex_gemini_tomes")
        gold = bp2.validate_gold(p1.extract_gold_axes(r, valid_vocab), valid_vocab)
        header = f"thread_id: {tid} | turn_order: {r.get('turn_order', 0)} | timestamp_utc: {r.get('timestamp_utc', '')}\n"
        txt = bp2.scrub_schema_literals(header + r["text"])[:1400]
        item = {
            "id": f"b2::{r['id']}",
            "track": "track_b2_conference",
            "group": f"conf_file::{tid}::{sub_file}",
            "source_rel": r.get("source_rel") or f"{tid}/{sub_file}",
            "text": txt,
            "gold": gold,
        }
        is_val = sub_file in val_b2_subs or any(sub_file.endswith("/" + v) for v in val_b2_subs)
        if is_val:
            val_b4_cg.append({**item, "id": f"b4_cg::{r['id']}", "track": "track_b4_markdown_audit"})
        else:
            assert item["group"] not in val_groups and item["id"] not in val_ids
            added_cg_train.append(item)
            is_ops = gold["epistemic"] == ["epistemic:status_or_inventory_record"]
            if not is_ops:
                n_cg_substantive += 1
                for rep in range(1, args.upsample_substantive):
                    added_cg_train.append({**item, "id": f"{item['id']}::up{rep}"})

    assert len(val_b4_cg) == 6, f"Expected 6 held-out CODEX_FOLLOWUP_08/09 turns, got {len(val_b4_cg)}"

    # 3. Load substantive_math_audit_markdown_v3.jsonl (37 train-safe / 13 Val-overlap B4)
    md_v3_path = args.pilot3_inputs / "substantive_math_audit_markdown_v3.jsonl"
    md_rows = [json.loads(l) for l in md_v3_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    added_md_train = []
    val_b4_md = []
    for r in md_rows:
        assert r.get("visibility") == "visibility:public_cc0_safe"
        gold = bp2.validate_gold(p1.extract_gold_axes(r, valid_vocab), valid_vocab)
        txt = bp2.scrub_schema_literals(r["text"])[:1400]
        grp = f"md_audit::{r['source_rel'].split('#', 1)[0]}::{r['id']}"
        item = {
            "id": f"b4_md::{r['id']}",
            "track": "track_b4_markdown_audit",
            "group": grp,
            "source_rel": r["source_rel"],
            "text": txt,
            "gold": gold,
        }
        if r.get("safe_for_pilot3_train_vs_pilot2_val") is True:
            # Independent check: none of its repo_keys overlap Pilot #2 B3 Val repos
            ov = set(r.get("repo_keys") or []) & val_b3_repos
            assert not ov, f"Unexpected B3 Val repo overlap in train-safe row {r['id']}: {ov}"
            assert not (r.get("pilot2_val_overlap_groups") or []), f"Overlap groups set on train-safe row {r['id']}"
            added_md_train.append(item)
            for rep in range(1, args.upsample_substantive):
                added_md_train.append({**item, "id": f"{item['id']}::up{rep}"})
        else:
            val_b4_md.append(item)

    assert len(val_b4_md) == 13, f"Expected 13 B4 Val-overlap markdown audit rows, got {len(val_b4_md)}"

    # 4. Load 10 strictly non-Val edge-case gold rows (excluding all 19 GEMINI_G1 B1_VAL_FILES rows!)
    edge_path = args.pilot3_inputs / "pilot3_10_nonval_edge_cases_gold.jsonl"
    edge_rows = [json.loads(l) for l in edge_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    added_edge_train = []
    for r in edge_rows:
        assert r.get("visibility") == "visibility:public_cc0_safe"
        assert r.get("safe_for_pilot3_train_vs_pilot2_val") is True
        src_rel = r["source_rel"]
        assert src_rel not in val_b1_files, f"B1_VAL_FILES leak in edge row: {src_rel}"
        assert "GEMINI_G1" not in src_rel, f"GEMINI_G1 leak in edge row: {src_rel}"
        gold = bp2.validate_gold(r["gold"], valid_vocab)
        item = {
            "id": r["id"],
            "track": "track_b1_edge_gold",
            "group": f"file::{src_rel}",
            "source_rel": src_rel,
            "text": bp2.scrub_schema_literals(r["text"])[:1400],
            "gold": gold,
        }
        assert item["group"] not in val_groups and item["id"] not in val_ids
        added_edge_train.append(item)
        for rep in range(1, args.upsample_substantive):
            added_edge_train.append({**item, "id": f"{item['id']}::up{rep}"})

    assert len(edge_rows) == 10, f"Expected 10 non-Val edge rows, got {len(edge_rows)}"

    train_all = kept_train + added_cg_train + added_md_train + added_edge_train
    val_b4_all = val_b4_md + val_b4_cg

    # Strict zero-leakage verification across BOTH val.jsonl (425) AND val_b4_markdown_audit.jsonl (19)
    tr_groups = {r["group"] for r in train_all}
    tr_ids = {r["id"] for r in train_all}
    tr_base_ids = {r["id"].split("::up", 1)[0] for r in train_all}
    b4_groups = {r["group"] for r in val_b4_all}
    b4_ids = {r["id"] for r in val_b4_all}

    assert not (tr_groups & val_groups), f"Train vs Pilot2 Val group leak: {tr_groups & val_groups}"
    assert not (tr_ids & val_ids), f"Train vs Pilot2 Val ID leak: {tr_ids & val_ids}"
    assert not (tr_groups & b4_groups), f"Train vs B4 Val group leak: {tr_groups & b4_groups}"
    assert not (tr_ids & b4_ids), f"Train vs B4 Val ID leak: {tr_ids & b4_ids}"
    assert not (tr_base_ids & b4_ids), f"Train base ID vs B4 Val ID leak"

    rng = random.Random(20261229)
    rng.shuffle(train_all)

    # Write exact frozen val.jsonl, new val_b4_markdown_audit.jsonl, and new train.jsonl
    (args.out_dir / "val.jsonl").write_bytes(p2_val_path.read_bytes())
    assert sha256_file(args.out_dir / "val.jsonl") == sha256_file(p2_val_path), "Frozen val.jsonl hash mismatch!"

    for fname, rows in (("train.jsonl", train_all), ("val_b4_markdown_audit.jsonl", val_b4_all)):
        with (args.out_dir / fname).open("w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    ax_cov = {ax: collections.Counter() for ax in p1.AXES}
    for r in train_all:
        for ax in p1.AXES:
            for v in r["gold"][ax]:
                ax_cov[ax][v] += 1

    manifest = {
        "schema_version": "2.1.0",
        "pilot": "pilot3_v070",
        "zero_leakage_verified": True,
        "frozen_pilot2_val_sha256": sha256_file(args.out_dir / "val.jsonl"),
        "upsample_substantive": args.upsample_substantive,
        "counts": {
            "pilot2_train_base": len(p2_train),
            "removed_v2_codex_gemini_train": n_removed_v2_codex,
            "added_v3_codex_gemini_train_rows": len(added_cg_train),
            "v3_codex_gemini_substantive_unique": n_cg_substantive,
            "added_v3_markdown_audit_train_rows": len(added_md_train),
            "added_nonval_edge_gold_train_rows": len(added_edge_train),
            "train_total": len(train_all),
            "val_pilot2_exact_total": len(p2_val),
            "val_b4_markdown_audit_total": len(val_b4_all),
            "by_track_train": dict(collections.Counter(r["track"] for r in train_all)),
            "by_track_val_pilot2": dict(collections.Counter(r["track"] for r in p2_val)),
        },
        "inputs_sha256": {
            "codex_gemini_conference_turns_v3.jsonl": sha256_file(cg_v3_path),
            "substantive_math_audit_markdown_v3.jsonl": sha256_file(md_v3_path),
            "pilot3_10_nonval_edge_cases_gold.jsonl": sha256_file(edge_path),
        },
        "train_axis_coverage": {ax: dict(ax_cov[ax].most_common()) for ax in p1.AXES},
    }
    (args.out_dir / "pilot3_dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(manifest["counts"], indent=2), flush=True)
    print("s6_complex_geometry train rows:", ax_cov["domain"]["domain:s6_complex_geometry"], flush=True)
    print("repaired_statement train rows:", ax_cov["epistemic"]["epistemic:repaired_statement"], flush=True)
    print("counterexample_refutation train rows:", ax_cov["epistemic"]["epistemic:counterexample_refutation"], flush=True)
    print("calibration_failure train rows:", ax_cov["epistemic"]["epistemic:calibration_failure"], flush=True)


if __name__ == "__main__":
    main()
