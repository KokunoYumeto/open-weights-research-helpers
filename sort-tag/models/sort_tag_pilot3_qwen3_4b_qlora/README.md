# `sort_tag_pilot3_qwen3_4b_qlora` (`v0.9.0-sort-tag-pilot3`)

**Generated under the coordination of Floris Alderliefste.**
Dataset curation, zero-leakage split verification, QLoRA post-training, and 5-track evaluation by **`Gemini 4 Neon at extra high effort`** (Antigravity sessions `6fea0dd9` and `dfca3b07`).

- **Base model:** `Qwen/Qwen3-4B` (`Apache-2.0`)
- **Adapter format:** 4-bit NF4 QLoRA (`r=16`, `lora_alpha=32`, `33.03M` trainable parameters = `1.48%`, 2 epochs, `lr=1.5e-4`, `grad_accum=8`, `PagedAdamW8bit`, `4.69–8.46 GB` peak allocated VRAM, `0` OOMs, `0` `nvlddmkm` events)
- **License:** `Apache-2.0` (derived from `Qwen/Qwen3-4B`, trained strictly on `CC0-1.0` Stage 0 rights-cleared records with `0` `Circulation.tsv` leaves and `0` `prose_index` spans)
- **Release Asset:** [`v0.9.0-sort-tag-pilot3`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/tag/v0.9.0-sort-tag-pilot3) (`sort_tag_pilot3_qwen3_4b_qlora.zip`)

## What Changed vs Pilot #2 (`v0.6.0-sort-tag-pilot2`)
Built via [`build_pilot3_dataset.py`](../../scripts/build_pilot3_dataset.py) (`2,422` train rows vs Pilot #2's `2,302`), strictly zero-overlap verified against all `425` frozen Pilot #2 validation records and `19` held-out Track B4 validation records:
1. Replaced `40` v2 `codex_gemini_conference_turns` train rows with preamble-stripped v3 rows (stripping file-level ops headers off the `12` substantive first-section math turns) and `×2` upsampled the `26` substantive non-ops math/refutation/calibration turns (`66` rows).
2. Added `37` strictly non-Val `substantive_math_audit_markdown_v3` rows (`×2 = 74` rows) across sparse mathematical audit domains (`algebraic_geometry_general`, `number_theory_forms`, `motives_hodge_cycles`, `complexity_gct`, `tame_topology_exit`, `derivateurs_localizers`, `s6_complex_geometry`, `classical_analysis_pde`).
3. Added `10` strictly non-Val edge-case gold rows (`×2 = 20` rows: `9` `GLOBAL_03` `domain:s6_complex_geometry` settlements raising `s6` train support `9 → 33` + `1` Fable docs row), strictly excluding all `19` held-out `GEMINI_G1_ALL_461_RUNS_SUPERSTRUCTURE.tsv` (`B1_VAL_FILES`) rows.

## Verified Zero-Clipping 5-Track Benchmark (`eval_pilot3_vs_pilot2.py`, `0` Clipped Prompts, `100.0%` `parse_ok`)
Full raw ledger: [`sort-tag/results/pilot3_5track_eval_vs_pilot2.json`](../../results/pilot3_5track_eval_vs_pilot2.json).

| Track (`n`, Strictly Disjoint) | Pilot #1 (`v0.4.0`) | Pilot #2 (`v0.6.0`) | **Pilot #3 `ep2` (`v0.9.0`)** | Delta vs Pilot #2 |
| --- | ---: | ---: | ---: | ---: |
| **Track A: Fable (`n=223`, entity-disjoint)** | `0.9072` | `0.8848` | **`0.9098`** | **`+2.50 pp`** |
| **Track B1: Unseen Ops/Inventory (`n=132`, file-disjoint)** | `0.0180` | `0.8332` | **`0.9188`** | **`+8.56 pp`** |
| **Track B2: Unseen Conferences (`n=42`, file-disjoint)** | `0.3949` | `0.7794` | **`0.7980`** | **`+1.86 pp`** |
| **Track B3: Unseen External Audits (`n=28`, repo-disjoint)** | `0.4923` | `0.7604` | **`0.8097`** | **`+4.93 pp`** |
| **Mean 4-Track F1 (`n=425`, frozen benchmark)** | `0.4531` | `0.8145` | **`0.8591`** *(overall micro `0.8966`)* | **`+4.46 pp`** |
| **Track B4: Held-Out Markdown Math-Audit & Handoffs (`n=19`)** | — | `0.4795` | **`0.6582`** | **`+17.87 pp`** |
| **Mean 5-Track F1 (`n=444`)** | — | `0.7475` | **`0.8189`** | **`+7.14 pp`** |

### Key Per-Axis Highlights & Honest Remaining Limitations
- **Unseen Ops/Inventory (`Track B1`, `n=132`):** Reached **`100.0%` (`132/132`)** exact match on `epistemic`, `verdict`, `check`, and `training` (`0` hallucinated theorems on ops/inventory files), while lifting `stage` from `0.3596 → 0.6515` (`+29.2 pp`) and `role` from `0.7486 → 0.8808`.
- **Ops Over-Collapse Recovery (`Track B4`, `n=19`):** Reduced false ops predictions from `6 → 4` (vs gold `3`), recovered `calibration_failure` (`0 → 3` vs gold `4`) and `counterexample_refutation` (`1 → 4` vs gold `3`), lifting `stage 0.542 → 0.781`, `role 0.453 → 0.759`, `domain 0.474 → 0.579`, `verdict 0.368 → 0.526`, and `check 0.526 → 0.632`.
- **Honest remaining limitations:**
  1. **`Track B3` external-audit `verdict` (`0.5357` on `n=28`, down from `0.6071`, `-2` rows):** Although `Track B3` overall jumped `0.7604 → 0.8097` (`domain 0.464 → 0.643`, `role 0.897 → 0.954`, `epistemic/check 0.643 → 0.714`), this 4B tagger is **not** reliable for automated proof-verdict adjudication on unseen external repositories.
  2. **`Track B4` `epistemic:repaired_statement` under-prediction (`1` vs gold `5`, `12/19` `ep|v` mismatches):** Distinguishing `repaired_statement` from `theorem_claim`/`counterexample_refutation` in dense markdown audits remains imperfect.
  3. **`Track B2` out-of-thread conference sub-domain (`0.1667`):** Improved slightly over Pilot #2 (`0.1190`), still weak on participant-specific topic splits.
  4. **Inference precision:** Keep this QLoRA adapter on 4-bit NF4 (`batch_size=12`, `~2.0–2.4 s/rec`, `~5.9 GB` allocated VRAM); do not naively `merge_and_unload()` into BF16 (measured `10.7%` per-axis drift vs NF4).
