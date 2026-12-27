# `sort_tag_pilot1_qwen3_4b_qlora` (`v0.4.0-sort-tag-pilot1`)

- **Base model:** `Qwen/Qwen3-4B` (`Apache-2.0`, see `../../../LICENSES/APACHE_2.0_BASE_MODELS.txt`)
- **Adapter architecture:** 4-bit NF4 QLoRA (`r=16, alpha=32`, `33.03M` trainable params = `1.48%`), trained under WDDM safety rails (`5.04 GB` peak alloc VRAM, `0` OOMs, `PagedAdamW8bit`, `BELOW_NORMAL_PRIORITY_CLASS`).
- **Training data:** `1,373` strictly label-stripped records from `Fable Hunch Lineages` (`rights:cc0_verified_0span`, `0` copyrighted third-party prose spans, `0` PII/paths), evaluated on `223` strictly entity-disjoint unseen records (`183` held-out groups).

## Verified In-Domain Performance (`223` unseen entity-disjoint records)
| Axis | Zero-Shot `Qwen3-4B` | Fine-Tuned `Qwen3-4B` QLoRA (`Ep 2`) | Exact Match |
|---|---:|---:|---:|
| **Overall Micro-F1** | `0.1933` | **`0.8836` (`+69.0 pp`)** | — |
| **Mean Axis Micro-F1** | `0.2102` | **`0.8678` (`+65.8 pp`)** | — |
| `role:` | `0.134` | **`0.944`** | `91.0%` |
| `stage:` | `0.132` | **`0.942`** | `89.2%` |
| `epistemic:` | `0.186` | **`0.915`** | `89.2%` |
| `training:` | `0.107` | **`0.907`** | `79.8%` |
| `verdict:` | `0.173` | **`0.892`** | `87.0%` |
| `check:` | `0.286` | **`0.745`** | `72.7%` |
| `domain:` | `0.453` | **`0.731`** | `71.3%` |
| JSON `parse_ok` | `69.1%` | **`95.1%` (`212/223`)** | — |

## Critical Known Limitation — Do NOT Use on OOD Ops/Inventory Files Yet
Direct audit of `400` out-of-distribution `tomes_superstructure_tsv` inventory chunks revealed **strong training-prior collapse on non-lineage files**: because the `1,373` Pilot #1 training rows contained zero `verdict:not_applicable_ops_record` or `epistemic:status_or_inventory_record` examples, the model over-predicted `stage:6_audit_catch` (`352/353`), `verdict:proved_as_stated` (`224/353`), and `check:T1_targeted_proof_check` (`231/353`) on plain bibliography/inventory TSVs (`parse_ok = 88.2%` at `max_new_tokens=160`).
- **Safe use right now:** Structured research-lineage / proof-audit records matching the `Fable Hunch Lineages` domain (`0.884` F1).
- **Planned fix (Pilot #2):** Add ~`250` audited ops/inventory negative examples (`not_applicable_ops_record`, `status_or_inventory_record`, `project_ops_governance`) + `conference_thread_turn` linear AI-debate records + raise `max_new_tokens=220`.
