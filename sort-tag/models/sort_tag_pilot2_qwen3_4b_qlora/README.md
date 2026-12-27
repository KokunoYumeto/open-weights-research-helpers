# `sort_tag_pilot2_qwen3_4b_qlora` — Multi-Domain Orthogonal Research Corpus Tagger (Pilot #2, `Apache-2.0`)

**Generated under the coordination of Floris Alderliefste.**
Dataset curation, Stage 0 rights/privacy gating, training, and zero-clipping 4-track verification by **`Gemini 4 Neon at extra high effort`** (sessions `dfca3b07` & `6fea0dd9`); trained locally on one NVIDIA RTX 4080 SUPER (16 GB VRAM) under shared Windows WDDM safety rails (`<= 9.0 GiB` worker cap, `PagedAdamW8bit`, `BELOW_NORMAL_PRIORITY_CLASS`, `0` OOMs, `0` driver resets).

- **Base model:** `Qwen/Qwen3-4B` (**Apache-2.0**, see [`LICENSES/APACHE_2_0.txt`](../../../LICENSES/APACHE_2_0.txt))
- **Adapter format:** PEFT 4-bit NF4 QLoRA (`r=16`, `lora_alpha=32`, `33.03M` trainable = `1.48%` of `2.24B` quantized params)
- **Release archive:** [`sort_tag_pilot2_qwen3_4b_qlora.zip`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/download/v0.6.0-sort-tag-pilot2/sort_tag_pilot2_qwen3_4b_qlora.zip) (`122.5 MB`, SHA-256 `fdec1dc0f63f39726a50ec61d5736ff108d88b5972cd1e1a261cdb7ff6a992ee`)
- **Full machine-readable audit:** [`sort-tag/results/sort_tag_pilot2_audit.json`](../../results/sort_tag_pilot2_audit.json)

---

## Honest Gaps & Known Limitations (Read First)
1. **Small `-2.2 pp` in-domain tradeoff on Fable Hunch Lineages (`Track A`):** Pilot #1 (`v0.4.0`, trained exclusively on Fable) reaches `0.9072` clean micro-F1 on the 223-record entity-disjoint Fable holdout; Pilot #2 scores `0.8848` (`-2.2 pp`, though `domain` improves `0.731 -> 0.740`) in exchange for eliminating Pilot #1's total OOD collapse across ops/inventory, conference debates, and external audits (`+36.1 pp` mean gain across all 4 tracks).
2. **`stage` split on unseen ops/inventory files (`Track B1`, `stage = 0.360`):** Pilot #2 accurately flags unseen ops/inventory records as `epistemic:status_or_inventory_record` (`0.970`), `verdict:not_applicable_ops_record` (`0.970`), `check:T0_unchecked` (`0.962`), `training:corpus_sorting_and_routing` (`0.955`), and `domain` (`0.901`), but still confuses the finer internal distinction between `stage:4_prompt_routing` vs `stage:1_first_pass_notes` (`0.360`) on unseen inventory tables.
3. **Sub-domain transfer on held-out conference participants (`Track B2`, `domain = 0.119`):** On held-out participant files whose sub-domain (`tame_topology_exit`, `fermat_selmer`) differed from the rest of their conference thread (`derivateurs_localizers`, `anabelian_sections`), Pilot #2 defaulted to the thread's dominant mathematical domain while tagging `stage` (`0.943`), `training` (`0.933`), `role` (`0.911`), `verdict` (`0.905`), and `check` (`0.905`) cleanly.
4. **Unseen external Lean/arXiv audit repos (`Track B3`, `verdict = 0.607`, `domain = 0.464`):** Trained on only `89` label-stripped external audit rows; improves `+26.8 pp` over Pilot #1 (`0.4923 -> 0.7604`) with `stage = 1.000`, `training = 0.909`, `role = 0.897`, but is **not** reliable for automated verification verdicts on novel external repositories.
5. **Do NOT naively merge 4-bit QLoRA into BF16:** Direct testing (`task-4360`) showed only `1/16` exact output match when merging the NF4-trained adapter directly into unquantized BF16; load over 4-bit NF4 `Qwen/Qwen3-4B` (fast at `batch_size = 8–12`: `2.04 s/rec`, `~5.2–6.0 GB` VRAM).
6. **Always cap record body tokens BEFORE constructing the chat prompt:** Naive `truncation=True, max_length=1024` on the full prompt clips the trailing assistant header (`\n\nJSON:<|im_end|>\n<|im_start|>assistant...`) on dense TSV chunks (`~446`-token vocab/template header). Use [`eval_and_tag_pilot2.py`](../../scripts/eval_and_tag_pilot2.py)'s dynamic budget (`max_total_tokens=1000`, `0` clipped prompts -> `100.0%` JSON `parse_ok`).

---

## Verified Zero-Clipping 4-Track Benchmark (`425` Strictly Disjoint Val Records, `0` Clipped Prompts)

All four tracks enforce strict zero leakage (`pilot2_dataset_manifest.json`, `zero_leakage_verified: true`): entity-group disjoint (`Track A`), source-file disjoint (`Track B1` holds out complete unseen files including `GEMINI_G1`, `GLOBAL_01`, `CODEX_G1`, `TOMES_INTEGRATION_TODO`, `EDITIONS_INVENTORY`, `TOMES_BOARD`, `TRAINING_DATA_OCR_SHEETS`; `Track B2` holds out complete conference participant files including `EXIT_reviewer`, `FERMAT`, `CODEX_FOLLOWUP_08/09`), and repo-disjoint with all `verdict=`/`epistemic_tag=` columns stripped (`Track B3`).

| Track (`0` clipped prompts, `max_prompt_tokens = 997 <= 1024`) | `n` | Pilot #1 (`v0.4.0`) Clean | Pilot #2 Ep 1 Clean | **Pilot #2 Ep 2 (`v0.6.0`)** | Delta (`v0.4.0 -> v0.6.0`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Mean across 4 tracks** | `425` | `0.4531` | `0.7464` | **`0.8145`** | **`+36.1 pp`** |
| **Overall pooled micro-F1** | `425` | `0.5743` | `0.8327` | **`0.8542`** | **`+28.0 pp`** |
| `track_a_fable` (entity-disjoint Fable holdout) | `223` | `0.9072` | `0.8774` | **`0.8848`** | `-2.2 pp` |
| `track_b1_ops_inventory` (unseen ops/inventory/editions/OCR files) | `132` | `0.0180` | `0.8362` | **`0.8332`** | **`+81.5 pp`** |
| `track_b2_conference` (unseen linear multi-AI conference files) | `42` | `0.3949` | `0.7243` | **`0.7794`** | **`+38.5 pp`** |
| `track_b3_external_audits` (unseen external audit repos, label-stripped) | `28` | `0.4923` | `0.5475` | **`0.7604`** | **`+26.8 pp`** |
| JSON `parse_ok` rate / Throughput (`batch_size=12`, 4-bit NF4) | `425` | `100.0%` (`4.57 s/rec`) | `100.0%` (`2.72 s/rec`) | **`100.0%` (`2.04 s/rec`)** | **`2.2×` faster** |

### Per-Axis Micro-F1 Breakdown (`pilot2_ep2_clean`)
| Track | `domain` | `stage` | `role` | `epistemic` | `verdict` | `check` | `training` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `track_a_fable` (`n=223`) | `0.740` | `0.945` | `0.948` | `0.883` | `0.879` | `0.758` | `0.918` |
| `track_b1_ops_inventory` (`n=132`) | `0.901` | `0.360` | `0.749` | **`0.970`** | **`0.970`** | **`0.962`** | **`0.955`** |
| `track_b2_conference` (`n=42`) | `0.119` | **`0.943`** | **`0.911`** | `0.714` | **`0.905`** | **`0.905`** | **`0.933`** |
| `track_b3_external_audits` (`n=28`) | `0.464` | **`1.000`** | `0.897` | `0.643` | `0.607` | `0.643` | `0.909` |

---

## Training Data & Rights Provenance (`2,302` Train / `425` Val, Stage 0 v2 Verified)
- `track_a_fable` (`1,373` train / `223` val): Verified `CC0-1.0` `Fable Hunch Lineages` 5 training views (`0` copyrighted prose spans via `prose_index.py`).
- `track_b1_ops_inventory` (`507` train / `132` val): Stage 0 v2 gated project ops, superstructure, edition/glossary, and OCR tooling inventories (`stage0_v2_audit_report.json`: `175` `Circulation.tsv` leaves blocked, `prose_index.py` active, `0` leaked paths/emails/secrets/anti-TDM).
- `track_b2_conference` (`333` train / `42` val): Verbatim linearly ordered, Stage-0-gated multi-AI conference turns across `conf_20261113_derivateurs_exactness`, `conf_20261114_wargame_debate`, and `coord_202612_codex_gemini_tomes` (`46` frontier-curated turns via `extract_codex_gemini_conference.py`, zero encrypted thinking blobs, `0` `prose_index` spans).
- `track_b3_external_audits` (`89` train / `28` val): `CC0-1.0` high-effort audit metadata summaries (`EXTERNAL_MASSIVE_MATH_BLOBS_HIGH_EFFORT_AUDITS_20261226.tsv`, strictly excluding `CC BY-NC-ND`/anti-TDM sources, `verdict=`/`epistemic_tag=` columns stripped from prompts).
