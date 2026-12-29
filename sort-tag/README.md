# Continuous Open-Weight Sort, Tag & Training-Data Curation (`sort-tag/`)

This module implements our continuous local open-weight sorting, tagging, and training-data curation pipeline, evolving the orthogonal 8-axis + 2-axis rights/visibility taxonomy ([`tags_schema_v2.1.json`](tags_schema_v2.1.json), extended from `Fable Hunch Lineages` `tags_schema.json v2.0.0`).

## Core Design Principles
1. **Never mix different questions into one label:** Epistemic claim confidence (`epistemic:*`), primary-verified outcome (`verdict:*`), verification tier (`check:*`), workflow stage (`stage:*`), cognitive role (`role:*`), model identity (`actor:*`), mathematical/technical domain (`domain:*`), training slice (`training:*`), and rights/visibility (`rights_source:*`, `visibility:*`) are kept strictly orthogonal.
2. **Deterministic Stage 0 Rights & Privacy Gate BEFORE any LLM writes public slices ([`scripts/stage0_rights_gate.py`](scripts/stage0_rights_gate.py), CPU 0 MiB VRAM):**
   - Excludes all `175` privacy/circulation-held leaves (`Circulation.tsv`).
   - Excludes copyrighted third-party prose (Grothendieck, Serre, Illusie, Verdier, Erich Hecke d. 1947) via `prose_index.py` fingerprint verification (`0` spans required for `visibility:public_cc0_safe`).
   - Excludes `CC BY-NC-ND` / anti-TDM works (`vincent_liu`, `alienmuse`, `gai-mua`, `no text and data mining`).
   - Isolates `Modified OpenRAIL-M` model outputs (`chandra-ocr-2`) and blocks raw rollout dumps / encrypted provider thinking blobs (`transcript*.jsonl`, `thoughtSignature`, `encrypted_content`), while preserving verbatim clean multi-AI mathematical conference turns (`conference_thread_turn`).
   - Scrubs Windows/Unix local user paths (both `/` and `\`), secrets/tokens, emails, and request/org IDs, verified to `0` residual leaks across all `4,061` `public_cc0_safe` corpus chunks + `404` linear conference turns (`results/stage0_v2_audit_report.json` + `results/codex_gemini_conference_audit.json`).
3. **WDDM-Safe Local Post-Training (`Qwen/Qwen3-4B`, `Apache-2.0`, RTX 4080 SUPER 16 GB):**
   - Runs at `~4.7–6.0 GB` worker VRAM (`<= 9.0 GiB` hard WDDM cap via `scripts/wddm_gpu_guard.py`, `PagedAdamW8bit`, `BELOW_NORMAL_PRIORITY_CLASS`, `0` OOMs, `0` `nvlddmkm` driver resets).
   - **Key engineering findings verified in Pilot #2:**
     - **Dynamic record-body token capping (`eval_and_tag_pilot2.py`):** Capping ONLY the record body (`max_total_tokens=1000`, accounting for the `~446`-token vocab/chat header) eliminates trailing assistant-header clipping on dense TSV chunks and raises JSON `parse_ok` to **`100.0%` (`425/425`)**.
     - **4-bit NF4 batch throughput scaling (`batch_size=12`):** Windows `bitsandbytes` 4-bit NF4 runs at a fixed step rate (`~7.6 step/s` from `bs=1..16`), so `batch_size=12` yields **`2.04 s/rec`** (`122 tok/s` at `bs=16`, `5.7 GB` peak) — keep QLoRA adapters on 4-bit NF4 rather than naively merging into BF16 (`1/16` exact match in direct check).

## Released Adapters & Honest Benchmark Progression (`425` Strictly Disjoint Val Records, `0` Clipped Prompts)

| Adapter | Base (`License`) | Mean 4-Track F1 | Track A: Fable (`n=223`) | Track B1: Unseen Ops/Inv (`n=132`) | Track B2: Unseen Conferences (`n=42`) | Track B3: Unseen Ext. Audits (`n=28`) | `parse_ok` / Speed | Release |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `Qwen/Qwen3-4B` Zero-Shot *(Fable holdout only)* | `Qwen3-4B` (`Apache-2.0`) | — | `0.1933` | — | — | — | `69.1%` | — |
| [`sort_tag_pilot1_qwen3_4b_qlora`](models/sort_tag_pilot1_qwen3_4b_qlora/README.md) | `Qwen3-4B` (`Apache-2.0`) | `0.4531` | **`0.9072`** | `0.0180` *(OOD collapse)* | `0.3949` | `0.4923` | `100.0%` (`4.57 s/rec`) | [`v0.4.0-sort-tag-pilot1`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/tag/v0.4.0-sort-tag-pilot1) |
| **[`sort_tag_pilot2_qwen3_4b_qlora`](models/sort_tag_pilot2_qwen3_4b_qlora/README.md)** *(recommended)* | `Qwen3-4B` (`Apache-2.0`) | **`0.8145`** (`+36.1 pp`) | `0.8848` (`-2.2 pp`) | **`0.8332`** (`+81.5 pp`; `epistemic 0.970`, `verdict 0.970`, `check 0.962`) | **`0.7794`** (`+38.5 pp`; `stage 0.943`, `verdict 0.905`) | **`0.7604`** (`+26.8 pp`) | **`100.0%` (`2.04 s/rec`)** | [`v0.6.0-sort-tag-pilot2`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/tag/v0.6.0-sort-tag-pilot2) |

## Full Stage 0 v2 Corpus Tagging (`4,465` Verified CC0 Records, `0` Leaks, [`results/stage0_v2_tagging_summary.json`](results/stage0_v2_tagging_summary.json))
Using `v0.6.0-sort-tag-pilot2` (`Qwen/Qwen3-4B` 4-bit NF4, `--tag-only --resume --batch-size 12 --max-new-tokens 160`, `1.35 s/chunk` on `public_cc0_safe`, `0.88–1.02 s/chunk` on conference turns):
- **`public_cc0_safe.jsonl` (`4,061 / 4,061`, `100.0%` `parse_ok`, `0` invalid vocab, `0` path/privacy leaks):** Separates pure ops/inventory logs (`codex_ops_tsv` `115/115`, `tomes_ops_inventory_tsv` `473/474`, `what_we_have_md` `745/764` -> `verdict:not_applicable_ops_record`, `check:T0_unchecked`) from mathematical audit/claim records (`external_audits_tsv` `117/117` `stage:6_audit_catch` / `role:independent_referee`; `tomes_superstructure_tsv` splits `1,493` ops rows from `~997` math claim/refutation/calibration rows across `s6_complex_geometry`, `algebraic_geometry_general`, `derivateurs_localizers`, `anabelian_sections`).
- **`conference_threads_public_cc0.jsonl` (`358 / 358`, `100.0%` `parse_ok`, `358/358` linear metadata intact):** `100%` conservative tagging (`stage:2_conference_debate`, `role:conference_debater`, `verdict:routed_pending_claim_audit`, `check:T0_unchecked`, `training:multi_agent_debate`).
- **`codex_gemini_conference_turns.jsonl` (`46 / 46`, `100.0%` `parse_ok`, `46/46` metadata intact):** Out-of-distribution coordination/handoff format exposed a concrete Pilot #3 target (see gaps below).

## Honest Scope & Remaining Gaps
- Pilot #2 is genuinely usable right now for **multi-domain pre-sorting, ops-vs-math filtering (`97.0%` accurate at refusing `proved_as_stated` on unseen inventory/ops files), conference-turn structuring (`stage 0.943`, `role 0.911`, `verdict 0.905`), and Fable-style lineage indexing (`0.885`)** at `1.35–2.04 s/rec` and `$0` API cost.
- Remaining known weaknesses to address in Pilot #3:
  1. `29 / 4,061` (`0.71%`) `public_cc0_safe` rows had `6/7` axes populated with 1 empty axis (`19` missing `stage` on `GEMINI_G1_ALL_461_RUNS_SUPERSTRUCTURE.tsv`, `9` missing `epistemic` on `GLOBAL_03_OUR_HEADLINE_SETTLEMENTS_AND_DEPENDENCIES.tsv`, `1` missing `training`).
  2. Out-of-distribution coordination/handoff turns (`codex_gemini_conference_turns.jsonl`, `n=46`) over-assigned `stage:6_audit_catch` (`41/46`) and `check:T4_checked_in_use` (`30/46`) on `35` ops/meta turns (`CODEX_FOLLOWUP_01.md`, `SHARED_CHANNEL.md`).
  3. Benchmark weaknesses on Track B1 ops `stage:4_prompt_routing` vs `stage:1_first_pass_notes` split (`0.360`), Track B2 out-of-thread conference sub-domain transfer (`0.119`), and Track B3 small-sample external audit adjudication (`verdict 0.607`, `domain 0.464`). Never use a 4B local tagger as a substitute for independent mathematical proof verification (`check:T1`/`T2`).
