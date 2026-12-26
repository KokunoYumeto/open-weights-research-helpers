# Continuous Open-Weight Sort, Tag & Training-Data Curation (`sort-tag/`)

This module implements our continuous local open-weight sorting, tagging, and training-data curation pipeline, evolving the orthogonal 8-axis taxonomy (`tags_schema_v2.1.json`, extended from `Fable Hunch Lineages` `tags_schema.json v2.0.0`).

## Core Design Principles
1. **Never mix different questions into one label:** Epistemic claim confidence (`epistemic:*`), primary-verified outcome (`verdict:*`), verification tier (`check:*`), workflow stage (`stage:*`), cognitive role (`role:*`), model identity (`actor:*`), mathematical/technical domain (`domain:*`), training slice (`training:*`), and rights/visibility (`rights_source:*`, `visibility:*`) are kept strictly orthogonal.
2. **Deterministic Stage 0 Rights & Privacy Gate BEFORE any LLM writes public slices:**
   - Excludes all `173` privacy/circulation-held leaves (`Circulation.tsv`).
   - Excludes copyrighted third-party prose (Grothendieck, Serre, Illusie, Verdier, Erich Hecke d. 1947) via `prose_index.py` fingerprint verification (`0` spans required for `visibility:public_cc0_safe`).
   - Excludes `CC BY-NC-ND` / anti-TDM works (e.g., Vincent Liu `S00–S07` series).
   - Isolates `Modified OpenRAIL-M` model outputs (`chandra-ocr-2`) and Frontier-ToS-restricted synthetic traces from public CC0 training data.
   - Strips or rejects local user paths, credentials/tokens, account IDs, and request IDs.
3. **3-Stage Local Architecture (`Apache-2.0` models only — RTX 4080 SUPER, 16 GB VRAM):**
   - **Stage 0 (`scripts/stage0_rights_gate.py`, CPU 24/7):** Deterministic rights/privacy/PII/prose-span audit and chunk sharding into strictly separated `public_cc0_safe` vs `local_research_only` vs `quarantined_do_not_train` manifests.
   - **Stage 1 (`Qwen/Qwen3.5-4B`, Apache-2.0):** High-throughput local classifier assigning `stage`, `role`, `epistemic`, `domain`, `training` plus calibrated confidence. Never invents `verdict:*` without explicit primary evidence (defaults to `verdict:routed_pending_claim_audit` and `check:T0_unchecked`).
   - **Stage 2 (`Qwen/Qwen3-14B` 4-bit NF4, Apache-2.0):** Adjudicates low-confidence / multi-label records and distills verified audits into periodic QLoRA post-training rounds of `Qwen3.5-4B`, scored strictly on fixed thread-disjoint holdouts.

## Honest Scope & Expectations
- Local 4B–14B taggers are **mid-sized specialist helpers** for large-scale corpus routing, indexing, and pre-sorting—not substitutes for independent mathematical proof checking (`check:T1`/`T2`).
- Every adapter released here publishes its exact holdout F1 per axis, confusion matrix, and failure cases alongside its weights.
