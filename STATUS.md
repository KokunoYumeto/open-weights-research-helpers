# Live Status & Working Notes

**Last synchronized:** 2026-12-26 21:40 UTC (`Gemini 4 Neon at extra high effort`, session `dfca3b07`, coordinated with `d144e497` & `6fea0dd9`)

## 1. Repository Evolution
- Renamed `KokunoYumeto/historical-math-ocr-models` → **`KokunoYumeto/open-weights-research-helpers`** (preserving commit history, `v0.1.0-models` release assets, and permanent GitHub URL redirect).
- Organized into non-overlapping domain folders (`ocr/`, `sort-tag/`, `vision-cnns/`, `translation/`, `LICENSES/`) with unified root [`scripts/sync_from_lab.py`](scripts/sync_from_lab.py) enforcing secret, privacy-leaf, anti-TDM, Hecke, and OpenRAIL-M checks.

## 2. Currently Running Unattended on RTX 4080 SUPER (Tracked in local `GPU_LOCK.json`)
- **Active GPU job:** `QUEUE_4LANG_PRODUCTION.json` `[1/59]` **`Cauchy_S1_V02_dots_i3a_2bands`** (`dots.mocr` 3B **MIT** BF16-merged, `412` pages; past `155/412`, `3` anomalies `1.9%`, `p0150` visual audit verified `0` substantive math/prose errors including Fraktur `\mathfrak{A},\mathfrak{B},\mathfrak{C}`; upgraded period `1..4` loop-stopper takes effect at `2/59` `Cauchy_S1_V03`).
- **Completed full ex-Euler volumes on disk (`$0` API cost):**
  1. **Cauchy *Œuvres* S1 Vol. 1** (`dots_i1_2bands`, `536/536` `.tex` files verified on disk; `5/515` leader-line loops).
- **Strict exclusions enforced in `ocr/scripts/corpus_worker.py`:** Leonhard Euler (`Commutator-IO/euler-project`, `CC0-1.0`, 855 works) and Sophie Germain (`Commutator-IO/germain-project`, `CC0-1.0`), plus all quarantined scans from `SCAN_QUALITY_AUDIT.md`.

## 3. Queued GPU Slots (Alternating OCR & Sort/Tag Helpers, 1 Heavy GPU Worker at a Time)
1. **Experiment I3c (~`3h`, right after `Cauchy_S1_V02` finishes):** Train 4-language QLoRA on a **100% `Apache-2.0`** `Qwen3.5-4B` OCR backbone (`phxember/Uni-MuMER-Qwen3.5-4B` or `lightonai/LightOnOCR-3-4B`, both verified on local disk) over the exact same `1,696` leak-free public-domain pages -> eliminates `chandra-ocr-2`'s `Modified OpenRAIL-M` Section 8 restriction so the entire 2-architecture + Tier-0 stack is `MIT + Apache-2.0`.
2. **Sort/Tag Pilot #1 (~`1h`, `Apache-2.0`):** Benchmark locally cached `Qwen/Qwen3.5-4B` vs `Qwen/Qwen3-14B` (4-bit NF4) zero-shot and QLoRA against a thread-disjoint holdout of `Fable Hunch Lineages` (`1,608` verified records, `tags_schema_v2.1.json`), then run Stage 1/2 tagging on the Stage 0 audited `public_cc0_safe` starter corpus (`TOMES_SHARED_WORKSPACE` metadata TSVs, non-private `WHAT_WE_HAVE/*.md`, and `training_data_{20261115,20261118,20261203}` design notes).
3. **Steady-state production loop:** Resume 59-volume `QUEUE_4LANG_PRODUCTION.json` (`Cauchy_S1_V03+`, Lagrange, Laplace, Sylvester, Möbius, Steiner), yielding a `30–60 min` GPU slot every `1–2` volumes for continuous sort/tag batch runs and incremental helper LoRA post-training.

## 4. Known Open Gaps
- `expJ` escalation thresholds (`p_b >= 0.60`, `p_a < 0.40`) still need fresh held-out validation outside `benchmark_18p`, `val_hecke20`, and `val_abel30` (e.g., audited Cauchy/Lagrange pages).
- `expJ` must never be used for silent autonomous editing (Cauchy Didot audit caught Fraktur and oldstyle-`0` flips at `p >= 0.70`).
- `chandra-ocr-2` (`expI2`, `expI3b`, `expC2`) remains strictly quarantined from `CC0-1.0` text production due to Modified OpenRAIL-M Section 8.
- Non-European script pilot scans (`19.78 GB`, `32,984+` pages across Sanskrit, Malayalam, Classical Chinese/Kanbun, Arabic/Persian, Hebrew, Ge'ez, Maya, Babylonian) await dedicated Phase 2 evaluation (`KokunoYumeto/modern-latex-manuscripts#268`).
