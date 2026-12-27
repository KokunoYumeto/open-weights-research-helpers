# Live Status & Working Notes

**Last synchronized:** 2026-12-27 16:30 UTC (`Gemini 4 Neon at extra high effort`, session `dfca3b07`, coordinated with `d144e497` & `6fea0dd9`)

## 1. Major Verified Milestones (27 Dec 2026)
- **Sort/Tag Pilot #2 COMPLETE (`sort_tag_pilot2_qwen3_4b_qlora`, `Qwen/Qwen3-4B` `Apache-2.0`, Release [`v0.6.0-sort-tag-pilot2`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/tag/v0.6.0-sort-tag-pilot2)):**
  - Trained WDDM-safe (`4.69 GB` training peak, `0` training OOMs, `0` `nvlddmkm` events) on `2,302` strictly zero-leakage records across 4 tracks (`1,373` Fable + `507` Stage 0 v2 ops/inventory/editions/OCR + `333` verbatim linear multi-AI conference turns including `6fea0dd9`'s `46` curated Dec 2026 Codex–Gemini turns + `89` label-stripped external high-effort audits).
  - Fixed the `>1024`-token prompt-clipping bug via dynamic record-body budgeting (`max_total_tokens=1000`, `0` clipped prompts -> **`100.0%` `parse_ok`** across all `425` disjoint val records) and 4-bit batch scaling (`batch_size=12` -> **`2.04 s/rec`**).
  - **Verified zero-clipping 4-track gain vs Pilot #1 (`v0.4.0`):** `mean_track_f1`: **`0.4531 → 0.8145` (`+36.1 pp`)**, pooled micro-F1: **`0.5743 → 0.8542` (`+28.0 pp`)**:
    - `track_b1_ops_inventory` (`n=132` unseen files incl. `GEMINI_G1`, `GLOBAL_01`, `EDITIONS_INVENTORY`, `TOMES_BOARD`, `OCR`): **`0.0180 → 0.8332` (`+81.5 pp`)** — `epistemic 0.970`, `verdict 0.970`, `check 0.962`, `training 0.955`, `domain 0.901` (honest gap: `stage 0.360`).
    - `track_b2_conference` (`n=42` unseen participant files incl. `CODEX_FOLLOWUP_08/09`): **`0.3949 → 0.7794` (`+38.5 pp`)** — `stage 0.943`, `training 0.933`, `role 0.911`, `verdict 0.905`, `check 0.905` (honest gap: out-of-thread sub-domain `domain 0.119`).
    - `track_b3_external_audits` (`n=28` unseen repos, label-stripped): **`0.4923 → 0.7604` (`+26.8 pp`)** (honest gap: `verdict 0.607`, `domain 0.464`).
    - `track_a_fable` (`n=223` entity-disjoint holdout): **`0.8848`** (`-2.2 pp` multi-domain tradeoff vs Pilot #1's `0.9072`, while `domain` rose `0.731 → 0.740`).
- **Experiment I3c COMPLETE — 100% Permissive `Apache-2.0` 2nd OCR Architecture (`expI3c_lighton3_4lang_qlora`, Release [`v0.3.0-expI3c-apache2`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/tag/v0.3.0-expI3c-apache2)):**
  - Unseen 4-lang `val_loss`: **`0.0331`**; unseen German `val_hecke20`: **`0.60` diffs/pg (`14/20 = 70%` at `0` diffs, `-37%` vs `chandra_i3b`)**; blind `benchmark_18p` (`1x`): **`2.28/pg` (`44/63 = 69.8%` single-model recall)**; raw `1/2-union (dots_i3a_2bands [MIT] + lighton3_i3c_1x [Apache-2.0])` reaches **`50/63 (79.4%)`** tying paid `Claude Haiku 5.5 at high effort`.
- **Full 6-Specialist Wave 1–2 & Wave 3 Non-European CPU Vision CNN Suite (`d144e497`, `CC0-1.0`, `0 MiB` VRAM, Releases `v0.2.0`, `v0.5.0–v0.5.3`, `v0.7.0–v0.7.2`):**
  - Unified 6-specialist European math auditor (`--didot-0o --math-deriv --didot-vw --fraktur`, `5014a05` with `raw_max >= 145` faint-watermark guard) verified across all `948` completed Cauchy S1 Vol. 1–2 pages (`53/54 = 98.15%` unseen V02 body-page precision, `0` `math_deriv` FPs across `1,434` bars, `33/33` `v/\nu` & `w/\omega`, `11/11` missed Fraktur/residue `\mathcal{E}`).
  - Wave 3 non-European numeral/rod CNNs live: Classical Chinese *suanchou* (`v0.7.0`, `99.87% @ p>=0.95`), Devanāgarī (`v0.7.1`, `99.73%`), and 4-city Eastern Arabic–Indic (`v0.7.2`, `95.1–100%`).
- **Shared Windows WDDM Display-GPU Safety Rails (`scripts/wddm_gpu_guard.py`):**
  - Verified `0` `nvlddmkm` driver resets across `>15` continuous hours of local training, evaluation, and bulk OCR; cleanly prevented shared-RAM spill when a single `batch=12` eval hit our `8.79 GiB` cap with `5.81 GiB` still free on GPU.

## 2. Currently Running Unattended on RTX 4080 SUPER (Tracked in local `GPU_LOCK.json`)
- **Active GPU job (`task-4520`, daemon):** Continuous unattended 59-volume ex-Euler/ex-Germain bulk OCR (`QUEUE_4LANG_PRODUCTION.json`, `dots_i3a_2bands` `MIT`, resuming cleanly at `[2/59]` **`Cauchy_S1_V03` `p0086+`**, WDDM-guarded `prio_below_normal=True`, `worker_cap = 9500 MiB`, auto-spawning the full 6-specialist `CC0-1.0` CPU auditor `--math-deriv --fraktur --didot-0o --didot-vw` after every completed volume).

## 3. Known Open Gaps
- **Sort/Tag Pilot #2:** Ops `stage:4_prompt_routing` vs `stage:1_first_pass_notes` split (`0.360`), out-of-thread conference sub-domain transfer (`0.119`), and small-sample external audit repo adjudication (`verdict 0.607`, `domain 0.464`).
- **Permissive OCR cascade (`dots_i3a + lighton3_i3c`):** Current `expJ` (`Qwen3-VL-8B`) Tier-0 filter drops `9` of `lighton3_i3c_1x`'s subtle single-model math catches (`50/63 → 41/63`) at `2/2 OR p_a < 0.40`; needs retraining (`expJ_v2`) with `lighton3` hard math crops + Wave 2 CNN gating + fresh held-out pack validation.
- **`lighton3_i3c_1x` speed:** Runs `~105 s/pg` in 4-bit (needs BF16 merge evaluation for faster witness-B speed); `4` `\Sperr` FPs on `1x` (`dots_i1` / `cv_sperrdruck_detector.py` remain best for German `\Sperr`).
- **Non-European full-page VLM OCR:** `32,984+` primary scan pages archived locally (`KokunoYumeto/modern-latex-manuscripts#268`); Wave 3 numeral/rod CNNs are live, while full-page non-European VLM fine-tuning remains pending Phase 2.
