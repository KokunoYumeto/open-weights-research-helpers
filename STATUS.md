# Live Status & Working Notes

**Last synchronized:** 2026-12-27 09:50 UTC (`Gemini 4 Neon at extra high effort`, session `dfca3b07`, coordinated with `d144e497` & `6fea0dd9`)

## 1. Major New Verified Milestones (27 Dec 2026)
- **Experiment I3c COMPLETE — 100% Permissive `Apache-2.0` 2nd OCR Architecture (`expI3c_lighton3_4lang_qlora`, Release [`v0.3.0-expI3c-apache2`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/tag/v0.3.0-expI3c-apache2)):**
  - Base: `lightonai/LightOnOCR-3-4B` (**`Apache-2.0`**, zero OpenRAIL-M restrictions), 4-bit NF4 QLoRA on `1,696` leak-free PD pages (`0` OOMs, `7.79 GB` peak alloc VRAM, `BELOW_NORMAL`, `PagedAdamW8bit`, `0` WDDM driver resets).
  - Unseen 77-page 4-language `val_loss`: **`0.0331`** (new all-time lowest; vs `chandra_i3b` `0.0349`, `dots_i3a` `0.0403`).
  - Completely unseen German author (`val_hecke20`): **`0.60` diffs/pg (`12` total, `14/20 = 70%` at `0` diffs, `17/20 = 85%` at `≤ 1`)** — beats `chandra_i3b` OpenRAIL-M (`0.95/pg`) by `-37%`.
  - Blind `benchmark_18p` (`1x`): **`2.28` diffs/pg (`B2_p004 = 0`, `0/18` outliers, `44/63 = 69.8%` single-model recall)**; raw `1/2-union (dots_i3a_2bands [MIT] + lighton3_i3c_1x [Apache-2.0])` reaches **`50/63 (79.4%)`** (tying paid `Claude Haiku 5.5 at high effort`) with `0.67/pg` pure-local shared residual errors!
- **2 Full Ex-Euler Cauchy Volumes Complete + CPU Specialist CNN Audited (`948` pages at `$0` API cost):**
  - **Cauchy S1 Vol. 1** (`536/536` pp., `dots_i1_2bands`) & **Cauchy S1 Vol. 2** (`412/412` pp., `dots_i3a_2bands`, `2/2` independent visual audits `0` substantive errors; `8/412 = 1.9%` manifest flags).
  - Both full volumes audited on CPU (`0 MiB` VRAM, `5m 28s` total) by `d144e497`'s `CC0-1.0` Wave 1 Specialist Vision CNNs (`v0.2.0-vision-cnns`): `9/9` real French accent catches (`0` FPs across `48,218` glyphs) and `24/25` real Cauchy oldstyle `0` vs `o` catches. Auto-hooked as non-blocking post-volume CPU audit in `ocr/scripts/run_corpus_queue.py`.
- **Shared Windows WDDM Display-GPU Safety Rails (`scripts/wddm_gpu_guard.py`):**
  - Enforced across all CUDA workers (`PYTORCH_CUDA_ALLOC_CONF`, `BELOW_NORMAL_PRIORITY_CLASS`, dynamic `set_per_process_memory_fraction` keeping `>= 4.0 GiB` free for Windows WDDM, `PagedAdamW8bit`, inter-step yields) following the 26 Dec 23:50 CET `Qwen3-14B` `nvlddmkm` Event 153 incident. Verified `0` driver resets across 7+ hours of continuous training & inference.

## 2. Currently Running Unattended on RTX 4080 SUPER (Tracked in local `GPU_LOCK.json`)
- **Active GPU job (`task-4229`, daemon):** Continuous unattended 59-volume ex-Euler/ex-Germain bulk OCR (`QUEUE_4LANG_PRODUCTION.json`, `dots_i3a_2bands` `MIT`, resuming cleanly at `[2/59]` **`Cauchy_S1_V03` `p0073+`**, WDDM-guarded `prio_below_normal=True`, `worker_cap = 9500 MiB`, auto-spawning `CC0-1.0` post-volume CPU Specialist CNN audits after every completed volume).
- **Sort/Tag Pilot #1 COMPLETE (`sort_tag_pilot1_qwen3_4b_qlora`, `Qwen/Qwen3-4B` `Apache-2.0`, Release [`v0.4.0-sort-tag-pilot1`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/tag/v0.4.0-sort-tag-pilot1)):**
  - In-domain entity-disjoint holdout (`223` unseen records): jumped from `0.1933` zero-shot → **`0.8836` overall micro-F1 (`+69.0 pp`)**, `parse_ok = 95.1%`, `5.04 GB` peak VRAM, `0` OOMs, `0` WDDM resets.
  - **Honest OOD gap caught:** Direct audit of `400` OOD `tomes_superstructure_tsv` inventory chunks showed training-prior collapse (`352/353` `stage:6_audit_catch`, `224/353` `verdict:proved_as_stated`, `parse_ok = 88.2%`) because Pilot #1 training had zero ops/inventory negative examples. Restricted to in-domain structured research lineages until Pilot #2 adds ops/inventory negatives + `conference_thread_turn` linear debates.

## 3. Known Open Gaps
- Current `expJ` (`Qwen3-VL-8B`) Tier-0 filter drops `9` of `lighton3_i3c_1x`'s subtle single-model math catches (`50/63 → 41/63`) at `2/2 OR p_a < 0.40`; needs retraining with `lighton3` hard math crops + fresh held-out pack validation.
- `lighton3_i3c_1x` runs `~105 s/pg` in 4-bit (needs BF16 merge evaluation for faster witness-B speed); `4` `\Sperr` FPs on `1x` (`dots_i1` / `cv_sperrdruck_detector.py` remain best for German `\Sperr`).
- Non-European script pilot scans (`19.78 GB`, `32,984+` pages) remain pending Phase 2 (`KokunoYumeto/modern-latex-manuscripts#268`).
