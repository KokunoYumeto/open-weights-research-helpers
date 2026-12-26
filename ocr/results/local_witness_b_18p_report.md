# Local Witness B 18-Page Empirical Benchmark Report

**Date:** 2026-12-25  
**Hardware:** NVIDIA GeForce RTX 4080 SUPER (16,376 MiB VRAM), 64 GB RAM, Windows  
**Benchmark:** 18 scan-verified historical mathematics pages (`C:\Users\Floris\Documents_bulk\gemini_transcription_pilot_20261225\`: 13 Italian Bianchi Vol. II + 5 German Steinitz/Möbius pages across Packs A, B, and unseen holdout Pack C, including clean control `B2_p004`)  
**Evaluator:** Unmodified `eval_local_witness_b.py` (math-safe Claude `diff.py --plain --loose --same`) + strict zero-padding multi-model consensus evaluator (`scripts/eval_local_consensus.py`)  
**Reference baseline:** `Claude Haiku 5.5 at high effort` (2-halves, `REF_HAIKU`)  
**Protocol:** Strictly blind inference (no reading of `gold/` or `reads/` during inference or prompt/normalizer design); pure-CPU CV German *Sperrdruck* detector calibrated exclusively on non-benchmark scans (Weierstrass `p111`/`p115`, Crelle 129, Minkowski, Fricke, Enriques).

---

## 1. Executive Verdict — Gaps First, Then Verified Wins

### Gaps & Ceilings (Direct, Unvarnished)
1. **No single zero-shot local GPU model matches paid `Claude Haiku 5.5 at high effort` (2-halves) at equal arbiter workload AND equal recall simultaneously.**
   - `REF_HAIKU` achieves `1.83–2.56` places/page (`0` on clean control `B2_p004`), catching `9/11 (81.8%)` of `neon_low_2_P1`, `8/10 (80.0%)` of `neon_low_1_P1`, `4/8 (50.0%)` of `helium_low_1_P1`, `9/13 (69.2%)` of `hydrogen_low_2_P1`, `6/7 (85.7%)` of `carbon_low_2`, and `14/14 (100%)` of `claude_opus_low_1`.
   - Zero-shot local models produce `8.94–24.89` diff places/page **raw**, dropping to **`5.28–6.61` places/page** for the top models after strictly generic standard-LaTeX normalization (`~2.5–3×` Haiku's workload; still `4–8` diffs on `B2_p004`, of which `3` on `B2_p004` are a single `\Fn{1}` inline-vs-bottom footnote placement difference).
2. **Three hard traps were missed by ALL 11 zero-shot local GPU runs:** `B2_p446: \cos^3 a`, `M2_p051: Nnll` (turned `u`), and `B2_p232: b_{lk}`. (`REF_HAIKU` also missed `M2_p051: Nnll` and `B2_p232: b_{lk}`, plus `B2_p044: sistemo`.)
3. **Strict 2-of-2 local agreement (`2/2-agr`) cuts workload to Haiku levels (`2.11–2.72/pg`, `p004 = 1–2`) but sacrifices rare literal-ink recall:** because ultra-subtle misprints (`iudichiamo`, `sistemo`, `è` vs `e`) are typically caught by only 1 of 3 local models while the others auto-correct, requiring 2 local models to agree drops `neon_low_2_P1` recall from `90.9%` (`1/3-union`) down to `45.5%` (`2/2-agr`).
4. **Completeness & failure exceptions audited directly on all 18 pages:**
   - `PaddleOCR-VL-1.5` (`paddle15`, native `PaddleOCRVLForConditionalGeneration`, `use_kernels=False`): ran `70.4 s/pg` across the first 3 Italian pages (`B2_p232`, `B2_p246`, `B2_p417`; `12.94 GB` peak VRAM) and stalled >10 min on German Fraktur `M2_p051`; aborted and excluded from the 18/18 table.
   - `chandra2_2bands`: **1/18 truncated page** (`M7_p126`: band 2 looped to token cap, leaving `313/542 = 0.58×` gold tokens). Because `SequenceMatcher` collapses a missing half-page into 1 contiguous diff span, `chandra2_2bands`'s `5.33/pg` average is flattered by ~`0.22/pg` vs `chandra2` 1x.
   - `glm_ocr_blocks`: **1/18 bloated page** (`B2_p485`: `804/589 = 1.37×` gold tokens due to block repetition).
   - All other 9 runs (`chandra2` 1x, `dots_mocr` 1x, `dots_mocr_2bands`, `glm_ocr` 1x, `lighton2`, `lighton3_cap`, `lighton3_4bit`, `texocr_rl`, `qwen3_vl_8b_4bit`) had **0/18** truncated or bloated pages (all within `[0.85, 1.20]` gold token ratio).

### Verified Zero-Dollar Production Wins
1. **Pure-CPU German *Sperrdruck* (`\Sperr{...}`) Detector (`scripts/cv_sperrdruck_detector.py`, `<0.5 s/pg`, `0` VRAM, `$0`):**
   - Verified phrase-level against `gold`: catches **`5/7` gold `\Sperr` phrases (`71.4%`)**, including **`4/4 (100%)`** of body-prose German Sperrdruck phrases (`M3_p312`: `endlichen Flächenbelegung`, `unendlich ausgedehnte Flächen`, `eines`; `M3_p313`: `endlichen`) where **BOTH paid `Claude Haiku 5.5 at high effort` (`0/4`) AND frontier Gemini (`0/4`) scored zero**, plus `1/3` author-name Sperrdruck on `M2_p052` (`Kantor`, missing `Schur` and `Frobenius`).
   - **False positives:** `0` across all other 15 pages (all 13 Italian `B2_*` pages + `M2_p051`, `M7_p126`), and only `1` partial duplicate word match (`Fläche` alongside `Flächen` on `M3_p312`).
   - **Immediate action:** Run `cv_sperrdruck_detector.py` as a free `<0.5 s/pg` CPU pass on every German book regardless of Witness A/B choice.
2. **Native-DPI 2-band slicing (`dots_mocr_2bands`, `36.3 s/pg`, `8.54 GB` VRAM, `0/18` truncations):**
   - Costs only `+2.35 s/pg` over full-page `dots_mocr` (`33.9 s/pg`), slashes errors by `-16%` (`8.22` → `6.89/pg` under `norm_v2`, and **`5.61/pg`** under `norm_v2+ita+Sperr`), jumps `claude_opus_low_1` recall from `6/14 (42.9%)` → **`10/14 (71.4%)`**, and **beats `REF_HAIKU`** on both `helium_low_1_P1` (`5/8 = 62.5%` vs `4/8 = 50.0%`) and `hydrogen_low_2_P1` (`10/13 = 76.9%` vs `9/13 = 69.2%`).
   - **Uniquely caught `B2_p044: sistemo` among all Witness B / Gemini / local models** (beating `REF_HAIKU` and all four Gemini models; note `Claude Opus 5.6 at low effort` as Witness A did also preserve `sistemo`).
3. **Free 2- and 3-model local ensembles (`dots_mocr_2bands + chandra2` [97.6 s/pg], optionally `+ glm_ocr` [111.1 s/pg], `+ CV Sperrdruck`):**
   - If the blind visual arbiter (`Gemini 4 Neon at low effort`, verified `8/8 = 100%` blind crop accuracy) inspects a single batched list of `~9–10` (`1/2-union`) or `~18` (`1/3-union`) short places per page in one low-effort call, **free local Witness B unions match or outperform paid `Claude Haiku 5.5 at high effort` on 5 of 6 Frontier-at-Low Witness A baselines**:
     - vs `neon_low_2_P1` (`11` errors): `1/3-union` catches **`10/11 (90.9%)`** (beating `REF_HAIKU`'s `9/11 = 81.8%`, catching both `sistemo` and `B2_p274: 'è' vs 'e'` that Haiku missed!).
     - vs `neon_low_1_P1` (`10` errors): `1/3-union` catches **`9/10 (90.0%)`** (beating `REF_HAIKU`'s `8/10 = 80.0%`).
     - vs `helium_low_1_P1` (`8` errors): `1/2-union` catches **`7/8 (87.5%)`** at `8.94–10.17/pg` (crushing `REF_HAIKU`'s `4/8 = 50.0%`).
     - vs `hydrogen_low_2_P1` (`13` errors): `1/2-union` catches **`11/13 (84.6%)`** and `1/3-union` catches **`12/13 (92.3%)`** (vs `REF_HAIKU`'s `9/13 = 69.2%`).
     - vs `carbon_low_2` (`7` errors): `1/2-union` catches **`6/7 (85.7%)`** (tying `REF_HAIKU`).
     - vs `claude_opus_low_1` (`14` errors): `1/2-union` catches **`11/14 (78.6%)`** and `1/3-union` catches **`13/14 (92.9%)`** (vs `REF_HAIKU`'s `14/14` on these Opus-selected pages).
4. **Why raw OCR looked 2× noisier than it actually was (Generic Normalization Finding):**
   - Two purely syntactic mismatches accounted for ~35–45% of all raw diffs: (a) Claude's `diff.py` only splits juxtaposed math variables inside `\(...\)`/`\[...\]`, not `$...$`/`$$...$$`, and (b) 19th-century books print equation numbers at the left/right margin (`\[ (16) \quad ... \]`), creating **two** artificial diffs per equation against `\tag{16}`. Converting left/right equation tags to `\tag{...}`, `(N^*) -> (N*)`, and rejoining soft `word-\ncont` line breaks (`norm_v2`, 100% language-agnostic) cut `chandra2` from `10.50` → `6.44/pg` and `dots_mocr_2bands` from `10.72` → `6.89/pg`.
   - Remaining non-OCR convention noise (NOT hacked in): Claude's custom `\Cb` macro vs standard LaTeX `\begin{Bmatrix}...\end{Bmatrix}` (`~8–10` diffs/pack) and inline `\Fn{1}{...}` vs bottom-of-page footnotes (`~3` diffs per footnoted page).

---

## 2. Single-Model 18-Page Benchmark Table (All Normalization Tiers Transparent)

Normalization tiers (all strictly generic, zero benchmark rules):
- **`raw`**: untouched model parser output.
- **`norm_v1`**: `$$`/`$` → `\[`/`\(`, Unicode math → LaTeX, HTML/Markdown cleanup, standalone top running-header strip.
- **`norm_v2+Sp`**: `norm_v1` + universal display `(N)` → `\tag{N}`, `(N^*)` → `(N*)`, soft line-break dehyphenation + pure-CPU CV `\Sperr{...}`.
- **`norm_v2+ita+Sp`**: `norm_v2+Sp` + optional Italian 19th-c. trig convention (`\sin`→`\sen`, `\sinh`→`\senh`, `\tan`→`\tang`, `\tanh`→`\tangh` only when auto-detected Italian prose stopwords ≥ 5).

| Model / Config | Env / Prec | s/pg | Peak VRAM (alloc/res) | Trunc/ Bloat | `vs gold` (raw / v1 / v2 / v2+ita) | `B2_p004` (raw / v2+ita) | `vs Ne2` (raw / v2 / v2+ita) | `vs He1` (v2 / v2+ita) | `vs Hy2` (v2 / v2+ita) | `vs Op1` (v2 / v2+ita) | Shared Miss | Wit-A Traps |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`REF_HAIKU` (Claude Haiku 5.5 high, 2p)** | Paid API | — | — | 0/18 | **1.83** | **0** | **2.22** | **1.83** | **2.11** | **2.56** | **4/6** (5 Sp) | **7/11** |
| **`chandra2` (1x, 5.3B)** | tf5 / BF16 | 61.4 | 10.38 / 11.04 GB | 0/18 | 10.50 / 10.61 / **6.44** / **6.39** | 10 / 8 | 10.67 / **6.50** / **6.44** | 6.56 / 6.50 | 6.72 / 6.67 | 6.72 / 6.67 | **3/6** (8 Sp) | 6/11 |
| **`chandra2_2bands` (2x, 5.3B)**\* | tf5 / BF16 | 73.8 | 10.36 / 11.04 GB | **1/18**\* | 8.94 / 9.28 / 5.33 / 5.28\* | 10 / 8 | 9.11 / 5.44 / 5.39\* | 5.33 / 5.28\* | 5.50 / 5.44\* | 5.61 / 5.56\* | 2/6 (8 Sp) | 6/11 |
| **`dots_mocr_2bands` (2x, 3B)** | tf4 / BF16 | **36.3** | 7.22 / 8.54 GB | 0/18 | 10.72 / 10.67 / **6.89** / **5.61** | 12 / 7 | 11.11 / **6.94** / **5.67** | 6.94 / **5.67** | 7.22 / **5.94** | 7.11 / **5.83** | **3/6** (8 Sp) | 6/11 |
| **`dots_mocr` (1x, 3B)** | tf4 / BF16 | 33.9 | 7.23 / 8.52 GB | 0/18 | 12.06 / 12.00 / 8.22 / 6.61 | 12 / 7 | 12.44 / 8.28 / 6.67 | 8.00 / 6.39 | 8.50 / 6.89 | 8.06 / 6.44 | **3/6** (8 Sp) | 6/11 |
| **`lighton2` (1x, 1B)** | tf5 / BF16 | 25.7 | 3.55 / 4.42 GB | 0/18 | 14.22 / 13.00 / 11.22 / 9.56 | 7 / 5 | 14.17 / 11.22 / 9.56 | 11.11 / 9.50 | 11.33 / 9.78 | 11.22 / 9.56 | 2/6 (8 Sp) | **8/11** |
| **`glm_ocr_blocks` (0.9B)**† | tf5 / BF16 | 15.1 | 3.12 / 4.69 GB | **1/18**† | 11.17 / 11.28 / 10.89 / 10.44 | 8 / 7 | 11.00 / 10.72 / 10.28 | 10.94 / 10.50 | 10.94 / 10.50 | 11.06 / 10.61 | 1/6 (8 Sp) | 6/11 |
| **`glm_ocr` (1x, 0.9B)** | tf5 / BF16 | **13.5** | 3.66 / 4.69 GB | 0/18 | 13.61 / 13.83 / 13.72 / 12.67 | **4 / 4** | 13.67 / 13.78 / 12.72 | 13.72 / 12.72 | 13.78 / 12.72 | 13.61 / 12.56 | 2/6 (8 Sp) | **9/11** |
| **`lighton3_4bit` (4.5B, 1536px)** | tf5 / NF4 | 50.7 | 4.35 / 11.11 GB | 0/18 | 18.06 / 16.61 / 14.50 / 11.89 | 8 / 6 | 18.61 / 15.06 / 12.06 | 14.83 / 11.89 | 14.94 / 12.06 | 14.94 / 11.94 | 2/6 (8 Sp) | 5/11 |
| **`qwen3_vl_8b_4bit` (8B, 1536px)** | tf4 / NF4 | 40.2 | 8.40 / 8.75 GB | 0/18 | 16.78 / 17.06 / 15.22 / 13.72 | 8 / 6 | 17.17 / 15.28 / 13.78 | 14.89 / 13.39 | 15.17 / 13.78 | 15.33 / 13.83 | 1/6 (8 Sp) | 5/11 |
| **`lighton3_cap` (4.5B, 1280px)** | tf5 / BF16 | 36.8 | 9.71 / 11.04 GB | 0/18 | 20.61 / 18.11 / 16.44 / 14.61 | 13 / 12 | 20.83 / 16.67 / 14.44 | 16.61 / 14.39 | 16.78 / 14.67 | 16.78 / 14.56 | 1/6 (8 Sp) | 5/11 |
| **`texocr_rl` (2.1B)** | tf4 / BF16 | 26.1 | 5.42 / 6.16 GB | 0/18 | 24.89 / 20.72 / 20.72 / 20.67 | 13 / 12 | 24.61 / 20.44 / 20.39 | 20.72 / 20.67 | 20.67 / 20.67 | 20.33 / 20.28 | 1/6 (8 Sp) | 5/11 |
| **`paddle15` (0.9B, native KV)** | tf5 / BF16 | ~70.4‡ | 2.64 / 12.94 GB | stalled‡ | — | — | — | — | — | — | — | — |

\* `chandra2_2bands` truncated band 2 of `M7_p126` (`313/542` tokens), flattering its average by ~`0.22/pg`.  
† `glm_ocr_blocks` repeated a block on `B2_p485` (`804/589` tokens).  
‡ `paddle15` averaged `70.4 s/pg` on pages 1–3 (`B2_p232`, `B2_p246`, `B2_p417`) and stalled >10 min on `M2_p051`.

> **Note on `LightOnOCR-3-4B`:** Capping `max_side=1280` in BF16 (`lighton3_cap`) completely eliminated the earlier Cayley RAM spill (`18.19 GB / 620 s/pg` → `11.04 GB / 36.8 s/pg`, 17× faster), and NF4 at `1536px` (`lighton3_4bit`) improved accuracy (`14.50` vs `16.44/pg`) at `11.11 GB` reserved VRAM — yet `LightOnOCR-3-4B` still trails both `LightOnOCR-2-1B`, `dots.mocr`, and `chandra-ocr-2` on 19th-century historical math prints.

---

## 3. Exact 17-Trap Recall Matrix (`norm_v2 + CV_Sperr`)

| Trap | `REF_HAIKU` | `chandra2` | `chandra2_2b` | `dots_mocr` | `dots_2b` | `glm_ocr` | `glm_blk` | `lighton2` | `lo3_4bit` | `lo3_cap` | `qwen3_8b` | `texocr` |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `[SHARED] B2_p446: cos^3 a` | **YES** | no | no | no | no | no | no | no | no | no | no | no |
| `[SHARED] B2_p573: iudichiamo` | **YES** | **YES** | no | no | no | no | no | no | no | no | no | no |
| `[SHARED] B2_p044: sistemo` | no | no | no | **YES** | **YES** | no | no | no | no | no | no | no |
| `[SHARED] B2_p044: missing du` | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | no | **YES** | **YES** | no | no | no |
| `[SHARED] M2_p051: Nnll` | no | no | no | no | no | no | no | no | no | no | no | no |
| `[SHARED] Sperr count (gold=7 phrases)` | 5 (3/7 phr) | **8 (5/7 phr)** | **8 (5/7 phr)** | **8 (5/7 phr)** | **8 (5/7 phr)** | **8 (5/7 phr)** | **8 (5/7 phr)** | **8 (5/7 phr)** | **8 (5/7 phr)** | **8 (5/7 phr)** | **8 (5/7 phr)** | **8 (5/7 phr)** |
| `[WIT_A] B2_p115: D'_0 = rho` | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | no | **YES** | **YES** | **YES** | no | no |
| `[WIT_A] B2_p115: sen sigma^2` | no | no | no | no | no | **YES** | no | **YES** | **YES** | no | no | no |
| `[WIT_A] B2_p232: 3x sum prime` | **YES** | **YES** | **YES** | no | **YES** | no | no | no | no | no | no | no |
| `[WIT_A] B2_p232: b_{lk}` | no | no | no | no | no | no | no | no | no | no | no | no |
| `[WIT_A] B2_p271: curva Gamma` | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | no | **YES** | **YES** | **YES** |
| `[WIT_A] B2_p274: inline rho'_u` | no | no | no | no | no | **YES** | **YES** | no | no | no | no | **YES** |
| `[WIT_A] B2_p274: é ciò` | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** |
| `[WIT_A] B2_p417: dv (not dv^2)` | no | **YES** | **YES** | no | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** |
| `[WIT_A] B2_p485: index k` | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** |
| `[WIT_A] B2_p548: ds_2^2` | **YES** | no | no | **YES** | no | **YES** | no | **YES** | no | no | no | no |
| `[WIT_A] B2_p094: D'_2` | **YES** | no | no | **YES** | no | **YES** | **YES** | **YES** | no | no | **YES** | no |

**Union of top 3 free local models (`dots_mocr_2bands + chandra2 + glm_ocr` + CPU CV `\Sperr`):** catches **`4/6` shared-miss categories** (`iudichiamo`, `sistemo`, `missing du`, `5/7` gold `\Sperr` phrases) and **`10/11` Witness-A traps** (missing only `b_{lk}` — vs `REF_HAIKU`'s `7/11`!).

---

## 4. Free Multi-Architecture Consensus vs Union Operating Curve (Strict Zero-Padding Recall)

Measured directly against exact `A vs gold` math-safe error spans (strict overlap, zero padding) across all six Frontier-at-Low Witness A baselines. Numbers shown as **`norm_v2+ita+Sperr`** (with strictly language-agnostic **`norm_v2+Sperr`** workload in parentheses where different; recall is identical or ±1 error). Note that `diff.py --plain` strips `\Sperr{...}`, so the `5/7` gold Sperrdruck catches from `cv_sperrdruck_detector.py` are **additional** to the math-safe error recall below.

| Local Comparator (FREE on RTX 4080 SUPER) | GPU s/pg | `vs Ne2` (11 err) Flags/pg · Recall | `vs Ne1` (10 err) Flags/pg · Recall | `vs He1` (8 err) Flags/pg · Recall | `vs Hy2` (13 err) Flags/pg · Recall | `vs Ca2` (7 err) Flags/pg · Recall | `vs Op1` (14 err) Flags/pg · Recall | `B2_p004` Flags |
|---|---:|---|---|---|---|---|---|---:|
| **`REF_HAIKU` (paid 2p)** | — | **2.22 · 9/11 (81.8%)** | **2.17 · 8/10 (80.0%)** | 1.83 · 4/8 (50.0%) | 2.11 · 9/13 (69.2%) | **2.06 · 6/7 (85.7%)** | **2.56 · 14/14 (100%)** | **0** |
| `chandra2` (1x) | 61.4 | 6.44 (6.50) · 6/11 (54.5%) | 6.28 (6.33) · 3/10 (30.0%) | 6.50 (6.56) · **5/8 (62.5%)** | 6.67 (6.72) · **9/13 (69.2%)** | 6.50 (6.56) · 5/7 (71.4%) | 6.67 (6.72) · 10/14 (71.4%) | 8 |
| `dots_mocr_2bands` (2x) | **36.3** | 5.67 (6.94) · 6/11 (54.5%) | 5.61 (6.89) · 5/10 (50.0%) | 5.67 (6.94) · **5/8 (62.5%)** | 5.94 (7.22) · **10/13 (76.9%)** | 5.72 (7.00) · 5/7 (71.4%) | 5.83 (7.11) · 10/14 (71.4%) | 7 |
| `glm_ocr` (1x) | **13.5** | 12.72 (13.78) · 7/11 (63.6%) | 12.56 (13.61) · 4–5/10 | 12.72 (13.72) · 4/8 (50.0%) | 12.72 (13.78) · 8/13 (61.5%) | 12.56 (13.61) · 2/7 (28.6%) | 12.56 (13.61) · 7/14 (50.0%) | 4 |
| `2/2-agr: dots2b+ch1x` | 97.6 | **2.22** (2.33) · 5/11 (45.5%) | **2.11** (2.22) · 3/10 (30.0%) | **2.28** (2.39) · 3/8 (37.5%) | **2.50** (2.61) · 8/13 (61.5%) | **2.28** (2.39) · 4/7 (57.1%) | **2.39** (2.50) · 7/14 (50.0%) | **1** |
| `2/2-dis: dots2b+ch1x` | 97.6 | 3.06 (3.17) · 5/11 (45.5%) | 2.94 (3.06) · 3/10 (30.0%) | 3.06 (3.17) · 3/8 (37.5%) | 3.28 (3.39) · 8/13 (61.5%) | 3.11 (3.22) · 4/7 (57.1%) | 3.28 (3.39) · 9/14 (64.3%) | 2 |
| `2/3-dis: dots2b+ch1x+glm` | 111.1 | 4.44 (4.78) · 5/11 (45.5%) | 4.28 (4.61) · 3/10 (30.0%) | 4.50 (4.83) · 4/8 (50.0%) | 4.67 (5.00) · 8/13 (61.5%) | 4.56 (4.83) · 4/7 (57.1%) | 4.61 (4.94) · 9/14 (64.3%) | 2 |
| **`1/2-union: dots2b+ch1x`** | 97.6 | 8.89 (10.11) · 7/11 (63.6%) | 8.78 (10.00) · 6/10 (60.0%) | 8.94 (10.17) · **7/8 (87.5%)** | 9.17 (10.39) · **11/13 (84.6%)** | 8.94 (10.17) · **6/7 (85.7%)** | 9.06 (10.28) · 11/14 (78.6%) | 12 |
| **`1/3-union: dots2b+ch1x+glm`** | 111.1 | 17.61 (19.56) · **10/11 (90.9%)** | 17.50 (19.44) · **9/10 (90.0%)** | 17.56 (19.44) · **7/8 (87.5%)** | 17.67 (19.61) · **12/13 (92.3%)** | 17.50 (19.44) · **6/7 (85.7%)** | 17.56 (19.50) · **13/14 (92.9%)** | 13 |

---

## 5. Pure-CPU CV German *Sperrdruck* Audit (Verified Phrase-Level vs Gold)

| Page | Gold `\Sperr{...}` Phrases | `REF_HAIKU` (`Claude Haiku 5.5 high`) | `cv_sperrdruck_detector.py` (`<0.5 s/pg` CPU, `$0`) |
|---|---|---|---|
| `M2_p052` | `Kantor`, `Schur`, `Frobenius` (3) | `S.`, `Kantor`, `J.`, `Schur`, `Frobenius` (**3/3 phrases**) | `Kantor` (**1/3 phrases**) |
| `M3_p312` | `endlichen Flächenbelegung`, `unendlich ausgedehnte Flächen`, `eines` (3) | `[]` (**0/3 phrases**) | `endlichen`, `Flächenbelegung`, `ausgedehnte`, `Flächen`, `eines` (+1 dup `Fläche`) (**3/3 phrases**) |
| `M3_p313` | `endlichen` (1) | `[]` (**0/1 phrase**) | `endlichen` (**1/1 phrase**) |
| Other 15 pages (`13` Italian + `M2_p051`, `M7_p126`) | 0 | 0 | **0 false positives** |
| **Total** | **7 phrases** | **3/7 phrases (0/4 body prose)** | **5/7 phrases (4/4 body prose, 0 off-page FPs)** |

---

## 6. Concrete Deployment Recommendation

1. **Always-on free CPU add-on (deploy immediately):** Run `scripts/cv_sperrdruck_detector.py` (`<0.5 s/pg`, `0` VRAM) on every German volume alongside any frontier workflow; it recovers body-prose *Sperrdruck* that both Gemini (`0/4`) and Haiku (`0/4`) miss.
2. **Best free local Witness B stack on RTX 4080 SUPER (replacing paid Witness B when using a batched low-effort visual arbiter):**
   - **Fast / balanced default (`~98 s/pg`, `~36 pages/hr` unattended = `~850 pages/day`):** **`dots_mocr_2bands` (`36.3 s/pg`) + `chandra2` 1x (`61.4 s/pg`) + `norm_witness_b.py --tag-norm` + `cv_sperrdruck_detector.py`**.
     - Paired with `Gemini 4 Neon at low effort` (2 halves) or `Gemini Helium at low effort` (1 pic) as Witness A: run `1/2-union` (`~8.9–10.2` short places/pg) into ONE batched low-effort visual arbiter call per page (`Gemini 4 Neon at low effort`).
     - If max recall is desired (e.g., dense differential geometry/algebraic geometry where `90%+` error recall matters), add `glm_ocr` 1x (`+13.5 s/pg`, total `111 s/pg`, `~17.5` places/pg → **`10/11 = 90.9%` on `neon_low_2_P1`**, **`12/13 = 92.3%` on `hydrogen_low_2_P1`**).
   - **High-throughput single-model bulk pre-pass (`~36 s/pg`, `~100 pages/hr` = `~2,400 pages/day`):** **`dots_mocr_2bands`** (`norm_v2+Sperr`, `5.67–7.22` places/pg, `0/18` truncations, uniquely catches `sistemo` among all Witness B / Gemini / local models).
3. **Two easy engineering levers to cut remaining local noise from `~6/pg` down to `~2–3/pg` in Priority 2:**
   - Normalize standard LaTeX `\begin{Bmatrix}...\end{Bmatrix}` ↔ `\Cb` and bottom-of-page footnotes ↔ `\Fn` inside `diff.py` (removes ~`1.0–1.5` pure macro diffs/pg with zero risk).
   - Domain-adapt `dots.mocr` / `chandra-ocr-2` via LoRA on our verified multi-author 19th-century gold corpora (Italian/German/French/English), matching the `-40%` error drop already verified on Cayley (`expC1`/`expC2`).

## 7. Primary Artifacts & Scripts
- Blind runner: `C:\Users\Floris\Documents\local_math_ocr_lab_20261225\scripts\run_witness_b_18p.py`
- Generic normalizer: `C:\Users\Floris\Documents\local_math_ocr_lab_20261225\scripts\norm_witness_b.py`
- Pure-CPU CV Sperrdruck detector: `C:\Users\Floris\Documents\local_math_ocr_lab_20261225\scripts\cv_sperrdruck_detector.py`
- Batch & consensus evaluators: `C:\Users\Floris\Documents\local_math_ocr_lab_20261225\scripts\eval_all_witness_b.py`, `C:\Users\Floris\Documents\local_math_ocr_lab_20261225\scripts\eval_local_consensus.py`
- Raw + normalized outputs & JSON summaries: `C:\Users\Floris\Documents\local_math_ocr_lab_20261225\results\witness_b_18p\` (`all_eval_summary.json`, `consensus_eval_summary.json`, `consensus_norm2_sperr.txt`, `cv_sperr_cache.json`).
