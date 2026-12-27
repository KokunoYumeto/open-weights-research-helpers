# Local Historical-Math OCR & Verification Lab — Empirical Logbook

**Started:** 2026-12-25 (single-session empirical campaign, `Gemini 4 Neon at extra high effort`)  
**Hardware:** 1× NVIDIA GeForce RTX 4080 SUPER (`16,376 MiB` VRAM, ~`13.0 GiB` usable above Windows desktop baseline), `64 GB` RAM, `28` logical CPU cores.  
**Target testbed:** Arthur Cayley, *Collected Mathematical Papers* (13 volumes + index, ~7,500 printed pages, English 19th-century Cambridge University Press typography — dense determinants, matrices, quantics, primes, low-comma subscripts), plus cross-book audit data from `F:\training_data_ocr_sheets_20261224\` (36 units, 23,409 images).

---

## Core Engineering Question

Can a local system running on a single 16 GB GPU replace most or all frontier API passes (Claude Opus / GPT Pro) on printed historical mathematical transcription and verification — and where is the exact empirical ceiling?

### Established Non-Viable Dead Ends (Verified on Primary Data)

1. **Local 14B coding LLM writing per-book verification scripts (`Qwen/Qwen3-14B` 4-bit NF4, `10.6 GB` VRAM):**
   - Verified in `elf_workshop_20261225/bench/exp5*.json`:
     - Freehand CAS discriminant check (`exp5_head_elf_coder.json`): `0/6` planted canaries caught (`39.7s`).
     - With helper primitives + thinking (`exp5b_head_elf_primitives.json`): crashed with `SyntaxError` on `<think>` tag (`152.2s`).
     - With helper primitives, no thinking (`exp5c_head_elf_primitives_nothink.json`): `parse failed` on every clean test case (`3/3` clean false positives).
   - **Verdict:** Dropped permanently. A local 14B coder cannot replace frontier engineering to invent ad-hoc verification scripts per book.

2. **Single-pass zero-shot full-page OCR replacing a frontier read:**
   - Verified on `bench10` (10 source-checked Cayley Vol. I pages: `[1, 2, 3, 5, 8, 10, 13, 28, 32, 38]`):
     - `tesseract`: `1.08s/pg`, `0 GB` VRAM | `cer_tex = 56.7%`, `word_rec = 92.5%`, `greek_err = 368/368` (prose locator only).
     - `TexOCR-RL` (2.1B): `23.1s/pg`, `4.68 GB` VRAM | `cer_tex = 26.8%`, `cer_prs = 8.5%`, `word_rec = 95.7%`, `greek_err = 101/368`, `prime Δ = 80`, `sub Δ = 58`, `sup Δ = 106`.
     - `dots.mocr` (3B, zero-shot): `39.0s/pg`, `8.12 GB` VRAM | `cer_tex = 28.8%`, `cer_prs = 9.6%`, `word_rec = 95.5%`, `greek_err = 6/368`, `det Δ = 0`, `prime Δ = 12`, `sub Δ = 64`, `sup Δ = 184`.

3. **Zero-shot general VLM (`Qwen3-VL-8B-Instruct` 4-bit NF4) on subtle typographic crops:**
   - Verified in `elf_workshop_20261225/bench/exp4b_vlm_adjudicator.json` (`7.45 GB` VRAM):
     - Inequalities (`40` crops): `75.0%` 4-class accuracy; **`<=` recall = `10.0%`** (`1/10`).
     - Worn commas (`45` crops, balanced `15/15/15`): **`33.3%` accuracy** — total collapse (predicted `COMMA` on `45/45` items).

4. **Off-the-shelf SigLIP 2 cosine similarity for geometric diagram verification:**
   - Verified in `elf_workshop_20261225/bench/exp4a_siglip_diagrams.json` (`2.42 GB` VRAM, `128.1 panels/s`):
     - Wrong-figure detection: `AUC = 1.000`.
     - Missing branch: `AUC = 0.740`.
     - Mirror flip: `AUC = 0.520` (chance); 10° rotation: `AUC = 0.345` (worse than chance; raw pixel IoU scored `0.720 / 0.668`).

---

## Verified Local Model Inventory & Data Assets

### Models Already on Disk (2026-12-25)
| Model | Local Path | Disk Size | Type / Req Transformers | Status |
|---|---|---|---|---|
| `dots-studio/dots.mocr` (3B) | `F:\user\Documents\ag_reader\gemini\hf_models\dots-studio__dots.mocr` | 6.09 GB | `dots_ocr` (`tf 4.57` ok) | Ready |
| `phxember/Uni-MuMER-Qwen3.5-4B` | `F:\user\Documents\ag_reader\gemini\hf_models\phxember__Uni-MuMER-Qwen3.5-4B` | 9.08 GB | `qwen3_5` (`tf >= 5.2`) | Ready (awaiting `.venv_tf5`) |
| `Qwen/Qwen3-VL-8B-Instruct` | `F:\user\Documents\ag_reader\gemini\hf_models\Qwen__Qwen3-VL-8B-Instruct` | 17.54 GB | `qwen3_vl` (`tf 4.57` ok) | Ready |
| `chengyewang/TexOCR-RL` (2.1B) | `F:\user\Documents\ag_reader\gemini\hf_models\chengyewang__TexOCR-RL` | 4.27 GB | `qwen3_vl` (`tf 4.57` ok) | Ready |
| `google/siglip2-so400m-patch16-naflex` | `F:\user\Documents\ag_reader\gemini\hf_models\google__siglip2-so400m-patch16-naflex` | 4.27 GB | `siglip2` (`tf 4.57` ok) | Ready |
| `lightonai/LightOnOCR-2-1B` | `local_math_ocr_lab_20261225/hf_models/lightonai__LightOnOCR-2-1B` | 2.02 GB | `tf >= 5.x` | Downloading |
| `PaddlePaddle/PaddleOCR-VL-1.5` | `local_math_ocr_lab_20261225/hf_models/PaddlePaddle__PaddleOCR-VL-1.5` | 1.93 GB | `tf >= 5.x` | Downloading |
| `zai-org/GLM-OCR` (0.9B) | `local_math_ocr_lab_20261225/hf_models/zai-org__GLM-OCR` | 2.66 GB | `glm_ocr` (`tf >= 5.17`) | Downloading |
| `datalab-to/chandra-ocr-2` (5.3B) | `local_math_ocr_lab_20261225/hf_models/datalab-to__chandra-ocr-2` | 10.61 GB | `qwen3_5` (`tf >= 5.2`) | Downloading |

### Verified Cayley Data Assets
- **Scans (all 13 volumes + index JP2 masters):** `C:\Users\Floris\Documents\Chat Interl Src\Cayley\Cayley_PRO_SOURCE_STAGING_20260629\01_best_source_masters\`
- **Source-checked Cayley Vol. I pages:** `609` files in `F:\ai_transcripts_20261118\files\*Cayley*source_checked*.tex`
- **Verified zero-overlap Vol. I splits (staged in `elf_workshop_20261225/cayley_lab/`):**
  - `bench10` (10 test pages: `[1, 2, 3, 5, 8, 10, 13, 28, 32, 38]`)
  - `val12` (12 val pages: `[17, 35, 61, 74, 96, 129, 153, 196, 309, 395, 449, 525]`)
  - `train120` (120 train pages across `p. 4..553`)
  - Verified overlaps: `bench10 ∩ train120 = ∅`, `bench10 ∩ val12 = ∅`, `train120 ∩ val12 = ∅`.
- **Verified pre-trained micro-CNN baselines (Fork-1 3-fold OOF architecture):**
  - Inequality 4-class CNN (`2.7 MB`): `98.90%` 3-fold page-disjoint OOF (`3,556` crops / `1,257` pages); `96.18%` mean zero-shot leave-one-book-out (`100%` direction accuracy across all 6 books; `LEall` bar class drops to `83.45%`).
  - Worn-comma 3-class CNN (`3.4 MB`, `1.58s` train on `367` crops): `80.38%` OOF (`comma` precision `90.9%`, recall `86.1%`; `speck_none` recall `47.1%`).
  - Gauss digit CNN zero-shot to Cayley: `94.79%` 10-digit accuracy (`95.7%` normal `>24px`, `66.7%` small `<=24px` subscripts, `15.6%` rejected as non-digit due to font shift).

---

## Completed Empirical Findings (2026-12-25)

### 1. Critical Evaluation & Training Bug Discovered and Fixed: Per-File Custom Preamble Macros
- **Finding:** Inspecting the primary `F:\ai_transcripts_20261118\files\*Cayley*source_checked*.tex` files revealed **206 unique per-file custom preamble macros** (`\sd{1}{2}` → `\overline{12}^2`, `\caydet{...}` → `\left|\begin{matrix}...\end{matrix}\right|`, `\xsq{1}{2}` → `\overline{x_1-x_2}^2`, `\frA` → `\mathfrak{A}`, and **conflicting definitions of the same macro name across pages**, e.g. `\dd` = `\dfrac` on some pages, `\frac{d^2}{d#1^2}` on others, `\,d` on others).
- **Impact:** Earlier raw-body comparisons in `elf_workshop_20261225/bench/cayley_ocr_bench10.json` severely inflated `dots.mocr` zero-shot error (`28.8%` TeX CER, `184` sup delta) purely because `gold_tex` had stripped preambles without expanding macros. Training on unexpanded `.tex` would likewise poison fine-tuning with contradictory undefined macros.
- **Fix (`scripts/cayley_canon.py` + `scripts/build_cayley_full_corpus.py`):**
  - Built a per-file brace-balanced LaTeX macro expander and alignment-verified **600/600 single-page source-checked Cayley pages (`0` rejected)** against native-DPI JP2 scans:
    - `v1_train_full.json`: **`566`** Vol. I training pages (strictly disjoint from `bench10` & `val12`)
    - `v1_val12.json`: **`12`** Vol. I validation pages
    - `v1_bench10.json`: **`10`** Vol. I held-out test pages
    - `v2_unseen_test.json`: **`12`** Vol. II unseen-volume test pages (`pp. 1–12`)

### 2. True Macro-Expanded & Math-Spacing-Invariant Zero-Shot Baselines (`bench10`)
Re-scored existing predictions against macro-expanded canonical gold (`18,576` normalized chars):

| Model (Zero-Shot) | Sec/pg | Peak VRAM | Raw TeX CER (old, unexpanded) | Canonical CER (macro-expanded) | True Semantic CER (math-space-inv.) | Word Recall | Greek Err / 368 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tesseract` (CPU) | 1.08s | 0.0 GB | 56.7% | 53.81% | — | 83.57% | 368 / 368 |
| `TexOCR-RL` (2.1B) | 23.1s | 4.68 GB | 26.8% | 19.92% | 18.34% | 88.93% | 101 / 368 |
| `dots.mocr` (3B, ZS) | 39.0s | 8.12 GB | 28.8% | 17.47% | **12.73%** | **95.29%** | **6 / 368** |

- **Actual `dots.mocr` zero-shot error anatomy on Cayley `bench10`:**
  - On `p.001`: **`0/143` Greek errors, `0` vmatrix/frac/overline/prime/sub/sup/eq/plus/minus count deltas**, `100.0%` word recall (`7.90%` sem_cer is mostly running-header/small-caps formatting!).
  - On `p.002` (`36.91%` sem_cer): **Systematic failure on Cayley's 19th-century vinculum `\overline{x_1-x_2}^2`** inside a 6×6 determinant — `dots.mocr` hallucinated `\overline{\overline{\hspace{2cm}}^2}` on a separate matrix row above `x_1-x_2`.
  - On `p.008`, `p.032`: Classic small-glyph resolution slips (`s` → `8`, dropped primes `'` or `'` → `,`), and `\&c.` misread as `\&\&$`.

### 3. Zero-Shot Two-Witness Consensus Baseline (`dots.mocr` ZS vs. `TexOCR-RL` ZS on `bench10`)
- Measured across `6,140` aligned tokens (`2,963` math tokens) via `scripts/expD_consensus_and_native_crops.py`:
  - `dots.mocr` ZS token error: `8.63%` overall / `9.45%` math; `TexOCR-RL` ZS: `17.96%` overall / `21.33%` math.
  - Disagreement flags **`66.8%`** of `dots.mocr`'s math errors (`20.9%` of math tokens flagged).
  - **Silent shared error rate (`A == B != Gold`): `3.14%` (`93/2,963` math tokens)** — dominated by BOTH zero-shot models deleting Cayley's unfamiliar vinculum `\overline{...}^2` on `p.002` and writing `\dots` vs `\vdots` on `p.001`. This establishes the exact baseline to beat once we fine-tune two architecturally distinct models on Cayley.

### 4. High-Precision CAS & Structural Verification Audit (`scripts/expE_cas_precision_filter.py`)
Auditing the earlier `614`-finding raw CAS sweep exposed massive false-positive bugs:
- On the 600 source-checked Vol. I pages, `60/98` warnings were a regex bug failing to strip `@{...}` colspecs, and `22+/98` "non-square determinant" errors were actually Cayley's legitimate rectangular `||2×3||` minor-vanishing notation (`\Vmatrix`).
- Fixing colspec parsing, excluding bordered determinants, restricting symbolic `det` identity checking strictly to **closed same-variable identities** (`free_symbols(LHS) == free_symbols(RHS)`), and adding a near-symmetric `3×3..6×6` matrix slip detector:
  - **600 clean source-checked pages (`484` matrices, `200` 3×3–6×6 matrices, `0.1s`):** Only `8` flags (`jagged_matrix`; `0` symmetric-matrix FPs, `0` colspec FPs, `0` overline FPs).
  - **502 unverified Cayley draft files (`6,119` matrices, `2,581` 3×3–6×6 matrices, `2.1s`):** `159` `jagged_matrix` (mostly genuine missing `&`), `20` `near_symmetric_matrix_slip` (catches real slips like `vol02 L735` swapping `b↔c`, mixed with ~30–50% intentional ordered-pair / skew-perturbed matrices that need visual check), `4` `colspec_overflow`, `2` `corrupted_overline` (`\overline{[12]}` in `vol12`).
  - **Honest CAS ceiling:** Strict closed-variable symbolic `det` identity checks matched **`0`** displays across 600 clean + 502 draft files because 19th-century determinant equations almost always equate to `0`, use ellipses `\ldots`, or relate substituted variables/cofactors defined earlier. **Conclusion:** Deterministic matrix-structure / symmetry checks are a fast (`2s`), low-FP pre-screen, NOT a substitute for visual verification.

### 5. Evaluation of JT's 2026-06-29 `glyphledger_demo.zip` Prototype (Handoff from Session `d144e497`)
- Audited `incoming_jt_glyphledger_20261225/glyphledger_demo/glyphledger_demo.py`, `glyph_ledger.csv` (`1,004` CCs on Eisenstein p. 173, `15` `topology_outlier` = `1.5%`, `2.6%` wide merged multi-char blobs), and `IMG_0498/0499/0501`.
- Empirically benchmarked JT's exact `32×32` Otsu binary + 16-dim complement-EDT Betti curve + PCA(40) features (with supervised 3-fold group-disjoint LogisticRegression giving them their best shot) against our Fork-1 grayscale CNNs:
  - **Inequalities (`3,556` real 19th-c. crops, 4 classes):** JT Betti-16 alone = **`43.31%`**; JT Full (`32×32` bin + Betti + PCA40) = **`94.69%`** (`5.31%` err) vs. Fork-1 grayscale CNN = **`98.90%`** (`1.10%` err — **4.8× fewer errors**).
  - **Gauss Worn Commas (`367` crops, majority class = `76.29%`):** JT Betti-16 alone = **`76.57%`**; JT Full = **`75.48%`** (worse than majority class because Otsu binarization erases faint grayscale comma tails) vs. Fork-1 grayscale CNN = **`80.38%`** (`90.9%` comma precision).
- **Verdict:** Superseded/redundant for the active pipeline. The only transferable idea (conservative certification / abstention gate) is already built into our calibrated OOF CNN thresholds and VLM `ABSTAIN` class.

---

### 6. Full 13-Volume Cayley Triage & Critical Prose-Only Triage Flaw (`scripts/expF_triage_all13.py`)
- Completed stride-4 Tesseract 4-gram triage across **all 13 Cayley volumes (`8,360` JP2 scan pages, `2,011` sampled body pages, `491.5s` on 6 CPU cores, `0 GB` VRAM)** -> `results/cayley_triage_all13/vol01.tsv`..`vol13.tsv` + `SUMMARY_ALL13.json`:
  - Aggregate prose coverage: **`GREEN = 65.2%` (`1,312`), `YELLOW = 18.4%` (`371`), `RED = 16.3%` (`328`)**.
  - Per-volume `RED` (missing/bad prose) ranged from `4.4%` (Vol. V) and `5.3%` (Vol. I) up to `32.2%` (Vol. III), `25.8%` (Vol. IX), `24.2%` (Vol. VI), `23.2%` (Vol. XII), `19.4%` (Vols. II & XIII).
- **CRITICAL NEGATIVE FINDING — Prose-only triage CANNOT certify formula quality:**
  - Calibrating directly against Claude §7's spot-checks proved a dangerous blind spot: **Vol. XIII p. 177** scored **`r4 = 77.0%` (`GREEN`)** because the draft copied valid English prose from IA OCR (`by what precedes, it appears that the curve S...`), **while its LaTeX formulas on that exact same page were hallucinated nonsense** (`\phi(x,y) = -2x\phi(x,y)`, `\phi = j(z+\bar{z})`, `\tan\frac{1}{2}u - \tan^{-1}\alpha + ...`)!
  - Similarly, **Vol. II p. 113** (Abelian integral paper on scan) was completely misaligned/substituted with a different paper (group theory `1, \alpha, \beta, \gamma...`) in `cayley_vol02_pages_105_156.tex`.
  - **Operational rule:** Fast CPU prose triage is useful ONLY to immediately flag missing chapters (`RED = 16.3%`) for fresh transcription; **no formula-bearing `GREEN` draft page can be trusted without a math-reading visual witness (`dots.mocr` / `chandra-ocr-2` / fast math OCR) checking its formulas directly against the scan.**

---

### 7. Experiment A — Fine-Tuned Local Crop Adjudicator (`Qwen3-VL-8B-Instruct` 4-Bit NF4 QLoRA, `scripts/expA_train_crop_adjudicator.py`)
- **Dataset audit:** `1,050` train / `109` held-out test (`105` unique test image hashes; `0` train/test image hash overlap; `0` Gauss comma-key overlap). Includes `ineq` (`<, >, <=, >=`), Gauss `comma` (`COMMA, PERIOD, SPECK`), and `ABSTAIN` (unreadable/corrupted crops).
- **Training:** 4-bit NF4 QLoRA (`r=16, alpha=32`, ViT+LLM projections, `46.7M` trainable params = `0.53%`), `10.32 GB` peak VRAM alloc on RTX 4080 SUPER, `~10.3 min/epoch` (`35.8 min` total for 3 epochs + 4 evals). Best checkpoint at Epoch 2 (`runs/qwen3vl8b_crop_adjudicator_qlora/best_adapter`).

| Metric (`109` held-out test crops) | Zero-Shot `Qwen3-VL-8B` | QLoRA Ep 1 (12m) | **QLoRA Ep 2 (Best, 22m)** | QLoRA Ep 3 (32m) |
|---|---:|---:|---:|---:|
| **Overall Accuracy** | 45.87% (50/109) | 92.66% (101/109) | **93.58% (102/109)** | 92.66% (101/109) |
| **Inequalities (`40`, 4-cls)** | 72.5% (`<=` = **0%**) | 97.5% (39/40) | **97.5% (39/40; `<, <=, >` = 100%)** | 97.5% |
| **Worn Commas (`49`, 3-cls)** | 34.7% (all COMMA) | 85.7% (42/49) | **87.8% (43/49; `PERIOD` = 100% P/R)** | 85.7% |
| **`ABSTAIN` Recall (`20`) / FP** | 20.0% (4/20) / 0 FP | 100.0% / 0 FP | **100.0% (20/20) / 0 FP** | 100.0% / 0 FP |
| **Speed** | 0.254 s/crop | 0.432 s/crop | **0.393 s/crop (~2.5 crops/s)** | 0.383 s/crop |

- **Selective accuracy & honest caveats:**
  - At `p >= 0.98`, selective accuracy on valid crops reaches **`95.24%` at `94.4%` coverage** (`0/20` abstain leaks).
  - **Beat Fork 1's dedicated worn-comma CNN (`87.8%` vs. `80.38%`)** while simultaneously matching the inequality CNN (`97.5%` vs. `98.9%`) in a single unified local model!
  - **Caveat 1 (Overconfidence on hard `SPECK` vs `COMMA`):** 5 of 6 unique errors are `SPECK ↔ COMMA` (`SPECK` recall = `68.8%`), and 4 of 6 errors had raw `top1_prob > 0.97`. **Single-model QLoRA softmax is overconfident** — high-reliability production gating needs **CNN + QLoRA VLM disagreement** (or temperature scaling), not raw VLM softmax alone.
  - **Caveat 2 (Synthetic `ABSTAIN`):** `100%` `ABSTAIN` recall was measured on the staged unreadable/blank/occluded crops (`gray_std` range `3.8..116.1`); real borderline ink ambiguities still benefit from 2-model disagreement gating.

---

### 8. Experiment E — Self-Bootstrapping 3-Fold OOF Glyph CNN on Cayley (`scripts/expE_cayley_oof_glyph_cnn.py`)
- Harvested **`24,305` native-DPI (`2242×3016`) glyph crops** across `60` Cayley Vol. I pages (`14.3s` CPU via `tesseract makebox`, 23 classes: `0-9`, `+ - = ( )`, `a b c d e x y z`), planted **`200` subtle confusion typos** (`2↔3, 1↔7, 5↔6, 0↔8, +↔-, c↔e, a↔e, x↔y`, `0.82%` noise), and trained a 3-fold page-disjoint Fork-1 CNN (`277K` params) purely on the noisy labels (`23.0s` total on RTX 4080 SUPER).
- **Results (honest comparison vs. Fork 1 on Gauss tables):**
  - Unseen-page OOF agreement with Tesseract boxes: **`86.91%`** (23 classes), **`71.68%`** (digits `0–9`).
  - Planted-typo catch curve:
    - `p >= 0.85`: **`156/200` (`78.0%` detect, `77.0%` exact fix)** | `6.37` other flags/page (`382`)
    - `p >= 0.90`: **`145/200` (`72.5%` detect, `71.5%` exact fix)** | `4.40` other flags/page (`264`)
    - `p >= 0.95`: **`103/200` (`51.5%` detect, `51.0%` exact fix)** | `1.57` other flags/page (`94`)
- **Key Negative/Boundary Finding:** Why did Fork 1 hit **`99.6%`** on Gauss tables while Cayley makebox OOF only hit **`86.9%` (`71.7%` digits)**? Because Fork 1 harvested `648,884` cleanly separated digits from **fixed-column numeric tables** whose weak labels were `99.9%+` accurate. On general mixed algebraic prose (Cayley), `tesseract makebox` itself produces ~10–15% mis-segmented/mislabeled math boxes, poisoning both training and false-flag rate. **Takeaway:** Self-bootstrapping 3-fold OOF micro-CNNs shine specifically on **structured tabular/isolated-symbol classes** (tables, inequalities, worn commas); for arbitrary inline/display algebra crops, a **fine-tuned crop VLM (Exp A)** avoids character-box segmentation fragility entirely.

---

### 9. Experiment B — Zero-Shot Local OCR Bake-Off on Cayley Vol. I (`bench10`) & Unseen Vol. II (`v2_unseen_test`)
Scored all downloaded 16 GB-compatible local OCR VLMs with our macro-expanded, math-spacing-invariant canonical evaluator (`scripts/expB_bench_tf5_models.py`, `use_kernels=False` required on Windows `transformers 5.27.1` to prevent missing `triton` crash):

| Model (Zero-Shot) | Backbone | Peak VRAM (Alloc / Res) | Speed | Vol. I `bench10` `sem_cer` | Vol. I Greek Err | Unseen Vol. II `sem_cer` | Unseen Vol. II Greek Err |
|---|---|---:|---:|---:|---:|---:|---:|
| **`chandra-ocr-2` (5.3B)** | Qwen3.5 hybrid | `10.1 / 11.0 GB` | `65–68 s/pg` | **11.19%** | **6 / 362 (98.3%)** | **7.44%** | **45 / 487 (90.8%)** |
| **`LightOnOCR-3-4B` (4.5B, Apache 2.0)** | Qwen3.5 hybrid | `9.9 / 18.2 GB` *(RAM spill!)* | `544–621 s/pg` *(spilled!)* | **10.31%** | 12 / 362 (96.7%) | 10.43% | 110 / 487 |
| **`dots.mocr` (3B, MIT)** | DotsOCR (Qwen2.5+NaViT) | `7.0 / 8.1 GB` | `39.0 s/pg` | 12.73% | **6 / 368 (98.4%)** | *(in Exp C1)* | — |
| **`GLM-OCR` (0.9B, MIT)** | CogViT+GLM | `3.3 / 3.7 GB` | **`13.5 s/pg`** | 16.38% | 17 / 362 | 21.80% *(10.7% ex-1 loop)* | 438 *(1 loop p.007)* |
| **`GLM-OCR` native-DPI blocks (0.9B)** | CogViT+GLM | `3.3 / 4.5 GB` | **`15.8 s/pg`** | 18.34% | **4 / 362 (98.9%)** | — | — |
| **`LightOnOCR-2-1B` (1B, Apache 2.0)** | Mistral3/Pixtral | `3.2 / 3.3 GB` | `28.8 s/pg` | 33.70% *(11.7% ex-p.038 loop)* | 17 / 362 | 24.57% | 54 / 487 |
| **`TexOCR-RL` (2.1B)** | Qwen3-VL | `4.6 / 4.7 GB` | `23.1 s/pg` | 18.34% | 101 / 368 | — | — |

- **Key Empirical Findings from Exp B:**
  1. **`chandra-ocr-2` (5.3B) is the clear zero-shot leader on 16 GB VRAM:** `7.44%` semantic CER on completely unseen Cayley Vol. II (`4.00%`–`5.33%` on half of Vol. II pages, `0` loops, `11.0 GB` reserved VRAM) and the ONLY model to get Cayley's 1841 6×6 vinculum determinant `\overline{x_1-x_2}^2` structurally right zero-shot (`0` overline/vmatrix/sup deltas on `p.002`).
  2. **VRAM spill trap on `LightOnOCR-3-4B`:** Despite strong accuracy (`10.31%` Vol. I, `4.44%` on `p.028`, `0` eq / `1` frac delta), its default image resolution reserved `18.19 GB` VRAM, spilling to Windows shared RAM and degrading speed 9× (`620s/pg` vs. `67s/pg`). Needs lower `max_pixels` or 4-bit quantization to run at full speed on 16 GB.
  3. **Native-DPI block slicing verified on `GLM-OCR` (0.9B):** Slicing full pages into 90 native-DPI blocks cut Greek errors from `17/362` → **`4/362` (`98.9%`)** and halved `p.002` CER (`51.4%` → `26.6%`) at `15.8s/pg` (`3.3 GB` VRAM).
  4. **Architectural diversity directly drives 2-witness error capture (measured on `bench10`, `2,975` math tokens):**
     - Same backbone (`chandra2` vs. `lighton3`, both Qwen3.5): silent shared math error = **`2.35%`** (`70` tokens), flags `67.9%` of Chandra's math errors.
     - Different backbones (`chandra2` vs. `dots.mocr`): silent shared math error = **`1.51%`** (`45` tokens), flags **`79.4%`** of Chandra's math errors.
     - Different backbones (`lighton3` vs. `GLM-OCR` 0.9B, `13.5s/pg`): silent shared math error = **`1.41%`** (`42` tokens), flags **`81.5%`** of math errors.
     - Different backbones (`dots.mocr` vs. `GLM-OCR` 0.9B): silent shared math error = **`1.41%`** (`42` tokens), flags **`81.7%`** of `dots.mocr`'s math errors.

---

### 10. Experiment C1 — Fine-Tuning `dots.mocr` (3B BF16 ViT+LLM LoRA) on 250 Macro-Expanded Cayley Vol. I Pages (`runs/expC1_dots_cayley_lora/`)
- **Training:** `250` alignment-verified, macro-expanded Vol. I pages (`v1_train_full.json`, zero overlap with `bench10`, `val12`, or `v2_unseen`), `3` epochs, `r=32, alpha=64` (`44.35M` trainable = `1.44%`, top-8 ViT + LLM, differential ViT LR `0.35×`), `11.97 GB` peak VRAM, **`0` OOMs**, `44.1 min` training (`val_loss`: `0.2803 → 0.1130 → 0.1044 [best Ep 2] → 0.1064`).
- **Results on COMPLETELY UNSEEN Cayley Vol. II (`12` pages, `v2_unseen_test`, `0` Vol. II training pages!):**
  - **`sem_cer = 7.25%`** (beat zero-shot `chandra-ocr-2` `7.44%`, `LightOnOCR-3-4B` `10.43%`, `GLM-OCR` `21.80%`!)
  - **Word recall = `98.52%`** (`0` repetition loops across all 12 pages!)
  - **Math-token error rate = `2.77%`** (`97.23%` math-token accuracy across `2,707` math tokens!), `46/487` Greek errors (only `3/128` on densest Greek page `v02_p004` vs. `15/128` Chandra ZS, `44/128` LightOn3!).
  - **Speed:** **`37.38 s/pg`** (`~1.7×` faster than `chandra-ocr-2`).
- **Results on Held-Out Vol. I (`v1_bench10`, `10` pages):**
  - **`v01_p028` (1843 low-prime subscript `Ax_1, Ay_1, Az_1`):** dropped from `9.59%` ZS → **`2.11%`** (`0/12` Greek) — **learned Cayley's 1843 Cambridge low-prime subscript convention verbatim!**
  - **`v01_p002` (6×6 vinculum determinant):** `36.91%` ZS → **`21.75%`** (`100%` word recall).
  - **`v01_p005/010/013/032/038`:** `4.86% / 6.99% / 5.95% / 5.93% / 13.41%` (mean across the 9 non-looping pages = **`9.96%`**, down from `13.27%` ZS).
  - **Honest failure mode:** `v01_p001` hit a greedy repetition loop at the end of the page (`2048` tok, `sem_cer = 120.58%`, inflating the 10-page mean to `22.29%`) — trivially detectable via `tok == max_new_tokens` or 2nd-witness mismatch.
- **Cross-Architecture 2-Witness Consensus on UNSEEN Vol. II (`dots.mocr` Cayley LoRA + `chandra-ocr-2` Zero-Shot, `2,707` math tokens):**
  - **Both agree & right:** **`93.02%`** | **Disagreement flag volume:** only **`6.06%`** of math tokens!
  - **Raw silent shared math-token error rate:** **`0.92%` (`25/2,707` tokens across 12 pages)** — and ~half of those 25 are harmless LaTeX syntax equivalents (`\hbox` vs `\text`, `\sum` vs `\Sigma`, `\begin{gathered}`), leaving **~0.4–0.5% genuine mathematical silent shared errors** (real edge case observed: `v02_p006` `\nabla` vs `\Delta`).

---

### 11. Experiment C2 — Fine-Tuning `chandra-ocr-2` (5.3B BF16 ViT+LLM/DeltaNet LoRA) on 200 Macro-Expanded Cayley Vol. I Pages (`runs/expC2_chandra2_cayley_lora/`)
- **Training:** `200` alignment-verified, macro-expanded Vol. I pages, `3` epochs, `r=32, alpha=64` (`69.60M` trainable = `1.51%`, top-8 ViT + LLM/Gated DeltaNet, `use_kernels=False`, `target_only_loss`), `16.06 GB` peak alloc, **`0` OOMs**, `74.3 min` training (`val_loss`: `0.2466 → 0.0909 → 0.0841 [best Ep 2] → 0.0901`).
- **Results on COMPLETELY UNSEEN Cayley Vol. II (`12` pages, `v2_unseen_test`, `0` Vol. II training pages!):**
  - **`sem_cer = 6.40%`** (new single-model record — beat its own zero-shot `7.44%` and `dots.mocr` Cayley LoRA `7.25%`! Individual pages: `v02_p006 = 3.56%`, `v02_p011 = 3.56%`, `v02_p009 = 4.15%`, `v02_p007 = 5.00%`, `v02_p010 = 5.16%`, **`0` loops across all 12 pages**).
  - **Word recall = `97.85%`**, **speed = `59.62 s/pg`**.
  - **Honest error breakdown:** `v02_p012` accounted for `77/116` Greek errors purely from systematic case swap `\psi` → `\Psi` (it got `36/36 \mu`, `21/21 \pi`, `8/8 \Gamma`, `5/5 \epsilon` exact — immediately caught by 2-witness disagreement with `dots.mocr` LoRA!). On `v1_bench10`, `v01_p038` hit one greedy repetition loop (`2048` tok, `236.4%`, inflating 10-page mean to `31.38%`; non-looping 9 pages = `12.14%`).

### 12. Experiment D (Part 1) — Fine-Tuned Cross-Architecture 2-Witness Consensus (`dots.mocr` Cayley LoRA vs. `chandra-ocr-2` Cayley LoRA)
Measured on **completely unseen Cayley Vol. II** (`12` pages, `7,002` tokens, `2,707` math tokens) and **held-out Vol. I `bench10`** (`10` pages, `2,975` math tokens) in `results/expD_finetuned_2witness_consensus.json`:

| Split & Pair | Model A Math Err | Model B Math Err | Both Agree & Right | Disagreement Flag Vol. | Raw Silent Shared Math Err | True Semantic Silent Shared Math Err* |
|---|---:|---:|---:|---:|---:|---:|
| **Vol. I `bench10`:** Zero-Shot `dots` vs `TexOCR-RL` | 9.45% | 21.33% | 75.94% | 20.92% | 3.14% (`93`) | ~2.6% |
| **Vol. I `bench10`:** Fine-Tuned `dots` LoRA vs `chandra2` LoRA | 8.40% | 17.51% *(1 loop)* | 76.30% | 22.45% | **1.24% (`37`)** | **~0.8%** |
| **Unseen Vol. II (`12` pgs):** Fine-Tuned `dots` LoRA vs `chandra2` LoRA | **2.77%** | **4.77%** | **93.83%** | **5.10%** | **1.07% (`29`)** | **0.52% (`14/2,707`, ~1.1 tok/pg!)** |

*\*Subtracting verified syntax equivalents in the 29 raw silent Vol. II mismatches (`7× \hbox` vs `\text`, `3× \sum` vs `\Sigma`, `2× \begin{gathered}`, `2× (-)^{j-j'}` vs `(-1)^{j-j'}`, `1× \square` vs `\Box`), only **14 genuine mathematical tokens across all 12 unseen Vol. II pages (`0.52%`)** escaped 2-witness flagging — dominated by italic `a` vs Greek `\alpha` (`8/14`) and `1× \nabla` vs `\Delta`.*

---

### 13. Experiment D (Part 2) — Native-DPI Block-Sliced OCR Ablation (`dots.mocr` Cayley LoRA, `results/expD_native_blocks_dots_lora/`)
- Tested slicing `2242×3016` scans into 90 horizontal native-DPI ink blocks with the full-page-trained `dots.mocr` Cayley LoRA (`55.05s/pg`, `7.56 GB` VRAM):
  - **Where it helped:** Cured `v01_p001`'s full-page repetition loop (`120.6%` → `17.01%`, `168/143` → `4/143` Greek err) and improved `v01_p008` (`14.21%` → `9.76%`, `0/30` Greek).
  - **Where it hurt:** Out-of-distribution tiny single-line strips (`40–95px` tall) degraded non-looping pages (`v01_p028` `2.11%` → `12.89%`, `v01_p005` `4.86%` → `8.48%`) and triggered a strip loop on `v01_p038` (`396.6%`).
  - **Contrast with region-trained `GLM-OCR`:** `GLM-OCR` (pre-trained on regions) benefited cleanly from block slicing (`17/362` → `4/362` Greek).
  - **Engineering rule:** Run full-page-trained LoRAs (`dots.mocr`, `chandra-ocr-2`) at full-page `1536px` by default; trigger block slicing ONLY on loop-detected pages (`tok == max_new_tokens`) or train a dedicated crop-level adapter (as proven in Exp A).

### 14. Experiment D (Part 3) — Live End-to-End Audit on Unseen Cayley Vol. XIII p. 177 (`results/expD_real_bad_pages/`)
- **Test case:** Cayley Vol. XIII p. 177 (*On Orthomorphosis*, printed 1897 — **100% unseen volume, 56 years after Vol. I**). Existing draft (`792bb998a6d42a36__cayley_vol13_pages_151_200.tex`) fooled prose triage (`77.0% GREEN`) while containing completely hallucinated formulas (`\phi(x,y) = -2x\phi(x,y)`, `\phi = j(z+\bar{z})`, garbled `\tan`).
- **Local 2-witness output (`dots.mocr` Cayley LoRA `37.8s` + `chandra-ocr-2` Cayley LoRA `61.0s`, \$0.00 API cost):**
  - Token agreement between the two fine-tuned local models: **`96.64%`**.
  - Verified directly against the native scan (`vol13_p177.png`): **`dots.mocr` Cayley LoRA transcribed every single equation on the page with ZERO transcription errors.**
  - **Single mathematical disagreement across the entire page:** `dots.mocr` read `\tan(\tfrac{1}{2}u - \tfrac{1}{2}\pi) = \alpha` (faithful to Cayley's actual **1897 Cambridge print misprint** on the scan!), whereas `chandra-ocr-2` auto-corrected it to `\tan(\tfrac{1}{2}u - \tfrac{1}{4}\pi) = \alpha`. The 2-witness diff automatically isolated that exact 1-digit print misprint as the ONLY mathematical discrepancy on the page!
  - **Minor training-data hygiene bug noticed:** Both adapters emitted a stray `\fontsize{5.15}{5.75}\selectfont` / `\fontsize{6.15}{6.85}\selectfont` header line inherited from a subset of Vol. I training files — strip `\fontsize{...}{...}\selectfont` in `cayley_canon.py` before any future retraining.
  - *(Note on `vol01_p185`: provenance check showed `p. 185` was inside the 200/250 Vol. I training split, so it is NOT counted as an unseen test page; even there, 2-witness flagged `\varepsilon` vs `\delta` differences.)*

---

## Final Engineering Verdict: What Actually Works Locally on 16 GB VRAM vs. Hard Ceilings

### Proven Viable Locally (RTX 4080 SUPER 16 GB + 64 GB RAM)
1. **Local fine-tuned 2-witness transcription (`dots.mocr` 3B BF16 LoRA + `chandra-ocr-2` 5.3B BF16 LoRA):**
   - Training cost: ~2 hours once on `200–250` macro-expanded source-checked pages (`0` OOMs).
   - Unseen-volume accuracy (Cayley Vol. II `12` pages): `chandra-ocr-2` LoRA = **`6.40%` semantic CER** (`0` loops, `59.6s/pg`), `dots.mocr` LoRA = **`7.25%` semantic CER** (`0` loops, `37.4s/pg`, `97.23%` math-token accuracy).
   - Combined 2-witness throughput: **`~97 s/pg`** (`~37 pages/hour`, or ~8 days unattended for all 7,000 Cayley pages at **\$0 API cost**; or add `GLM-OCR` 0.9B at `13.5s/pg` as a ultra-fast formula-hallucination triage pre-pass — 7,000 pages in ~26 hours!).
   - Combined 2-witness error isolation on unseen Vol. II: **`93.83%` of math tokens agreed & right**, only **`5.10%` flagged as disagreements**, and **`0.52%` true mathematical silent shared errors** (`14/2,707` tokens, ~1.1/pg — mostly italic `a` vs Greek `\alpha`).
2. **Fine-tuned local crop adjudicator (`Qwen3-VL-8B-Instruct` 4-bit QLoRA, `10.3 GB` VRAM, `0.39s/crop`):**
   - Jumps from `45.87%` zero-shot → **`93.58%`** overall (`97.5%` inequalities, **`87.8%` Gauss worn commas beating Fork 1's dedicated CNN `80.4%`**, `100%` synthetic `ABSTAIN` recall).
   - **Next high-ROI training step (not yet trained):** Expand this QLoRA adjudicator with real **2-witness math disagreement crops** (e.g., `a` vs `\alpha`, `\psi` vs `\Psi`, `\nabla` vs `\Delta`, `'` vs `_1`, `2` vs `4`) mined from our 600 verified Cayley pages + `F:\training_data_ocr_sheets_20261224\` (`23,409` crops).
3. **Structured-symbol 3-fold OOF micro-CNNs & structural matrix checks:**
   - Dedicated 3-fold CNNs stay unbeatable (`98.90%` OOF, `2.7 MB`, milliseconds) for **cleanly isolated structured classes** (inequalities, fixed-column numeric tables).
   - High-precision matrix-structure / near-symmetry checks (`2.1s` across all 13 Cayley volumes) cleanly catch missing `&` (`159` jagged matrices), corrupted overlines, and symmetric-matrix slips (`20` candidates) with near-zero FPs (`8/600` clean pages).

### Hard Ceilings / Proven Non-Viable Dead Ends (Do Not Re-Try)
1. **Local 14B coding LLM writing per-book scripts (`Qwen3-14B`):** Failed completely (`0/6` canaries freehand, syntax errors, `3/3` clean FPs with primitives). Not a viable path.
2. **Prose-only (`tesseract`) draft certification:** Useful ONLY for finding missing chapters (`RED = 16.3%`). Passes formula-hallucinated pages like Vol. XIII p. 177 as `77% GREEN`.
3. **Tesseract `makebox` as weak-label teacher for general algebraic OOF CNNs:** `10–15%` box/label noise caps OOF accuracy at `86.9%` (`71.7%` digits) vs. `99.6%` on Gauss's clean tabular columns.
4. **Closed-variable symbolic CAS as general formula verification:** Matched `0` displays under strict false-positive guards because 19th-c. equations rely on prior substitutions, `= 0`, and `\ldots`.
5. **JT `glyphledger_demo.zip` binary complement-EDT Betti features:** Empirically worse than Fork-1 grayscale CNNs (`94.69%` vs. `98.90%` inequalities; `75.48%` vs. `80.38%` worn commas).
6. **Residual frontier/human layer that remains irreducible for publication-grade critical editions:**
   - The **~5% disagreement crops** (until a math-disagreement crop adjudicator QLoRA resolves ~85–90% of them locally, leaving ~0.5–1% for frontier/human).
   - **Genuine `~0.5%` silent shared confusions** (primarily italic `a` ↔ `\alpha` in 19th-c. print and `\nabla` ↔ `\Delta`) and **editorial bracketing decisions** on author print misprints (like Vol. XIII p. 177's `\tfrac{1}{2}\pi` vs `\tfrac{1}{4}\pi`).
   - **Bottom-line economics:** Instead of paying frontier models to read 7,000 full Cayley pages from scratch (~`\$210+` reading + second pass), local fine-tuned 2-witness (`dots.mocr` + `chandra-ocr-2`) + crop adjudication can handle the **full transcription and ~95%+ of verification locally at \$0**, shrinking frontier/human review to targeted small disagreement crops (~`10×–20×` reduction in frontier tokens/cost) — while honestly keeping a small residual `~0.5%` shared-blind-spot risk unless a targeted italic-`a`/Greek detector or fast spot-check is added.

---

## Saved Reusable Artifacts (`C:\Users\Floris\Documents\local_math_ocr_lab_20261225\`)
- **Logbook:** `LOGBOOK.md`
- **Environments:** `.venv_tf5` (`transformers 5.27.1`, `peft 0.22.0`, `hf-xet`, `kernels 0.19.3`, reusing local PyTorch `2.12.0+cu126`) + untouched `ocr_consolidate` (`transformers 4.57.6`)
- **Verified Macro-Expanded Corpus (`600` pages, `0` rejected):** `data/cayley_full_canon/` (`v1_train_full.json` `566`, `v1_val12.json` `12`, `v1_bench10.json` `10`, `v2_unseen_test.json` `12`)
- **Trained Local Adapters & Weights:**
  - `runs/qwen3vl8b_crop_adjudicator_qlora/best_adapter/` (`Qwen3-VL-8B` 4-bit QLoRA crop adjudicator, `93.58%` held-out)
  - `runs/expC1_dots_cayley_lora/best/` (`dots.mocr` 3B BF16 ViT+LLM LoRA, `7.25%` unseen Vol. II `sem_cer`, `37.4s/pg`)
  - `runs/expC2_chandra2_cayley_lora/best/` (`chandra-ocr-2` 5.3B BF16 ViT+LLM/DeltaNet LoRA, `6.40%` unseen Vol. II `sem_cer`, `59.6s/pg`)
  - `runs/expE_cayley_oof_cnn/cayley_glyph_fold{0,1,2}.pt` (3-fold Cayley glyph CNN)
- **Empirical Results & Repeatable Outputs:**
  - `results/cayley_triage_all13/{vol01..vol13.tsv, SUMMARY_ALL13.json}` (all 13 Cayley volumes triaged)
  - `results/expA_crop_adjudicator_qlora.json`
  - `results/expB_zeroshot/expB_summary.json` (zero-shot bake-off across 6 models)
  - `results/expD_finetuned_2witness_consensus.json` & `results/expD_real_bad_pages/` (Vol. XIII p. 177 live audit)
  - `results/expE_cas_high_precision.json` & `results/expE_cayley_oof_cnn.json`


---

## Experiment G: Local Witness B 18-Page Benchmark (`HANDOFF_LOCAL_WITNESS_B.md`, Deliverable #1, 2026-12-25)

**Goal:** Test all free open-weight local GPU OCR/VLM models on disk + a pure-CPU CV German *Sperrdruck* (`\Sperr{...}`) detector as a zero-dollar Witness B comparator paired against ONE Low-effort frontier Witness A (`neon_low_2_P1`, `neon_low_1_P1`, `helium_low_1_P1`, `hydrogen_low_2_P1`, `carbon_low_2`, `claude_opus_low_1`) on the 18-page scan-verified benchmark (`C:\Users\Floris\Documents_bulk\gemini_transcription_pilot_20261225\`), strictly blind to `gold/` and `reads/` during inference and normalization design.

### Verified Artifacts & Report
- **Full report:** `results/local_witness_b_18p_report.md`
- **Scripts:** `scripts/run_witness_b_18p.py`, `scripts/norm_witness_b.py`, `scripts/cv_sperrdruck_detector.py`, `scripts/eval_all_witness_b.py`, `scripts/eval_local_consensus.py`
- **Outputs & JSON logs:** `results/witness_b_18p/` (`all_eval_summary.json`, `consensus_eval_summary.json`, `consensus_norm2_sperr.txt`, `cv_sperr_cache.json`)

### Key Verified Findings
1. **Honest ceiling (single zero-shot local model vs paid `Claude Haiku 5.5 at high effort`, 2-halves):**
   - `REF_HAIKU` sits at `1.83–2.56` places/pg (`0` on `B2_p004`), catching `9/11 (81.8%)` on `neon_low_2_P1`, `8/10` on `neon_low_1_P1`, `4/8` on `helium_low_1_P1`, `9/13` on `hydrogen_low_2_P1`, `6/7` on `carbon_low_2`, `14/14` on `claude_opus_low_1`, `4/6` shared-miss categories.
   - Single zero-shot local models sit at `8.94–24.89` places/pg **raw**, dropping to **`5.61–6.61` places/pg** after strictly generic standard-LaTeX normalization (`norm_v2`: `$$`/`$`→`\[`/`\(`, Unicode→LaTeX, left/right equation tags `(N)`→`\tag{N}`, soft line-break dehyphenation, optional auto-detected Italian trig `--ita-trig`) — still `~2.5–3×` Haiku's arbiter workload.
   - All 11 zero-shot local GPU runs missed `B2_p446: \cos^3 a`, `M2_p051: Nnll`, and `B2_p232: b_{lk}`.
   - **Failure / truncation exceptions:** `PaddleOCR-VL-1.5` ran `70.4 s/pg` on pages 1–3 (`12.94 GB` peak VRAM) and stalled >10 min on `M2_p051` (aborted); `chandra2_2bands` truncated band 2 on `M7_p126` (`313/542` tokens); `glm_ocr_blocks` repeated a block on `B2_p485` (`804/589` tokens). All other 9 runs (`chandra2` 1x, `dots_mocr` 1x, `dots_mocr_2bands`, `glm_ocr` 1x, `lighton2`, `lighton3_cap`, `lighton3_4bit`, `texocr_rl`, `qwen3_vl_8b_4bit`) had **0/18** truncations/bloat.
2. **Pure-CPU CV German *Sperrdruck* (`\Sperr{...}`) detector (`<0.5 s/pg`, `0` VRAM, `$0`):**
   - Calibrated 100% outside the benchmark (Weierstrass `p111`/`p115`, Crelle 129, Minkowski, Fricke, Enriques; uses `deu` + `Fraktur` tessdata in `F:\editions_scans\tessdata\`).
   - Verified phrase-level vs `gold`: **`5/7` gold phrases (`71.4%`)**, including **`4/4 (100%)`** of body-prose phrases (`M3_p312`: `endlichen Flächenbelegung`, `unendlich ausgedehnte Flächen`, `eines`; `M3_p313`: `endlichen`) missed by BOTH `REF_HAIKU` (`0/4`) and frontier Gemini (`0/4`), plus `1/3` on `M2_p052` (`Kantor`), with `0` false positives across all other 15 pages (`13` Italian + `M2_p051`, `M7_p126`) and `1` partial duplicate (`Fläche`) on `M3_p312`.
3. **Top single local models & native-DPI 2-band win:**
   - **`dots_mocr_2bands`** (`36.3 s/pg`, `8.54 GB` VRAM, `0/18` truncations): `10.72` raw → `6.89` (`norm_v2`) → **`5.61/pg`** (`norm_v2+ita+Sperr`) vs gold; **uniquely caught `B2_p044: sistemo` among all Witness B / Gemini / local models** (beating `REF_HAIKU` and all four Gemini models; `Claude Opus 5.6 at low effort` as Witness A also preserved `sistemo`); beats `REF_HAIKU` on `helium_low_1_P1` (`5/8` vs `4/8`) and `hydrogen_low_2_P1` (`10/13` vs `9/13`); `+28.5%` recall gain over 1x `dots_mocr` on `claude_opus_low_1` (`10/14` vs `6/14`).
   - **`chandra2` (1x)** (`61.4 s/pg`, `11.04 GB` VRAM, `0/18` truncations): `10.50` raw → **`6.44/pg`** (`norm_v2`, native Italian `sen`/`senh` without `--ita-trig`); catches `iudichiamo`, `missing du`, `3x \sum'`, `dv`; beats `REF_HAIKU` on `helium_low_1_P1` (`5/8` vs `4/8`).
   - **`glm_ocr` (1x)** (`13.5 s/pg`, `4.69 GB` VRAM): highest single-model Witness-A trap recall (**`9/11`** vs Haiku `7/11`), lowest `B2_p004` diffs (`4`, only `1` real error), noisier overall (`12.67–13.78/pg`).
   - **`LightOnOCR-3-4B` VRAM fix verified:** capping `max_side=1280` (BF16) eliminated the Cayley RAM spill (`11.04 GB`, `36.8 s/pg`, 17× faster), and NF4 at `1536px` (`11.11 GB`, `50.7 s/pg`) improved accuracy (`14.50` vs `16.44/pg`), though both still trail `dots_mocr_2bands`, `chandra2`, and `lighton2`.
4. **Free Multi-Architecture Ensembles (`dots_mocr_2bands + chandra2 [+ glm_ocr]` + CV `\Sperr`):**
   - **Low-workload `2/2-agr` (`dots2b+ch1x`, `97.6 s/pg`):** matches Haiku workload (`2.11–2.61/pg`, `p004=1`), but loses rare single-model typo catches (`5/11` on `neon_low_2_P1`, `8/13` on `hydrogen_low_2_P1`).
   - **High-recall `1/2-union` (`dots2b+ch1x`, `97.6 s/pg`, `~8.9–10.4` places/pg):** beats Haiku on `helium_low_1_P1` (`7/8 = 87.5%` vs `4/8`) and `hydrogen_low_2_P1` (`11/13 = 84.6%` vs `9/13`), ties on `carbon_low_2` (`6/7`), `7/11` on `neon_low_2_P1`, `11/14` on `claude_opus_low_1`.
   - **Max-recall `1/3-union` (`+glm_ocr`, `111.1 s/pg`, `~17.5–19.6` places/pg):** beats Haiku on 4/6 baselines — **`10/11 (90.9%)` on `neon_low_2_P1`**, **`9/10 (90.0%)` on `neon_low_1_P1`**, **`7/8 (87.5%)` on `helium_low_1_P1`**, **`12/13 (92.3%)` on `hydrogen_low_2_P1`**, ties `carbon_low_2` (`6/7`), `13/14 (92.9%)` on `claude_opus_low_1`.
   - **Actionable takeaway:** Deploy `cv_sperrdruck_detector.py` immediately on all German books; for zero-dollar Witness B with a batched low-effort visual arbiter (`Gemini 4 Neon at low effort`), use `dots_mocr_2bands + chandra2` (`+ glm_ocr` for dense pages). Next Priority 2 engineering step: add `\begin{Bmatrix}`↔`\Cb` and footnote alignment to `diff.py` and train multi-author LoRA adapters to push single-model local OCR from `~6/pg` down to `~2–3/pg`.

---

## Experiment H: FREE Local Tier-0 Zoomed-Crop Visual Filter (`Qwen3-VL-8B-Instruct` 4-bit, 2026-12-25)

**Goal:** Test whether a free local VLM (`Qwen3-VL-8B-Instruct` 4-bit NF4, single forward pass per order = `~0.35 s/place`, `$0`) inspecting native-DPI zoomed horizontal scan strips localized from `chandra2` `data-bbox` coordinates can dismiss obvious single-model local OCR glitches from our `1/2-union (dots_mocr_2bands + chandra2)` and `1/3-union (+glm_ocr)` flags — driving paid `Gemini 4 Neon at low effort` arbiter escalations (`~0.43 ¢/place` Batch) down to `≤ 1.5/pg` so `ONE Frontier-Low Witness A + FREE Local Witness B` beats 2-Frontier Batch (`Carbon Low 2p + Helium Low 1p + arbiter = 2.63 ¢/pg`).

- **Script:** `scripts/expH_tier0_crop_filter.py`
- **Results:** `results/expH_tier0_filter_2model.json`, `results/expH_tier0_filter_3model.json` (`336` unique crops scored in `4m50s` total; `6.38 GB` VRAM)

### Empirical Verdict (Honest Negative Result — Root Cause Identified)
- **Stage-0 CPU generic macro filter** (`\Cb` ↔ `\begin{Bmatrix}`/`\end{Bmatrix}`, `\Fn` marker/relocation): pruned `~0.83/pg` (`8.94 → 8.11/pg` on `2model`, `17.61 → 17.00/pg` on `3model`) with **zero recall loss** across all 5 Witness A baselines.
- **Zero-shot `Qwen3-VL-8B` symmetrized logprob Tier-0 filter FAILED to reach the economic target (`≤ 1.5` escalations/pg):**
  - On `carbon_low_2` (`1.54 ¢/pg` Batch, `7` true errors, `2model` union `6/7 = 85.7%`): at `p_a < 0.60`, escalations only dropped `8.11 → 5.22/pg` (`p004 = 4`) = **`3.79 ¢/pg` total** (still more expensive than 2-Frontier `2.63 ¢/pg`!); cutting harder (`p_b >= 0.50`) still left `3.56/pg` (`3.07 ¢/pg`) while losing recall (`4/7 = 57.1%`).
  - On `helium_low_1_P1` (`0.88 ¢/pg` Batch, `8` true errors, `2model` union `7/8 = 87.5%`): `p_a < 0.98` kept `7/8` at `7.44/pg` (`4.08 ¢/pg`), `p_a < 0.60` dropped to `5.11/pg` (`3.08 ¢/pg`) and `4/8 (50%)`.
  - On `neon_low_2_P1` (`2.12 ¢/pg` Batch, `11` true errors, `3model` union `10/11 = 90.9%`): `p_a < 0.60` kept `9/11 (81.8%)` at `12.22/pg` (`7.38 ¢/pg`).
- **Root cause:** A zero-shot `Qwen3-VL-8B` verifier (which itself has `15.22/pg` errors on this benchmark) cannot reliably dismiss subtle single-model OCR glitches (`\bar{x}` vs `x`, italic `l` vs `i`, `I'` vs `\Gamma`) without domain adaptation, AND the upstream zero-shot local OCR models start too noisy (`5.6–6.5/pg` each, `8.94/pg` union).
- **Direct implication (Experiment I next):** Attack the root cause directly — fine-tune `dots.mocr` (3B) and `chandra-ocr-2` (5.3B) via BF16 ViT+LLM LoRA on our large verified multi-author, multi-language 19th-century historical mathematics gold corpus (`transcription_20261223` + `bianchi_3` + `cayley_full_canon`, strictly holding out the 18 benchmark pages AND unseen volumes/authors) to drive base local Witness B noise down from `6–7/pg` toward `~1.5–2.5/pg` directly.

---

## Experiment I1: Multi-Author 19th-Century Historical Math ViT+LLM LoRA — `dots.mocr` (3B, BF16, 2026-12-25)

**Goal:** Eliminate zero-shot domain/formatting noise directly by fine-tuning `dots.mocr` (3B, BF16, ViT top 8 blocks + merger + all LLM projections, `r=32, alpha=64`, `44.35M / 3,083.5M` trainable = `1.44%`) on a strictly leak-free **1,300-page** multi-author, 3-language historical mathematics corpus (`data/multiauthor_19c_ocr/`):
- `620` German zero-diff (`opus_low_1 == haiku_high_2`) pages across `63` German works in `train.json` (`65` total sources incl. `B3` and `Cayley_V1`; `262` with `\Sperr{...}`) — **0 pages from `M2`, `M3`, `M7`, or `HE` (Hecke)**
- `340` Italian Bianchi Vol. III arbiter-verified gold pages (`bianchi_3_20261223/text/B3/`) — **0 pages from Bianchi Vol. II (`B2`)**
- `340` English Cayley Vol. I cleaned gold pages (`\fontsize` stripped, consistent `\(...\)`/`\[...\]`) — **0 pages from Cayley Vol. II**
- `47` validation pages (`20` completely unseen-author German Hecke `HE` + `15` held-out Bianchi Vol. III + `12` Cayley Vol. I) — **0 overlap with `benchmark_18p`**

### Training Telemetry (`runs/expI1_dots_multiauthor_19c_lora/`)
- **Runtime:** `2h 01m` total (training: `2429s` Ep 1 + `2486s` Ep 2 at `1.82 s/page`, `max_side=1280`, `max_pixels=920k`, `seq_len <= 2800`; **`0` OOMs**, `9.01/10.49 GB` peak VRAM).
- **Unseen validation loss:** `0.2120` (Ep 0) → `0.0590` (Ep 0.5) → `0.0505` (Ep 1) → `0.0491` (Ep 1.5) → **`0.0472`** (Ep 2, `best/`).

### Verified Zero-Leakage Results (RAW LoRA Output — Zero Post-Normalizer, Zero CPU Sperr!)
1. **18-Page Unseen Benchmark (`benchmark_18p`: unseen Bianchi Vol. II + unseen German `M2`/`M3`/`M7`), `2bands` (`1600px`, `39.6 s/pg`, `7.56 GB` alloc / `9.19 GB` reserved eval VRAM, `0/18` truncations; note Bianchi Vol. III shares author/publisher typography with Vol. II, so unseen French Cauchy is the decisive cross-language/cross-publisher check):**
   - **Individual math-safe diff vs gold:** dropped **`4.3×`** from `10.72/pg` (zero-shot raw) / `5.61/pg` (`norm_v2+ita`) → **`2.50/pg` (`45` total, RAW!)**, clean control **`B2_p004 = 1`** (down from `12` raw / `7` norm)!
   - **Native German *Sperrdruck* (`\Sperr{...}`) directly from pixels:** **`7/7 = 100.0%` exact character-for-character phrase match** (`M2_p052`: `Kantor`, `Schur`, `Frobenius`; `M3_p312`: `endlichen Flächenbelegung`, `unendlich ausgedehnte Flächen`, `eines`; `M3_p313`: `endlichen`), **`0` false positives** across all 18 pages — beating BOTH paid `Claude Haiku 5.5 at high effort` (`3/7` phrases) AND all frontier Gemini models (`0/7`)!
   - **Comparator workload & strict zero-padding true-error recall vs paid `Claude Haiku 5.5 at high effort` (2p):**
     - `vs helium_low_1_P1` (`0.88 ¢/pg` Batch): **`2.50/pg`**, catches **`4/8 (50.0%)`** — **ties Haiku (`4/8`)**, plus `7/7` Sperr & `sistemo`, at **`1.96 ¢/pg` total Batch cost** (**`25%` cheaper than 2-Frontier `2.63 ¢/pg`!**).
     - `vs hydrogen_low_2_P1`: **`2.78/pg`**, catches **`9/13 (69.2%)`** — **ties Haiku (`9/13`)**, plus `7/7` Sperr & `sistemo`.
     - `vs carbon_low_2` (`1.54 ¢/pg` Batch): **`2.61/pg`**, catches **`5/7 (71.4%)`** (vs Haiku `6/7 = 85.7%`, `2.66 ¢/pg` Batch).
     - `vs neon_low_2_P1`: **`2.56/pg`**, catches **`6/11 (54.5%)`** (vs Haiku `9/11 = 81.8%`).
     - `vs neon_low_1_P1`: **`2.50/pg`**, catches **`5/10 (50.0%)`** (vs Haiku `8/10 = 80.0%`).
     - `vs claude_opus_low_1`: **`2.78/pg`**, catches **`10/14 (71.4%)`** (vs Haiku `14/14` at `2.56/pg`).
   - **Trap checklist:** `3/6` shared-miss (`sistemo`, `missing du`, `7/7` exact Sperr) + **`7/11` Witness-A traps** (ties Haiku's `7/11`, uniquely catching `sen \sigma^2` and `dv` that Haiku missed; still misses `\cos^3 a`, `iudichiamo`, `Nnll`, `b_{lk}`, `inline \rho'_u`, `index k`, `D'_2`).
   - Note on `1x` mode (`eval_bench18_1x`): `2.39/pg` vs gold (`2.06–2.56/pg` vs Witness A), `7/7` exact Sperr, but `1/18` mild truncation (`B2_p485: 0.80` token ratio) and lower recall (`45.5%` on `neon_low_2_P1`, `12.5%` on `helium_low_1_P1`) — **`2bands` is strictly superior (`0/18` truncations, `+10–38%` higher recall, `p004=1`)**.
2. **Completely Unseen German Author (`val_hecke20`, 20 zero-diff Hecke pages never seen in training):**
   - **`10/20 (50%)` pages at `0` diffs vs gold**, `15/20 (75%)` at `≤ 1` diff; **`1.95` diffs/pg** overall (`0.89` diffs/pg excluding 1 outlier `de_HE_p144 = 22` diffs, all from one repeated Fraktur `\mathfrak{d}` → `\mathfrak{h}` confusion).

### Zero-Shot Cross-Language / Cross-Publisher Smoke Test — 1882 French Cauchy *Œuvres* S1 Vol. 1 (`oeuvresdaugusti101caucrich_jp2.zip`, pp. 30–34)
- **Setup:** Ran `corpus_worker.py` (`dots_i1_2bands`, `max_side=1600`, `32.7 s/pg`, `0` anomalies) on 5 body pages of **19th-century French** (language, author, and Gauthier-Villars typography completely unseen during training — trained exclusively on German, Italian, English).
- **Direct visual 1:1 scan audit (`scan_p0031.png` & `scan_p0033.png`):**
  - `p0031` (printed p. 15): **`0` transcription errors** across all 5 display equations `(11)–(15)`, French accents, old hyphenation (`non-seulement` preserved verbatim), and running header omitted cleanly.
  - `p0033` (printed p. 17): running header + bottom signature mark (`OEuvres de C. — S. I, t. I. 3`) omitted cleanly; equations `(17)–(18)` exact; only 2 tiny differences on the whole page: ornate calligraphic `\mathscr{F}` rendered as `\mathfrak{F}`, and a real ink speck above `b` in `\frac{\partial b}{\partial c}` read literally as `b'`.
- **Verdict:** Confirms genuine cross-language, cross-publisher generalization (`~0.5–1.0` diffs/pg zero-shot on unseen French 1882 mathematical print at `32.7 s/pg` and `$0`).
- **Next GPU run launched (`task-3261`):** Experiment I2 — `chandra-ocr-2` (5.3B, 4-bit NF4 QLoRA, `r=32`, `max_side=1280`, `max_pixels=920k`, 2 epochs) on the exact same 1,300-page leak-free corpus to build a 2-architecture fine-tuned local witness pair.


---

## Experiment I2: Multi-Author 19th-Century Historical Math QLoRA — `chandra-ocr-2` (5.3B, 4-bit NF4) + 2-Architecture Fine-Tuned Pair & BF16-Merged Ablation (2026-12-26)

**Goal:** Train a second completely independent architecture (`chandra-ocr-2` 5.3B, Qwen3.5 Hybrid Gated DeltaNet, 4-bit NF4 QLoRA, `r=32, alpha=64`, ViT top 8 blocks + merger + all LLM/DeltaNet projections = `69.60M / 2,659.7M` trainable = `2.62%`) on the exact same leak-free 1,300-page corpus (`data/multiauthor_19c_ocr/`), evaluate both 4-bit and BF16-merged (`merge_and_unload()`) inference, and score the **2-Architecture Fine-Tuned Local Pair (`dots_i1 + chandra_i2`)** across all 6 Frontier Witness A baselines + pure-local self-audit + unseen 1882 French Cauchy.

### Training Telemetry (`runs/expI2_chandra2_multiauthor_19c_qlora/`)
- **Runtime:** `2h 18m` training (`4070.7s` Ep 1 + `4212.4s` Ep 2 at `3.19 s/page`, `max_side=1280`, `max_pixels=920k`, `seq_len <= 2800`; **`0` OOMs**, `8.28/10.58 GB` peak VRAM).
- **Unseen validation loss:** `0.2212` (Ep 0) → `0.0542` (Ep 0.5) → `0.0479` (Ep 1) → **`0.0458`** (Ep 2, `best/`, lower than `dots_i1`'s `0.0472`).

### Direct Audit — Gaps & Failure Modes First (`scripts/eval_finetuned_pair.py`, `results/expI_finetuned_pair_audit.json`)
1. **4-bit unmerged `chandra_i2_1x` truncated `5/18` pages** (`M2_p051: 0.766`, `B2_p485: 0.829`, `B2_p044: 0.742`, `B2_p115: 0.789`, `M3_p313: 0.809`) because 4-bit NF4 unmerged LoRA ran at `~5 tok/s` (`131.4 s/pg`) and hit `max_time=150.0s`. In contrast, **`chandra_i2_2bands` had `0/18` token-ratio outliers** (`0.927`–`1.009`), `2.78/pg` raw diffs vs gold, and **`0` diffs on clean control `B2_p004`**.
2. **BF16-merged (`merge_and_unload()`) speed vs QLoRA mismatch:** Merging `dots_i1` (BF16 LoRA) into BF16 sped inference **`2.4×`** (`18.5 s/pg` at `1800px` full-page, `6.09 GB` VRAM, `2.33/pg` raw diffs vs gold, `B2_p004=1`, `7/7` exact `\Sperr`), but `dots_i1_1x_1800` dropped the bottom footnote of `B2_p485` (`0.800` ratio) and had lower Witness-A recall (`32/63 = 50.8%` vs `dots_i1_2bands` `39/63 = 61.9%`). Merging 4-bit QLoRA `chandra_i2` into unquantized BF16 (`9.10 GB` VRAM) sped inference **`~5×`** (`~25 s/pg` on Cauchy), but in `1x` mode hit a `\varrho''''...` loop on `M7_p126` (`0.587` ratio, `2560 tok`) and shifted `B2_p004` from `0 → 4` (`\overline{u}` vs `u`). **`2bands` remains strictly superior to `1x` for both models on zero-loop stability and recall** (BF16-merged `chandra_i2_2bands` check queued next).
3. **`2bands` footnote limitation:** Splitting pages into top/bottom bands breaks inline `\Fn{1}{...}` placement on `B2_p485` and dropped the bottom footnote on `B2_p573` for both models (whereas full-page `chandra_i2_1x` preserved `B2_p573` verbatim including inline `\Fn{1}{...}` and `iudichiamo`, and caught `B2_p232: b_{lk}` missed by paid `Claude Haiku 5.5 at high effort`).
4. **`chandra_i2` native `\Sperr` boundaries:** `4/7` exact phrases + `3` boundary FPs in `2bands` (tagged only the first word of two multi-word spans on `M3_p312`, `S. Kantor` on `M2_p052`), weaker than `dots_i1_2bands`'s `7/7` exact, `0` FPs.

### Verified Zero-Leakage Results (RAW Outputs, Strict Zero-Padding Overlap)
1. **Unseen German author (`val_hecke20`):** `41` diffs across `20` pages (`2.05` diffs/pg; `7/20` pages at `0` diffs including **`de_HE_p144 = 0`** where `dots_i1` had `22` Fraktur `\mathfrak{d}` diffs; `3` pages hit `150.5s` in 4-bit mode).
2. **2-Architecture Fine-Tuned Pair (`dots_i1_2bands` + `chandra_i2_2bands`) vs Paid `Claude Haiku 5.5 at high effort` (2p) & 2-Frontier Batch (`2.63 ¢/pg`):**
   - **`Gemini Helium at low effort` 1p (`0.88 ¢/pg` Batch) + `1/2-union (dots2b + ch2b)`:** `3.67/pg` flags (`B2_p004=1`), **`5/8 (62.5%)` recall** — **beats paid `Claude Haiku 5.5 at high effort` (`4/8 = 50.0%`) at `2.46 ¢/pg` total Batch cost (below 2-Frontier `2.63 ¢/pg`)**. Single `dots_i1_2bands` = `1.96 ¢/pg` (`4/8`), single `chandra_i2_2bands` = `2.08 ¢/pg` (`4/8`, `B2_p004=0`).
   - **Aggregate across all 6 Frontier Witness A baselines (`63` total true errors):**
     - `REF_HAIKU` (paid 2p): `2.16` flags/pg, `50/63 (79.4%)`
     - `dots_i1_2bands` (free RAW): `2.62` flags/pg, `39/63 (61.9%)`
     - `chandra_i2_2bands` (free RAW): `2.74` flags/pg, `31/63 (49.2%)`
     - **`1/2-union (dots2b + ch2b)` (free RAW): `3.75` flags/pg, `46/63 (73.0%)`** (`neon_low_2_P1`: `8/11`; `neon_low_1_P1`: `7/10`; `claude_opus_low_1`: `12/14`; `hydrogen_low_2_P1`: `9/13`; `carbon_low_2`: `5/7`; `helium_low_1_P1`: `5/8`).
   - **Pure-local 2-architecture self-audit (`dots_i1_2bands` vs `chandra_i2_2bands`, ZERO Frontier Witness A):** `3.06` disagreements/pg (`55` total, `B2_p004=1`, **`1.32 ¢/pg` Batch blind arbiter cost — `50%` below 2-Frontier `2.63 ¢/pg`**), flagging `32/50 (64.0%)` of `chandra_i2_2bands`'s errors (`24/44 = 54.5%` of `dots_i1_2bands`'s). Of the `18` shared residual errors, `6` are one glyph (`\Gamma → I'` on `M3_p312`/`M3_p313`), `2` are `\tag{37}` placement, and `2` are the `2bands` footnote split (`8` other shared errors across 18 unseen pages = `0.44/pg`).
3. **Unseen 1882 French Cauchy S1 Vol. 1 (`pp. 30–34`) — `dots_i1_2bands` vs BF16-merged `chandra_i2_1x_1600` (`25.5 s/pg`):**
   - `p0031`: **`0` math-safe diffs** between the two architectures (visually verified `0` errors).
   - `p0033`: `2` diffs — running header + **`chandra_i2` caught `dots_i1`'s exact `b'` ink-speck error** (`0` other body diffs).
   - `p0034`: `1` diff — **`chandra_i2` caught `dots_i1`'s `\partial → \sigma` error**.
   - `p0032`: `9` diffs (`4` running-header/rule formatting, `1` `con-viennent`, plus **`chandra_i2` caught `dots_i1`'s `v_0 → \nu_0` twice** and `w` vs `\omega` twice).
   - `p0030`: `19` diffs (`\partial` vs straight `d` differential convention + `w` vs `\omega`).

### Production Corpus Queue Launched (`results/corpus_ocr/QUEUE_PRIORITY1.json`)
- All `12` Cauchy *Œuvres* Series 1 volumes (`5,966` UC/Rich 400 DPI RGB pages + `12` ETH e-rara backups) verified on disk; Series 2 Vol. 1 (`task-3288`) at `815 MB` and streaming.
- Queued BF16-merged `chandra_i2_2bands` 18p verification (~10 min) directly chained into unattended `run_corpus_queue.py` (`Cauchy S1 V01` both `dots_i1_2bands` and `chandra_i2_2bands` for full-volume 2-architecture French consensus, then `Cauchy S1 V02–V12`, `Sylvester V02 360 DPI RGB`, `Möbius V01–V04 RGB`, `Steiner V02 ETH RGB`, `Laplace T10 RGB` — strictly ex-Euler, zero quarantined files).


---

## Iteration 5 Self-Check & Live Production Audit (`2026-12-26 04:32Z`)

### 1. Verified BF16-Merged `chandra_i2_2bands` (`eval_bench18_2bands_bf16_1600`)
- **Speed & VRAM:** **`31.78 s/pg`** (`4.9×` faster than 4-bit unmerged `154.75 s/pg`), `10.24 GB` alloc / `11.04 GB` reserved VRAM, **`0/18` token-ratio outliers** (`0.930`–`1.008`), **`0` loops**, **`B2_p004 = 0`**.
- **Raw diffs vs gold:** **`2.44/pg` (`44` total)** — lowest single-model `2bands` raw diff vs gold (`dots_i1_2bands` `2.50/pg`, 4-bit `chandra_i2_2bands` `2.78/pg`).
- **Batch cost & honest QLoRA-to-BF16 merge tradeoff:**
  - `Helium Low 1p + ch2b_bf16` = **`1.93 ¢/pg`** (`4/8 = 50%`); `Helium Low 1p + 1/2-union (dots2b+ch2b_bf16)` = **`2.41 ¢/pg`** (`5/8 = 62.5%`); `Carbon Low 2p + ch2b_bf16` = **`2.59 ¢/pg`** (`< 2.63 ¢/pg` 2-Frontier); pure-local `dots2b vs ch2b_bf16` = **`2.89` disagreements/pg (`1.24 ¢/pg` Batch arbiter, `1.00–1.11` shared residual diffs/pg)**.
  - **Gap vs 4-bit:** Merging 4-bit QLoRA into BF16 dropped aggregate 6-baseline `1/2-union` recall from **`46/63 (73.0%)`** (4-bit) to **`40/63 (63.5%)`** (BF16-merged; lost `B2_p417: dv` and added `3` paragraph `\Sperr` FPs on `M2_p051`, total `4/7` exact + `6` FPs under brace-balanced parsing). Tradeoff is accepted for bulk production (`4.9×` speedup: `~4.5h` vs `~23h` per 536p volume) while keeping 4-bit `chandra_i2_2bands` available for high-recall Witness B passes on Frontier-paired books.

### 2. Live Ex-Euler Production Progress (`task-3397` + `task-3288`)
- **Cauchy *Œuvres* S1 Vol. 1 (`dots_i1_2bands` BF16-merged, `task-3397`):** **`233 / 536` pages complete** (`75.9 min`, `20.35 s/nonblank`, `7.66 GB` peak alloc VRAM, `96%` GPU util, `59°C`, `11` blanks skipped, **`1/233` anomaly** = `p0220`, ETA `~104 min` before auto-starting Job 2 `chandra_i2_2bands` on S1 Vol. 1).
- **Direct 1:1 visual scan audit mid-volume (`cauchy_s1v01_p0150.png` & `cauchy_s1v01_p0220.png`):**
  - `p0150` (printed p. 134, 4 braced double-integral equation systems `(2)–(5)`): **`0` transcription errors** across the entire page (preserved `très-petit`, running header omitted, upright `\mathrm{F}`/`\mathbf{F}`).
  - `p0220` (printed p. 204, the single `LOOP_OR_MAXTOK` anomaly in 233 pages): all `96` numerical digits across equations `(52)–(53)` and all four wave rows (`première`–`quatrième onde`) are **100% exact**; anomaly was triggered solely by the bottom dotted leader line `.....` looping `\ldots` to `2048` tokens on band 2 (also noted Cauchy's rare Greek `\upsilon`/`\varepsilon` normalized to `v`/`z` — reinforcing the need for 2-architecture consensus / Frontier Witness A for publication-grade passes).
- **Download (`task-3288`, `W2_CAUCHY`):** Series 1 Vols. 1–12 (`24` copies) + Series 2 Vols. 1–4 (`oeuvresdaugusti01..204caucrich` RGB) complete; Series 2 Vol. 5 (`oeuvresdaugusti205caucrich_jp2.zip.part`) actively streaming at `747.6 MB`. Disk: `C:` `332.5 GB` free, `F:` `271.1 GB` free.


---

## Iteration 6 Self-Check & Late-Volume Visual Audit (`2026-12-26 06:32Z`)

### 1. Live Ex-Euler Production Progress (`task-3397`)
- **Cauchy *Œuvres* S1 Vol. 1 (`dots_i1_2bands` BF16-merged):** **`465 / 536` pages (`86.8%`) complete** (`195.9 min`, `25.77 s/nonblank`, `7.66 GB` peak alloc VRAM, `50°C`, `12` blanks skipped, ETA `~31 min` before auto-starting Job 2 `chandra_i2_2bands` on S1 Vol. 1).
- **Complete anomaly audit (`5 / 453` non-blank pages = `1.10%`):**
  - `4/5` (`p0220`, `p0280`, `p0320`, `p0446`) are identical `\ldots` repetition loops on Cauchy's horizontal dotted leader lines; `1/5` (`p0303`) is a `\qquad` repetition loop. `0` hallucinations, `0` dropped/short pages, `0` crashes.
  - Added a `>= 32` consecutive identical-token early-stop guard to `generate_one` (`dots`) in `scripts/expC_finetune_cayley_ocr.py` so future queue jobs (`Cauchy S1 V02–V12`, `Sylvester`, `Möbius`, `Steiner`, `Laplace`) halt leader-line loops in `~1s` while still triggering `LOOP_OR_MAXTOK` in `manifest.jsonl`.
- **Direct 1:1 late-volume visual spot-check (`cauchy_s1v01_p0400.png` = printed p. 384 vs `p0400.tex`):**
  - **`0` math or prose errors** across all `7` curly Didot `ϐ` (`\beta`) symbols, `1+x^2`, faint `1+x^4`, all `4` roots `\frac{\pm 1 \pm \sqrt{-1}}{2}`, `\textsc{Première Application.}`, and `\emph{Exemple I/II.}`; only minor formatting note: kept top running header `384 \textsc{Mémoire}` on line 1 (and italic vs upright `\mathrm{M,N,X,Z,F}`).

### 2. Tooling & Downloads Ready for Full-Volume 2-Architecture Consensus
- Wrote pure-CPU `scripts/audit_2arch_volume.py` to compute per-page math-safe consensus statistics, Batch blind arbiter cost estimates (`0.43 ¢/place`), and harvest clean `0`-diff body pages (`>= 400` chars) once `chandra_i2_2bands` runs on Cauchy S1 Vol. 1 (for Experiment I3 4-language French-inclusive LoRA).
- **Download (`task-3288`, `W2_CAUCHY`):** Series 1 Vols. 1–12 (`24` copies) + Series 2 Vols. 1–10 (`oeuvresdaugusti01..210caucrich` 400 DPI RGB) complete; Series 2 Vol. 11 actively downloading (`Last progress: 46s ago`). Disk: `C:` `324.7 GB` free, `F:` `255.7 GB` free.


---

## Milestone: `W2_CAUCHY` (`38/38`) Complete + Full 536-Page Cauchy S1 Vol. 1 (`dots_i1_2bands`) Complete & Live 2-Arch French Consensus (`2026-12-26 07:38Z`)

1. **`W2_CAUCHY` Download Complete (`task-3288`, `38/38` jobs, `rc=0`, `7h 05m`):**
   - All **26 public-domain volumes of Cauchy *Œuvres Complètes*** verified RGB on disk under `C:\Users\Floris\Documents_bulk\high_dpi_multicopy_scans\Cauchy_Oeuvres\` (`12` Series 1 volumes × 2 copies [UC/Rich 400 DPI RGB + ETH e-rara RGB] + `14` Series 2 volumes UC/Rich 400 DPI RGB). Disk remaining: `C:` `294.8 GB` free, `F:` `255.3 GB` free.
2. **First Full 536-Page Ex-Euler Volume Transcribed Locally at `$0.00` (`Cauchy_Oeuvres/S1_V01/dots_i1_2bands`):**
   - Verified `536/536` `.tex` files on disk (`515` non-blank pages + `21` blank flyleaves/endpapers), `230.9 min` (`3h 51m`, `26.37 s/nonblank`, `7.66 GB` peak alloc VRAM), **`8 / 515` total manifest flags (`1.55%`)**: `5` `LOOP_OR_MAXTOK` leader-line/spacing loops (`p0220, p0280, p0303, p0320, p0446`) + `3` back-endpaper `SHORT_ON_INK` flags (`p0532–p0534`, `22–37` chars). Fixed `corpus_worker.py` to always flush final `STATUS.json` (`"completed": true`) on loop exit even when trailing pages are blank, and backfilled `S1_V01/dots_i1_2bands/STATUS.json`.
   - `run_corpus_queue.py` (`task-3397`) immediately launched **Job 2 (`Cauchy_S1_V01_chandra_i2_2bands` BF16-merged)** — currently at `47 / 536` pages (`47.0 s/nonblank`, `11.0 GB` peak alloc VRAM, `1` anomaly, ETA `~389 min`).
3. **Live 2-Architecture French Consensus Audit (`p0001–p0047`, `37` non-blank pages, `results/corpus_ocr/Cauchy_Oeuvres/S1_V01/consensus_audit_partial/`):**
   - **`4.35` math-safe diffs/pg** (`1.87 ¢/pg` Batch blind arbiter cost — `29%` below 2-Frontier `2.63 ¢/pg` on a 100% unseen language & 1882 Gauthier-Villars publisher); `21/37 (56.8%)` pages have `0–3` diffs across the whole page.
   - **Direct inspection of `DISAGREEMENTS_SAMPLE.txt` confirms strong two-way complementarity:** `chandra_i2_2bands` caught `dots_i1_2bands` errors (`p0040`: `I` vs `1` in `1/a^2`; `p0025`: `v_0 -> \varphi_0`, `w_0 -> \psi_0`; `p0032`/`p0035`: `v_0 -> \nu_0`; `p0034`: `\partial -> \sigma`), while `dots_i1_2bands` caught `chandra_i2_2bands` errors (`p0036`/`p0037`/`p0043`: Cauchy's density `\delta` misread as `\partial`; `p0041`: `1 -> i`; `p0022`: dropped half-line at band seam; `p0031`/`p0033` had `0` body diffs, only running header).


---

## Iteration 7 Self-Check — Blank-Band Bug Fix + 4-Language (`DE+IT+EN+FR`) Experiment I3 Launch (`2026-12-26 08:36Z`)

### 1. Live Cauchy S1 Vol. 1 `chandra_i2_2bands` Audit (`p0001–p0092`) & Production Bug Caught
- Audited `87` common (`77` non-blank) pages of `Cauchy S1 Vol. 1` (`dots_i1_2bands` vs `chandra_i2_2bands`): `6.26` diffs/pg (`2.69 ¢/pg` Batch).
- **Root-cause diff breakdown revealed two major fixes:**
  1. **Blank-band hallucination bug caught on `p0048` (`dots=625` ch vs `chandra=1738` ch):** On short section-end pages whose bottom band is blank, `corpus_worker.py` only checked `is_blank_page(orig)` on the full page, causing both models to hallucinate English filler on blank Band 2 (`3/536` pages affected in `S1_V01/dots_i1_2bands`: `p0001` leather cover, `p0010` title verso, `p0048` section end). **Fixed** in `scripts/corpus_worker.py` by checking `is_blank_page(b)` per individual band in `2bands` mode.
  2. **Zero-shot French typography drift dominates `6.26/pg`:** Top recurring diffs are `27×` `\nu/v`, `25×` French running headers emitted by `chandra`, `23×` `w/\omega`, `13×` `o/0`, `12×` `y/\gamma`, `9×` `\mathfrak F/\mathring f`, `8×` `\delta/\partial`, `7×` `I/1` — because neither `dots_i1` nor `chandra_i2` had seen any French pages during training.
- **High-leverage pivot:** Rather than spending `8` more hours running zero-shot-French `chandra_i2` on `p0093–p0536` of `S1_V01`, paused `task-3397` cleanly at `p0092` (keeping all `536/536` `dots_i1_2bands` pages and our `92`-page zero-shot-French baseline intact) to train **4-language `Experiment I3`** before processing the remaining `~22,000+` French pages across Cauchy (`26` vols), Lagrange (`14` vols), and Laplace.

### 2. Leak-Free 4-Language Dataset Built (`data/multiauthor_19c_v2_4lang/`, `scripts/build_multiauthor_v2_4lang.py`)
- **`1,696` training pages across `67` sources (`4` languages):** `646` German (`269` `\Sperr{...}`, plus `+26` extra verified zero-diff `\Gamma` pages strictly outside `M2/M3/M7/HE/benchmark_18p`), `370` arbiter-verified 1881 French **Abel *Œuvres complètes*** (`abel_20261223/text/fr` + `work/pages`, brace-balanced expansion of `\Mis/\Mit/\Obs/\Slp/\Sum/\Prod/\Dots` to literal ink, `0` leftover macros, `0` `\Figure`), `340` Italian Bianchi Vol. III, `340` English Cayley Vol. I. **`159` training pages contain `\Gamma`** (directly targeting our `6` shared `\Gamma → I'` errors on `M3_p312`/`M3_p313`).
- **`77` validation pages:** `20` unseen German Hecke + `15` Bianchi V3 + `12` Cayley V1 + `30` French Abel (`val_abel30.json`).
- **Zero-leakage PASS:** `0` pages from `benchmark_18p`, `B2`, `M2/M3/M7`, `HE`, `Cayley V2`, `Cauchy`, or `Lagrange`.

### 3. Active Background Jobs
- **GPU:** Launched **Experiment I3a (`dots.mocr` 3B BF16 4-Language ViT+LLM LoRA)** on `1,696` pages (`runs/expI3a_dots_4lang_lora/`, `max_side=1280`, `max_pixels=920k`, `r=32`, 2 epochs, BF16-merged post-eval on `benchmark_18p` 1x+2bands & `val_hecke20`, ~`2.5–3h`).
- **Download (`task-3457`, `W2_LAGRANGE`):** `13/28` jobs complete (Vols. `1–6` × 2 copies + Vol. `7` copy 1 RGB); Vol. `7` copy 2 streaming live (`97 MB` in `.part`). Disk: `C:` `280.9 GB` free, `F:` `270.2 GB` free.


---

## Experiment I3a: 4-Language (`DE+IT+EN+FR`) ViT+LLM LoRA — `dots.mocr` (3B, BF16, `1,696` pages, 2026-12-26)

### Training Telemetry (`runs/expI3a_dots_4lang_lora/`)
- **Runtime:** `2h 06m` total (training: `1h 46m` = `3236s` Ep 1 + `3131s` Ep 2, **`0` OOMs**, `9.01 GB` peak alloc VRAM).
- **Unseen 77-page 4-language validation loss:** `0.2074` (Ep 0) → `0.0523` (Ep 0.5) → `0.0445` (Ep 1) → **`0.0403`** (Ep 2, `best/`).

### Direct Audit — Gaps First, Then Verified Gains (`results/expI3a_4lang_audit.json`, brace-balanced `\Sperr` parser)
1. **Gaps verified on primary files:**
   - `dots_i3a_1x` hit `2/18` token-ratio outliers (`M7_p126: 0.587`, `B2_p485: 0.800`), `6/7` exact `\Sperr` + **`5` FPs** (`1` paragraph FP on `M2_p051` + `4` spans on `M3_p312`, caught after replacing regex `[^{}]+` with brace-balanced parsing), and lower aggregate recall (`30/63 = 47.6%`) — confirming `2bands` stays mandatory for production.
   - All `6` `\Gamma → I'` diffs on `M3_p312`/`M3_p313` still persist despite `+159` `\Gamma` training pages (Minkowski's specific Antiqua `Γ` serif shape differs from Abel/Landau/Frobenius `Γ`).
   - `dots_i3a_2bands` exact native `\Sperr` dipped from `7/7, 0 FPs` (`dots_i1_2bands`, re-verified `7/7, 0 FPs` under brace-balanced parsing) to **`5/7` exact, `1` FP** (a 3-sentence paragraph wrap on `M2_p051` containing `u_{11}`; missed `eines` on `M3_p312` and `endlichen` on `M3_p313`).
2. **Verified zero-leakage gains (`dots_i3a_2bands` BF16-merged: `20.7 s/pg`, `0/18` outliers `[0.995, 1.158]`, `2.56/pg` raw diffs vs gold, `B2_p004=1`):**
   - **New single-model local recall record across all 6 Witness A baselines: `40/63 (63.5%)`** (up from `39/63 = 61.9%` for 3-language `dots_i1_2bands`, while adding a 4th language!).
   - **Single free 3B local model beats paid `Claude Haiku 5.5 at high effort` on BOTH `helium_low_1_P1` AND `hydrogen_low_2_P1`:**
     - `vs helium_low_1_P1` (`0.88 ¢/pg` Batch): **`5/8 (62.5%)`** at `2.67/pg` = **`2.03 ¢/pg` Batch** (`-0.60¢` below 2-Frontier `2.63 ¢/pg`; Haiku = `4/8 = 50.0%`).
     - `vs hydrogen_low_2_P1`: **`10/13 (76.9%)`** at `2.94/pg` (Haiku = `9/13 = 69.2%`).
   - **New 2-architecture `1/2-union` record (`dots_i3a_2bands + chandra_i2_2bands` 4-bit):**
     - **`47/63 (74.6%)`** across all 6 Frontier Witness A baselines (vs paid Haiku `50/63 = 79.4%`).
     - `vs helium_low_1_P1`: **`6/8 (75.0%)`** at `3.89/pg` = **`2.55 ¢/pg` Batch** — `+25%` higher recall than paid Haiku (`50.0%`) while staying below 2-Frontier cost (`2.63 ¢/pg`)!
   - **Unseen German author (`val_hecke20`):** `9/20` at `0` diffs, `14/20` at `≤ 1` diff, `2.15` diffs/pg (`1.11/pg` excl. `de_HE_p144=22`).

### Next Chained GPU Run Launched (`task-3557` + `W2_LAPLACE` `task-3542`)
- **GPU:** `eval_i3_french.py` on `dots_i3a` (`val_abel30` + unseen 1882 French `Cauchy S1 V01 pp. 25–45`) → **Experiment I3b (`chandra-ocr-2` 5.3B 4-bit QLoRA on all `1,696` 4-language pages)** → `eval_i3_french.py` on `chandra_i3b`.
- **Downloads:** `W2_LAGRANGE` (`28/28`) complete; `W2_LAPLACE` (`task-3542`) already downloaded Vols. `1–3` RGB (`2924×4004`), streaming Vol. `4`.


---

## Milestone: `W2_LAPLACE` (`13/13`) Complete + `dots_i3a` French Eval (`val_abel30` & Unseen Cauchy `pp. 25–45`) (`2026-12-26 11:36Z`)

1. **`W2_LAPLACE` Download Complete (`task-3542`, `13/13` jobs, `rc=0`, `1h 02m`):**
   - All `14` volumes of Laplace *Œuvres Complètes* now RGB on disk (`Vols. 1–9` & `11–14` in `Laplace_Oeuvres/`: `13` dirs, `0` `.part`, plus `Vol. 10` Lillonum RGB already local). Combined with Cauchy (`26` vols) and Lagrange (`14` vols), all **`54` French master volumes** are complete on disk (`C:` `267.7 GB` free, `F:` `271.0 GB` free).
2. **`dots_i3a` Held-Out French Abel (`runs/expI3a_dots_4lang_lora/eval_french/val_abel30/abel30_eval.json`, `30` pages, `1x` BF16-merged):**
   - **`16 / 30 (53.3%)` pages at `0` diffs vs arbiter-verified gold**, **`21 / 30 (70.0%)` at `≤ 1` diff**, **`2.13` diffs/pg** (`64` total; `1.15/pg` across the other `27` pages excl. `I_051=11`, `I_059=11`, `II_154=11`; `1` `1x` loop on `II_144` hitting `2560 tok`).
3. **Unseen 1882 French Cauchy (`pp. 25–45`, `dots_i1_2bands` → `dots_i3a_2bands`):**
   - Top correction from `dots_i1` → `dots_i3a`: **`8×` Didot `I → 1` fixes** plus cleaner suppression of French running headers (`sur la théorie des ondes`, `12 Mémoire`); `dots_i3a` vs old `chandra_i2` edged `4.81 → 4.71/pg` (real drop awaits `chandra_i3b` dropping its French running headers & `\delta → \partial` errors).
4. **GPU (`task-3557`):** Experiment I3b (`chandra-ocr-2` 5.3B 4-bit QLoRA on `1,696` 4-language pages) advancing cleanly (`Ep 1/2 625/1696`, `loss=0.0367`, `7.90/10.03 GB` VRAM, `0` OOMs).


---

## Iteration 10 Self-Check (`2026-12-26 14:32Z`)

- **GPU (`task-3557`, Experiment I3b — `chandra-ocr-2` 5.3B 4-bit QLoRA on `1,696` 4-language pages):**
  - Training **FINISHED cleanly (`0` OOMs, `8.27 GB` peak alloc VRAM, `3h 25m` = `12,310.7s`)** with a new all-time lowest unseen 77-page 4-language validation loss: `0.2195` (Ep 0) → `0.0369` (Ep 1) → `0.0356` (Ep 1.5) → **`0.0349`** (Ep 2, `best/` — beats `dots_i3a`'s `0.0403` and 3-lang `chandra_i2`'s `0.0458`).
  - Now running 4-bit `eval_bench18_1x` (with `max_time=300.0`, so `B2_p232` already completed in `151.5s` without `150s` truncation!), followed automatically by 4-bit `eval_bench18_2bands`, `eval_hecke20`, and BF16-merged `eval_i3_french` (`val_abel30` + `Cauchy pp. 25–45`).
- **Download (`task-3587`, `W2_FRENCH`):** `13/22` jobs complete (`Hermite` Vols. `1–4` × 2 RGB + `Picard` Vols. `1–2` × 2 RGB + `Picard` Vol. `3` copy 1 RGB); `Picard` Vol. `3` copy 2 actively streaming (`70.8 MB` in `.part`). Disk: `C:` `220.4 GB` free, `F:` `251.2 GB` free.
- **Next steps queued on `task-3557` exit:** Full brace-balanced audit of `expI3b` + 4-language 2-architecture pair (`dots_i3a` + `chandra_i3b`) on `benchmark_18p`, `val_hecke20`, `val_abel30`, and unseen 1882 French `Cauchy pp. 25–45` (`results/expI3_4lang_pair_audit.json`), then launch unattended 59-volume `QUEUE_4LANG_PRODUCTION.json` (or 45-min Experiment J Tier-0 Disagreement Crop Verifier QLoRA first).


---

## Experiment I3b: 4-Language (`DE+IT+EN+FR`) QLoRA — `chandra-ocr-2` (5.3B, 4-bit NF4, `1,696` pages) + Full 4-Language Pair Audit (`2026-12-26 17:55Z`)

### Training Telemetry (`runs/expI3b_chandra_4lang_qlora/`)
- **Runtime:** `3h 25m` training (`12,310.7s`, **`0` OOMs**, `8.27 GB` peak alloc VRAM); total chained job `task-3557` (`7h 08m`, `rc=0`).
- **Unseen 77-page 4-language validation loss:** `0.2195` (Ep 0) → `0.0369` (Ep 1) → `0.0356` (Ep 1.5) → **`0.0349`** (Ep 2, `best/` — all-time lowest across all experiments).

### Direct Audit — Gaps First, Then Verified Gains (`results/expI3_4lang_pair_audit.json`, brace-balanced `\Sperr` parser)
1. **Gaps verified on primary files:**
   - `chandra_i3b_1x` (4-bit, `max_time=300s`, `0` timeouts): `1/18` token-ratio outlier (`B2_p485: 0.803`), `3/7` exact `\Sperr` + `4` boundary FPs (`M3_p312`, `M2_p052`).
   - `chandra_i3b_2bands` (4-bit): `1/18` token-ratio outlier (`B2_p004: 1.460`, `571/391`, band-seam duplication), `4/7` exact `\Sperr` + `4` boundary FPs.
   - **Unseen 1882 French Cauchy (`pp. 25–45`) 2-arch disagreement rate stayed near-flat (`4.81 → 4.67/pg`, `-3.0%`):** although `dots_i3a` fixed `8×` `I → 1` and `chandra_i3b` eliminated `~80%` of its French running headers (`25× → 5×`), **`39/98 (40%)`** of remaining Cauchy disagreements are 3 genuinely ambiguous Gauthier-Villars 1882 Didot glyphs (`19× w/\omega`, `14× \nu/v`, `6× o/0`) that Abel training alone cannot disambiguate without local crop adjudication or Frontier pairing.
2. **Verified zero-leakage records:**
   - **Completely unseen German author (`val_hecke20`):** `chandra_i3b` achieved **`19` total diffs across `20` pages = `0.95` diffs/pg**, **`12/20 (60%)` pages at `0` diffs** (including `de_HE_p144 = 0`), **`16/20 (80%)` at `≤ 1` diff** (down `2.2×` from `chandra_i2`'s `2.05/pg` and `dots_i3a`'s `2.15/pg`).
   - **Held-out 1881 French Abel (`val_abel30`, BF16-merged):** `chandra_i3b` achieved **`2.03` diffs/pg (`61` total, `15/30` at `0` diffs, `0` loops)** vs `dots_i3a` `2.13` diffs/pg (`16/30` at `0` diffs).
   - **18-page benchmark (`benchmark_18p`, raw outputs, strict zero-padding overlap):**
     - `chandra_i3b_2bands`: new lowest single-model `2bands` raw diff vs gold (**`41` = `2.28/pg`**); `Carbon Low 2p = 2.52 ¢/pg` (`-0.11¢` vs 2-Frontier `2.63 ¢/pg`); `Helium Low 1p = 1.86 ¢/pg`.
     - `Helium Low 1p (0.88¢) + 1/2-union (dots_i3a_2bands + chandra_i3b_2bands)`: **`3.39/pg` = `2.34 ¢/pg` Batch** (`-0.29¢` below 2-Frontier) at **`6/8 (75.0%)` recall** (`+25pp` above paid `Claude Haiku 5.5 at high effort` `4/8 = 50.0%`).
     - **New all-time max-recall 2-arch `1/2-union (dots_i3a_2bands + chandra_i3b_1x)`:** **`48/63 (76.2%)`** across all 6 Frontier Witness A baselines (within `2` errors of paid Haiku `50/63 = 79.4%`; `helium_low_1_P1`: **`7/8 = 87.5%`**, `hydrogen_low_2_P1`: **`11/13 = 84.6%`**, `carbon_low_2`: **`6/7 = 85.7%`** tying Haiku; pure-local shared residual errors down to **`13` = `0.72/pg`**, `7` excl. `\Gamma → I'`).
3. **Downloads complete (`W2_FRENCH`, `task-3587`, `22/22` jobs, `rc=0`, `3h 59m`):** `Hermite_Oeuvres` (`8` dirs), `Picard_Traite` (`6` dirs), `Picard_Simart` (`3` dirs), `Fourier_Oeuvres` (`4` dirs, clean Darboux + 1822 RGB), `0` `.part`. Disk: `C:` `198.8 GB` free, `F:` `268.0 GB` free (paused bulk downloads onto `C:`).


---

## Iteration 12 Self-Check (`2026-12-26 18:32Z`)

- **Experiment J Disagreement Crop Dataset (`data/expJ_disagreement_crops/`, `task-3712`, `rc=0`, `1m18s`):**
  - Visual inspection of v1 caught a localization miss on equation-only context (`de_F03_p217_d00.png` landed below the target equation due to fixed `half_h=175px` and `±10`-token window without LaTeX command filtering).
  - Upgraded `localize_strip` in `scripts/build_expJ_crop_dataset.py` with DPI-normalized height (`max(210, 0.095*h)`), non-LaTeX prose filtering, piecewise-linear interpolation between nearest preceding/following prose anchor lines across displayed equations, `~10%` deterministic off-line `?` negatives, and language-stratified train/val splitting.
  - Visually verified rebuilt `de_F03_p217_d00.png` and `de_F10_p236_d00.png` — both target displayed equations are centered cleanly.
  - Final verified counts (`zero_leakage_checked: true`, `0` overlap with `benchmark_18p`/`B2`/`M2`/`M3`/`M7`): **`1,285` crops** (`1,157` train across `337` pages: `574 DE`, `526 IT`, `57 FR`, `1,045` pos + `112` off-line `?`; `128` val across `39` disjoint pages: `66 IT`, `51 DE`, `11 FR`).
- **Experiment J QLoRA Training (`task-3740`, `Qwen3-VL-8B-Instruct` 4-bit NF4, `45.64M` trainable params = `0.90%`, `10.81 GB` peak alloc VRAM, `68°C`, `0` OOMs):**
  - **Epoch 0 Zero-Shot baseline (`benchmark_18p`, `1/2-union (dots_i3a_2bands + chandra_i3b_1x)`):**
    - Held-out val: `val_loss=1.2629`, `pos_sym_acc=56.6% (64/113)`, `q_acc=53.3% (8/15)`.
    - Blind `benchmark_18p` (`chandra bbox`, `2/2 OR p_a<0.50`): `avg=2.25/pg`, `44/63 (69.8%)`, `He=5/8 (1.81 ¢/pg Batch)`, `Ca=6/7 (2.52 ¢/pg Batch)`.
    - Blind `benchmark_18p` (`tesseract crop`, `p_a<0.90`): `avg=3.81/pg`, `48/63 (76.2%)` zero recall loss, `He=7/8 (2.51 ¢/pg Batch)`; `2/2 OR p_a<0.50`: `avg=2.44/pg`, `45/63 (71.4%)`, `He=5/8 (1.88 ¢/pg)`, `Ca=6/7 (2.59 ¢/pg)`.
  - **Epoch 1 finished (`1157/1157`, `22.1 min`):** training CE loss dropped smoothly `1.1683 -> 0.5524`. Entering Epoch 1 val + Epoch 2 (~`26 min` remaining).
- **Disk & Hardware:** `C:` `169.5 GB` free, `F:` `255.2 GB` free (bulk downloads remain paused on `C:`); RTX 4080 SUPER healthy (`15.2/16.4 GB`, `88%` util, `68°C`).
- **Next step queued immediately on `task-3740` exit:** Audit `results/expJ_tier0_qlora_eval.json`, report verified Experiment J metrics to sibling session `d144e497`, and immediately launch unattended 59-volume 4-language ex-Euler bulk OCR (`QUEUE_4LANG_PRODUCTION.json`).


---

## Experiment J: Fine-Tuned FREE Local Tier-0 Disagreement Crop Verifier (`Qwen3-VL-8B-Instruct` 4-bit QLoRA) — COMPLETE & Audited (`2026-12-26 19:10Z`)

### Artifacts & Training Telemetry (`runs/expJ_tier0_crop_verifier_qlora/best`)
- **Dataset (`data/expJ_disagreement_crops/`, `zero_leakage_checked: true`):** `1,157` train crops (`337` pages: `574 DE`, `526 IT`, `57 FR`; `1,045` positive + `112` off-line `?` negatives), `128` val crops (`39` disjoint pages: `66 IT`, `51 DE`, `11 FR`), `0` overlap with `benchmark_18p`/`B2`/`M2`/`M3`/`M7`. Localized via equation-aware piecewise-linear prose-anchor Tesseract cropper (`scripts/build_expJ_crop_dataset.py`).
- **Training (`task-3740`, `56m53s`, `0` OOMs, `10.81 GB` peak alloc VRAM, `45.64M` LoRA params = `0.90%`):**
  - Ep 0 (zero-shot): `val_loss=1.2629`, `pos_sym_acc=56.6% (64/113)`, `q_acc=53.3% (8/15)`.
  - **Ep 1 (`best/` saved):** **`val_loss=0.6425`**, `pos_sym_acc=72.6% (82/113)`, **`q_acc=86.7% (13/15)`**.
  - Ep 2: `train_loss=0.5077`, `val_loss=0.6801`, `pos_sym_acc=76.1% (86/113)`, `q_acc=73.3% (11/15)` (kept better-calibrated Ep 1 `best/`).

### Direct Audit — Gaps & Caveats First (`results/expJ_tier0_qlora_eval.json`, `results/expJ_extended_and_cauchy_audit.json`, `results/expJ_cauchy_p25_45_didot.json`)
1. **Threshold-selection & sample-size caveat:** We swept `24` rules on `benchmark_18p` (`N=18` pages, `63` total errors across 6 Witness A baselines). Although `2/2 OR p_b >= 0.60` and `2/2 OR p_a < 0.40` are simple single-parameter rules that behave consistently across BOTH crop engines (`chandra bbox` and `standalone tesseract`) and all 6 baselines, choosing the exact cutoff (`0.60` vs `0.40`) on `18` pages carries modest post-hoc selection variance and should be confirmed on a fresh held-out pack.
2. **NOT safe for autonomous pure-local silent editing on unseen Didot lookalikes (`Cauchy S1 V01 pp. 25–45`):**
   - Although Exp J calibrated well on genuinely ambiguous Didot italic pairs (`18/20` `w/\omega` and `12/14` `v/\nu` escalated) and cleanly resolved `1/I`, `y/\gamma`, `appartenaient/appartiennent`, `\iota/1`, `\partial/\sigma`, direct inspection of the `40/98` resolved calls at `p >= 0.70` (`20 PICK_DOTS`, `20 PICK_CHANDRA`) caught **systematic autonomous-edit errors** on Cauchy-specific Didot lookalikes: `6×` Fraktur `\mathfrak{U}/\mathfrak{V}/\mathfrak{W}` mis-picked as `chandra`'s `v/\omega`, `1×` density `\delta` mis-picked as `\partial`, and `6×` oldstyle zero `0` picked as letter `o`.
   - **Conclusion:** Use Experiment J strictly as a **Tier-0 triage/escalation filter** paired with a Witness A + blind arbiter (never auto-editing Witness A or pure-local outputs silently at `p=0.70`).

### Verified Strictly Blind `benchmark_18p` Results (`1/2-union (dots_i3a_2bands + chandra_i3b_1x)` + Exp J Tier-0)
- **Standalone Tesseract equation-aware cropper (ZERO external VLM bbox dependency):**
  - `ALL_RAW`: `4.69` flags/pg, `48/63 (76.2%)` | `He = 7/8 (2.89 ¢/pg)`, `Ca = 6/7 (3.55 ¢/pg)`.
  - **`2/2 OR p_a < 0.40` (ZERO recall loss):** **`2.06` flags/pg (`-56.1%`)**, **`48/63 (76.2%)`** | `He = 7/8 (87.5%)` at **`1.79 ¢/pg` Batch** (`-0.84¢` vs 2-Frontier `2.63 ¢/pg`), `Ca = 6/7 (85.7%)` at **`2.40 ¢/pg` Batch** (`-0.23¢` vs 2-Frontier), `Hy = 11/13 (84.6%)`, `Opus Low = 11/14 (78.6%)`.
  - **`2/2 OR p_b >= 0.60` (Best standalone production operating point):** **`1.83` flags/pg (`-61.0%`)**, **`47/63 (74.6%)`** | `He = 7/8 (87.5%)` at **`1.69 ¢/pg` Batch** (`-0.94¢` = `-35.7%` vs 2-Frontier; vs paid `Claude Haiku 5.5 at high effort` `4/8 = 50.0%`), `Ca = 6/7 (85.7%)` at **`2.31 ¢/pg` Batch** (`-0.32¢` vs 2-Frontier), `Neon Low 1p = 6/10` at **`2.61 ¢/pg`**, `Hy = 11/13 (84.6%)`, `Opus Low = 11/14 (78.6%)`.
  - `2/2 OR p_a < 0.25`: **`1.50` flags/pg**, `41/63 (65.1%)` | `He = 6/8` (`1.55 ¢/pg`), `Ca = 5/7` (`2.16 ¢/pg`).
- **`chandra bbox` cropper:**
  - **`2/2 OR p_b >= 0.60`:** **`1.59` flags/pg (`-66.1%`)**, **`46/63 (73.0%)`** | `He = 7/8` at **`1.60 ¢/pg` Batch** (`-1.03¢` = `-39.2%` vs 2-Frontier), `Ca = 6/7` at **`2.21 ¢/pg` Batch** (`-0.42¢` vs 2-Frontier), `Neon Low 1p = 6/10` at **`2.51 ¢/pg`**, `Hy = 11/13`, `Opus Low = 10/14`.
  - `2/2 OR p_a < 0.30`: **`1.39` flags/pg**, `42/63 (66.7%)` | `He = 6/8` (`1.50 ¢/pg`), `Ca = 5/7` (`2.11 ¢/pg`).
- **Per-error visual verification:** On `n_dis=1` Frontier errors that every frontier model auto-corrected, Exp J scored `B2_p573` `iudichiamo` (`p_b=0.870–0.883`), `B2_p044` `sistemo` (`p_b=0.604–0.634`), `B2_p274` stray `,` (`p_b=0.947`), `B2_p246` stray `^` (`p_b=0.759–0.789`), `M2_p051` `Null` (`p_b=0.905–0.921`), and cleanly abstained (`p_u=0.852`) when `chandra bbox` missed `B2_p115` while `localize_strip` landed on the line (`p_b=0.807`).

### Unattended Bulk Ex-Euler Corpus OCR Launched (`task-3780`, Daemon)
- Launched `scripts/run_corpus_queue.py --queue results/corpus_ocr/QUEUE_4LANG_PRODUCTION.json` (`59/59` verified non-quarantined ex-Euler volumes, BF16-merged `dots_i3a_2bands`, starting at `Cauchy_S1_V02_dots_i3a_2bands`).
- **Sibling independent audit (`d144e497`, `19:10Z`):** Zero-leakage PASS confirmed on `benchmark_18p` (`B2`, `M2`, `M3`, `M7`) and `Cauchy`; all `benchmark_18p` numbers verified verbatim. **Provenance guard:** `data/expJ_disagreement_crops/train.json` includes `HE_local` (`67` crops) and `ABEL_local` (`57` crops) — **never evaluate Experiment J on `val_hecke20` or `val_abel30`**; restrict fresh held-out Exp J validation strictly to unseen works (e.g. `Cauchy`, `Lagrange`, `Sylvester`, or new unseen pages).


---

## Iteration 13 Self-Check (`2026-12-26 20:32Z`)

- **GPU Production Queue (`task-3780`, `QUEUE_4LANG_PRODUCTION.json` `1/59`, `Cauchy_S1_V02_dots_i3a_2bands`):**
  - Progress: **`155 / 412` pages done** (`9` blanks skipped, `32.95 s/nonblank`, `7.66 GB` peak alloc VRAM, `40°C`, `51 W`, ETA `~141 min` for S1 Vol. 2 completion -> auto-advances to `Cauchy_S1_V03`).
  - Anomaly rate: **`3 / 155` (`1.9%`)** — `p0001` & `p0003` dark cover/endpaper scans (`SHORT_ON_INK`) and `1` real page loop (`p0138`, `\qquad` repetition hitting `2174 tok`).
  - **Direct 1:1 visual audit of `Cauchy_S1_V02/dots_i3a_2bands/pages/p0150.tex` vs JP2 scan (`p. 136`, *Mémoire sur la Polarisation Rectiligne*):** **`0` substantive prose or math errors** across all `7` displayed equations `(125)–(131)`, cleanly stripping the running header and accurately distinguishing Fraktur `\mathfrak{A}, \mathfrak{B}, \mathfrak{C}`, Greek `\Omega^2`, `2 \frac{QR}{P}` in `(126)` vs `\frac{2QR}{P}` in `(127)` (only minor diff: omitted trailing comma at end of `(125)` and `(131)`).
  - **Bug fix applied for Volume `2/59+`:** `p0138`'s `\qquad` loop bypassed our period-1 identical-token stopper because `\qquad` spans multiple BPE tokens; upgraded `generate_one` in `scripts/expC_finetune_cayley_ocr.py` to detect period `1..4` repeating token loops (`16×` consecutive) — takes effect automatically starting `Cauchy_S1_V03` without interrupting `S1_V02`.
- **Disk check:** `C:` `142.7 GB` free (down ~`27 GB` over 2h from external system/sibling activity; our `.tex` outputs are `< 2 MB`), `F:` `259.0 GB` free. Keep bulk downloads off `C:`.


---

## Standing Governance, License & Repo Sync Update (`2026-12-26 21:20Z`, synced with `d144e497`)

1. **Public GitHub Repo Live:** `https://github.com/KokunoYumeto/historical-math-ocr-models` (local clone: `C:\Users\Floris\Documents\historical-math-ocr-models`), Release `v0.1.0-models` carrying all 7 trained adapters (`expI3a`, `expI3b`, `expJ`, `expI1`, `expI2`, `expC1`, `expC2`) with `SHA256SUMS.txt` and verbatim upstream licenses.
   - **Sync protocol:** After every major milestone / new adapter / completed batch of corpus volumes, run `python C:\Users\Floris\Documents\historical-math-ocr-models\scripts\sync_from_lab.py` (`--package-releases` when new adapters exist), update `STATUS.md`, commit, and `git push origin main`. NEVER commit raw scans, `data/`, `.safetensors`, base HF weights, or Hecke (`d. 1947`) raw text/crops.
2. **CRITICAL LICENSE ISOLATION — `chandra-ocr-2` (`Modified AI PUBS OpenRAIL-M`):**
   - Section 8 applies Share-Alike to both **Derivatives AND Outputs**; Attachment A restricts commercial use (`>\$2M` revenue/funding or competing services; personal/research use permitted).
   - **Safe & permissive assets:** Bulk production queue `QUEUE_4LANG_PRODUCTION.json` runs **`dots_i3a_2bands` (`dots.mocr` = MIT)** and Tier-0 verifier **`expJ`** runs **`Qwen3-VL-8B-Instruct` (Apache-2.0)** — zero OpenRAIL-M contamination.
   - **Isolation rule:** Keep `chandra-ocr-2` (`expI2`, `expI3b`) strictly isolated from `CC0-1.0` text release pipelines (use only for internal research / diff-flagging where its text is not copied into `CC0-1.0` outputs). Next research target after `Cauchy_S1_V02` completes: train a **100% permissive (`MIT`/`Apache-2.0`) 2nd OCR architecture (`expI3c`)** so the full 2-architecture + Tier-0 stack is `MIT + Apache-2.0` end-to-end!
3. **Strict Ex-Euler AND Ex-Germain Rule:** Added `"germain"` to `QUARANTINE_SUBSTRINGS` in `scripts/corpus_worker.py` (`Commutator-IO/euler-project` covers 855 Euler works `CC0-1.0` and `Commutator-IO/germain-project` covers Sophie Germain `CC0-1.0`).


---

## Local Workflow Clarification (`2026-12-26 21:53Z`, from Floris via `d144e497`)
- **Exclude from public uploads:** Raw provider-encrypted internal thinking traces and raw agent rollout dumps (`transcript.jsonl`, `transcript_full.jsonl`, encrypted thinking/signature blobs), plus `Circulation.tsv` privacy-held leaves, third-party copyrighted prose, `CC BY-NC-ND`/anti-TDM works, secrets, and `OpenRAIL-M` outputs.
- **Explicitly ALLOWED for local workflows, node-evolution datasets, and public CC0 curation (once cleared of the exclusions above):** Visible written mathematical outputs, review debates, inter-agent discussions, notes, and node-evolution lineages written to disk (human-heuristic reasoning trails showing how mathematical nodes evolved — do NOT over-filter these under a Frontier-ToS misreading; keep public GitHub READMEs as-is).
- **Three-tier rollout clarification (`21:56Z`, via `d144e497`, no public README edits):** (1) Never upload provider-encrypted internal thinking blobs (`thoughtSignature`/`encrypted_content`); (2) never upload raw uncurated `transcript.jsonl`/`transcript_full.jsonl` files online; (3) reading the non-encrypted external parts of local rollout transcripts locally as an extraction source ("courtroom scribe": visible user/agent messages, inter-agent debates, tool actions) is **100% permitted** — extract, scrub encrypted blobs/PII/paths/secrets/copyright/`Circulation.tsv`/`OpenRAIL-M`, and curate clean linear `conference_thread_turn` records for Stage 0 gating (`stage0_rights_gate.py` already blocks raw dumps & encrypted blobs from entering `public_cc0_safe.jsonl` directly while permitting curated extracted outputs).


---

## Iteration 14 Self-Check & 2nd Full Ex-Euler Volume Complete (`2026-12-26 22:34Z`)

- **COMPLETED & VERIFIED — Cauchy *Œuvres* S1 Vol. 2 (`Cauchy_S1_V02_dots_i3a_2bands`, `dots.mocr` MIT BF16-merged, `$0` API cost):**
  - **`412 / 412` `.tex` files verified on disk** (`398` non-blank + `14` blanks; `178.7 min`, `26.39 s/nonblank`, `7.66 GB` peak alloc VRAM, `"completed": true` flushed cleanly).
  - Anomaly rate: **`8 / 412` (`1.9%`)** — `3` cover/back-endpaper `SHORT_ON_INK` (`p0001`, `p0003`, `p0408`) + `4` content loops (`p0138`, `p0178`, `p0236`, `p0271`) + `1` back-cover (`p0409`).
  - **2nd independent 1:1 visual audit (`p0300.tex` vs JP2 scan, p. 286 *Mémoire sur le Calcul Intégral*):** **`0` errors of any kind** (`0` prose, `0` math, `0` italic `\emph{...}`, `0` punctuation diffs; preserved `OABCD\ldots HK` vs `OABC\ldots HK` and `\ldots.` faithfully). Together with `p0150` (`0` substantive errors across Fraktur `\mathfrak{A},\mathfrak{B},\mathfrak{C}` and `(125)–(131)`), 2/2 visual audits passed cleanly.
  - **Total verified full ex-Euler volumes transcribed locally at `$0`:** **`2` volumes (`948` pages: `Cauchy S1 V01` `536` pp. + `Cauchy S1 V02` `412` pp.)**, plus **`72 / 476` pages of `Cauchy S1 V03`** already saved on disk (`20.33 s/nonblank`, `0` anomalies across `pp. 11–72`, cleanly paused to take the planned GPU helper-training slots and resumes from `p0073` with `0` lost pages).
- **Disk check:** `C:` `138.7 GB` free, `F:` `241.3 GB` free.
- **Next GPU slots launching now (per `GPU_LOCK.json`):**
  1. **Sort/Tag Pilot #1 (`Qwen/Qwen3-14B` Apache-2.0 4-bit NF4 QLoRA, ~`50–60 min`):** Zero-shot vs QLoRA on strictly entity-disjoint `Fable Hunch Lineages` (`1,608` verified CC0 records across 7 orthogonal axes) + tagging first `400` Stage 0 `public_cc0_safe` starter corpus chunks.
  2. Immediately after auditing Sort/Tag Pilot #1 -> **Experiment I3c (`phxember/Uni-MuMER-Qwen3.5-4B` Apache-2.0 4-language QLoRA on `1,696` leak-free pages)** -> resume `QUEUE_4LANG_PRODUCTION.json` (`Cauchy_S1_V03 p0073+`).


---

## INCIDENT & PERMANENT SAFETY FIX: Shared WDDM Display-GPU TDR Crash (`2026-12-26 22:50:06Z` / `23:50:06 CET`)

- **Root cause (verified directly in Windows `System` Event Log + forensic audit from `6fea0dd9`):**
  - `sort_tag_pilot1.py` (`Qwen3-14B` 4-bit NF4 QLoRA, `batch_size=8` prefill, `max_length=1536`, fp32 `AdamW`, no `set_per_process_memory_fraction` cap, normal priority) allocated `13.66 GiB` on top of `~1.7–3.1 GiB` Windows desktop/browser/Antigravity baseline, pushing total VRAM to **`15,267 / 16,376 MiB (93.2%)`** and spilling into WDDM shared system RAM PCIe thrashing.
  - Triggered **`nvlddmkm` Event ID `153`** twice at `23:50:06 CET` and hung/crashed `Antigravity.exe` (`Application Hang` Event `1002` at `23:50:09 CET`), causing the `22:50:31Z` server restart.
- **Immediate action taken (`22:55Z`):**
  - Killed `task-4005` immediately; verified `0` CUDA python workers and clean desktop baseline VRAM (`1,634 / 16,376 MiB`, `42°C`). Released `GPU_LOCK.json` to `IDLE`.
- **Permanent engineering fix (`scripts/wddm_gpu_guard.py` — enforced on EVERY CUDA script going forward):**
  1. Hard WDDM ceiling: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128` + live `nvidia-smi` baseline check + `torch.cuda.set_per_process_memory_fraction(...)` capping worker VRAM to `<= 9.0–9.5 GiB` so total GPU VRAM stays `<= 12.0–12.2 GiB` (`<= 75%`, leaving `>= 4.0 GiB` free for Windows WDDM `dwm.exe` + desktop/browsers).
  2. `BELOW_NORMAL_PRIORITY_CLASS` (`0x00004000`) + brief inter-step desktop yields (`wddm_yield(0.08)`) + `bitsandbytes.optim.PagedAdamW8bit` (never fp32 `AdamW`) + `gradient_checkpointing_kwargs={"use_reentrant": False}`.
  3. **Right-size Sort/Tag Pilot #1:** Stop running `Qwen3-14B` QLoRA on this live 16 GB WDDM desktop GPU; switch Sort/Tag Pilot #1 to **`Qwen/Qwen3-4B` (`Apache-2.0`, 4-bit NF4, ~`5–6 GiB` peak VRAM -> total GPU ~`7–8.5 GiB`, leaving `>= 7.5 GiB` free!)** downloaded to `F:` (`241 GB` free, `0` bytes on `C:`), with `max_length <= 1024`, `batch_size=1` train, `batch_size <= 2` eval, and `PagedAdamW8bit`.


---

## Experiment I3c Launched: 100% Permissive `Apache-2.0` 2nd OCR Architecture (`lightonai/LightOnOCR-3-4B` 4-Language QLoRA, `2026-12-26 23:14Z`)

- **Base-model selection finding:** `phxember/Uni-MuMER-Qwen3.5-4B` (single-expression HMER) failed forward pass because its saved `tokenizer.json` maps `<|image_pad|>` to token ID `5` instead of `config.image_token_id = 248056`. Switched to **`lightonai/LightOnOCR-3-4B`** (**`Apache-2.0`**, full-page document OCR on the exact same `Qwen3_5ForConditionalGeneration` 32-layer + 24-ViT hybrid backbone as `chandra-ocr-2`; verified `cfg.image_token_id = tok = proc = 248056`, `18/18` clean zero-shot pages).
- **Training run (`task-4077`, `runs/expI3c_lighton3_4lang_qlora`, `1,696` leak-free DE+IT+EN+FR pages, `r=32`, `69.60M` trainable params = `2.62%`):**
  - **Epoch 0 unseen 77-page 4-language val loss: `0.1651`** (starting lower than both `dots_i3a` `0.2074` and `chandra_i3b` `0.2195` before any gradient steps!).
  - **WDDM shared-GPU safety verified live:** `prio_below_normal=True`, `worker_cap=9500 MiB (frac=0.580)`, `PagedAdamW8bit`, `use_reentrant=False`, `wddm_yield(0.06)`, live `nvidia-smi` during Epoch 1 backward pass = **`11,903 / 16,376 MiB` (`72.7% <= 75%`, `4.47 GiB` free for Windows WDDM, `53°C`, `125 W`)**.
- **Disk check:** `C:` `133.9 GB` free, `F:` `225.7 GB` free.


---

## Self-Check (`2026-12-27 01:14Z`, Iteration 2)

- **Experiment I3c (`task-4077`, `lightonai/LightOnOCR-3-4B` `Apache-2.0`, 4-bit NF4 QLoRA, `1,696` 4-language pages):**
  - **Epoch 1 COMPLETE (`7,157.8s`, `ooms=0`, `skipped=4`):** `train_loss = 0.0502`, unseen 77-page 4-language **`val_loss = 0.0355`** (`best/` saved — already beating `chandra_i3b` OpenRAIL-M's Epoch 1 `0.0369` and `dots_i3a`'s Epoch 2 `0.0403`, heading into Epoch 2 now!).
  - **WDDM shared-GPU safety verified:** Peak worker VRAM `7.78 / 9.96 GB`, live total VRAM `9,227 / 16,376 MiB` (`56.3%`, `7.15 GiB` free for Windows WDDM, `50°C`), **`0`** `nvlddmkm` Event 153 errors.
- **Sort/Tag Pilot #1 prep complete:** `Qwen/Qwen3-4B` (`Apache-2.0`, `3` shards, `8.04 GB`) downloaded cleanly onto `F:\user\Documents\ag_reader\gemini\hf_models\Qwen__Qwen3-4B` (`0` bytes on `C:`), ready to run immediately after `task-4077` finishes (`~04:15Z`), followed by resuming `QUEUE_4LANG_PRODUCTION.json` (`Cauchy_S1_V03 p0073+`).
- **Disk:** `C:` `117.0 GB` free, `F:` `175.3 GB` free.


---

## Self-Check (`2026-12-27 03:14Z`, Iteration 3)

- **Experiment I3c (`task-4077`, `lightonai/LightOnOCR-3-4B` `Apache-2.0` 4-language QLoRA):**
  - Progress: Epoch 2 at **`1,225 / 1,696` (`step 729`)**, train loss down to `0.0117–0.0181`, **`0` OOMs**, worker VRAM capped stably at `7.79 / 9.96 GB`.
  - Live WDDM telemetry: **`11,424 / 16,376 MiB` (`69.8% <= 75%`, `4.95 GiB` free for Windows WDDM, `63°C`, `99%` util)** — `0` driver resets across 4+ hours of training.
  - ETA: Epoch 2 training finishes `~04:00Z`, blind `benchmark_18p` (1x + 2bands) + `val_hecke20` completes `~04:45Z`.
- **Production automation upgraded (pure CPU):** Wired `d144e497`'s `CC0-1.0` zero-VRAM CPU Specialist CNN auditor (`vision-cnns/specialist_kit/audit_transcribed_volume.py`) as a non-blocking `BELOW_NORMAL` post-volume hook in `scripts/run_corpus_queue.py` (`--workers 4 --threads 6`, `--didot-0o` on French volumes).
- **Disk headroom alert (external usage):** `C:` `67.5 GB` free, `F:` `90.5 GB` free (down from `117 / 175 GB` 2h ago from external activity; keep zero bulk downloads from this session).


---

## Self-Check (`2026-12-27 05:14Z`, Iteration 4)

- **Experiment I3c (`task-4077`, `lightonai/LightOnOCR-3-4B` `Apache-2.0`, 4-bit NF4 QLoRA, `1,696` leak-free 4-language pages):**
  - **TRAINING COMPLETE (`16,261.6s = 4h31m`, `0` OOMs, `7.79 GB` peak alloc VRAM, `0` `nvlddmkm` errors):**
    - Unseen 77-page 4-language `val_loss`: `0.1651` (Ep 0) → `0.0355` (Ep 1) → `0.0336` (Ep 1.5) → **`0.0331`** (Ep 2 `best/` — **new all-time project record**, beating `chandra_i3b` Modified OpenRAIL-M's `0.0349` and `dots_i3a`'s `0.0403` under 100% permissive **`Apache-2.0`**!).
  - **Preliminary blind `benchmark_18p` `1x` (`eval_bench18_1x/eval_raw.txt`):**
    - **`41` raw diffs vs gold (`2.28 / pg`, tying our all-time `2bands` single-model record on full-page `1x`!)**, clean control **`B2_p004 = 0`**, `vs helium_low_1_P1 = 2.28/pg` (`1.86 ¢/pg` Batch), `vs carbon_low_2 = 2.33/pg` (`2.54 ¢/pg` Batch — below 2-Frontier `2.63 ¢/pg` as a single free local model!), caught `B2_p232: b_{lk} = True`, `\Sperr = 7` (full brace-balanced FP audit & 100% permissive `dots_i3a + lighton3_i3c + expJ` cascade audit queued immediately upon `task-4077` exit).
  - Currently at `eval_bench18_2bands` `17/18` (`M3_p313` remaining, then `eval_hecke20` `20` pp. -> ~`25 min` left; live VRAM `7,913 / 16,376 MiB = 48.3%`, `43°C`).
- **Disk headroom warning (external activity):** `C:` `40.0 GB` free, `F:` `30.4 GB` free (down sharply from external disk activity; zero large downloads permitted from this session).


---

## Experiment I3c COMPLETE: 100% Permissive `Apache-2.0` 2nd OCR Architecture (`lightonai/LightOnOCR-3-4B` 4-Language QLoRA, `2026-12-27 06:11Z`)

### Training Telemetry (`runs/expI3c_lighton3_4lang_qlora/best`, `task-4077`)
- **Base model & license:** `lightonai/LightOnOCR-3-4B` (**`Apache-2.0`**, zero OpenRAIL-M restrictions; `Qwen3_5ForConditionalGeneration`, 4-bit NF4 QLoRA, `r=32`, `69.60M` trainable params = `2.62%`).
- **Runtime & WDDM safety:** `4h 31m` training (`16,261.6s`), `6h 56m` total incl. blind evals (`rc=0`), **`0` OOMs**, **`7.79 GB` peak alloc VRAM**, `BELOW_NORMAL_PRIORITY_CLASS`, `PagedAdamW8bit`, `use_reentrant=False`, `0` `nvlddmkm` driver resets.
- **Unseen 77-page 4-language `val_loss`:** `0.1651` (Ep 0) → `0.0355` (Ep 1) → `0.0336` (Ep 1.5) → **`0.0331`** (Ep 2 `best/` — **all-time lowest across all experiments**, beating `chandra_i3b` Modified OpenRAIL-M `0.0349` and `dots_i3a` `0.0403`).

### Direct Audit — Gaps First, Then Verified Records (`results/expI3c_permissive_pair_audit.json`, `results/expI3c_permissive_tier0_audit.json`)
1. **Gaps verified directly on primary files:**
   - **Native `\Sperr` FPs on `lighton3_i3c_1x`:** `4/7` exact + `4` FPs (`M3_p312` `Taylor`, `B2_p548` `Enneper`, `M2_p052` `S. Kantor`, `J. Schur`); `2bands` had `5/7` exact + `1` FP (`S. Kantor`), but worse raw diffs (`2.83/pg` vs `1x` `2.28/pg`). Use `lighton3_i3c` in **`1x`** mode, and keep `dots_i1` / `cv_sperrdruck_detector.py` for German `\Sperr`.
   - **Existing `expJ` Tier-0 filter (`Qwen3-VL-8B` QLoRA) loses `-9` errors on `dots_i3a + lighton3_i3c_1x`:** At `2/2 OR p_a < 0.40` (`standalone tesseract`), `expJ` cuts flags `-54%` (`4.12 → 1.90/pg`; `Helium 5/8` at `1.67 ¢/pg`, `Carbon 5/7` at `2.33 ¢/pg`), **but 6-baseline recall drops `50/63 (79.4%) → 41/63 (65.1%)`** because `expJ` dismissed `9` subtle single-model math/subscript catches uniquely found by `lighton3_i3c_1x` (`p_a >= 0.55`).
   - **4-bit `1x` inference speed:** `~105 s/pg` in 4-bit (needs BF16 merge or dedicated witness-B slot for bulk use; `dots_i3a_2bands` remains our fast `20–26 s/pg` bulk producer).
2. **Verified zero-leakage records (100% permissive `MIT + Apache-2.0`, ZERO OpenRAIL-M):**
   - **Completely unseen German author (`val_hecke20`):** **`12` total diffs = `0.60` diffs/pg**, **`14/20 (70.0%)` pages at `0` diffs** (incl. `de_HE_p144 = 0`), **`17/20 (85.0%)` at `≤ 1` diff** — beating `chandra_i3b` OpenRAIL-M (`0.95/pg`, `12/20` at `0`) by `-37%` and `dots_i3a` (`2.15/pg`) by `3.6×`!
   - **New single-model `benchmark_18p` recall record (`lighton3_i3c_1x`, `Apache-2.0`):** **`41` raw diffs vs gold (`2.28/pg`, `B2_p004 = 0`, `0/18` outliers)**, **`44 / 63 (69.8%)`** recall across all 6 Frontier Witness A baselines (`Helium Low 1p = 1.86 ¢/pg`, `Carbon Low 2p = 2.54 ¢/pg` Batch — below 2-Frontier `2.63 ¢/pg` as a single free local model!).
   - **100% permissive 2-arch `1/2-union (dots_i3a_2bands [MIT] + lighton3_i3c_1x [Apache-2.0])`:** **`50 / 63 (79.4%)` — EXACTLY TYING paid `Claude Haiku 5.5 at high effort` (`50/63 = 79.4%`)** across all 6 baselines (`9/11` Neon 2p, `8/10` Neon 1p, `5/8` Helium 1p at `2.60 ¢/pg` raw, `11/13` Hydrogen 2p beating Haiku `9/13`, `12/14` Opus Low, `5/7` Carbon 2p) at `4.12` raw flags/pg, and **all-time lowest pure-local shared residual errors: `12` (`0.67/pg`)** (`3.28` inter-diffs/pg) with zero OpenRAIL-M taint!


---

## Self-Check (`2026-12-27 07:14Z`, Iteration 5)

- **Public Hub Sync Complete (`06:13Z`):** Pushed commit `99f0d85` and published Release `v0.3.0-expI3c-apache2` (`expI3c_lighton3_4lang_qlora.zip`, `278.5 MB`, `Apache-2.0`) to `KokunoYumeto/open-weights-research-helpers`, updating `README.md` top plain-English capability summary, `STATUS.md`, `wddm_gpu_guard.py`, and `sort-tag/`; synced both `d144e497` and `6fea0dd9`.
- **Active GPU (`task-4181`, WDDM-safe Sort/Tag Pilot #1 — `Qwen/Qwen3-4B` `Apache-2.0` 4-bit NF4 QLoRA):**
  - **Zero-Shot baseline (`223` entity-disjoint val items):** `overall_micro_f1 = 0.1933`, `mean_axis_f1 = 0.2102`, `parse_ok = 69.1%` (`domain = 0.453`, `check = 0.286`, `epistemic = 0.186`, `verdict = 0.173`, `role = 0.134`, `stage = 0.132`, `training = 0.107`).
  - **Epoch 1 training complete (`1,373` train records, `19.6 min`, `33.03M` trainable = `1.48%`, `0` OOMs, `4.69 GB` peak alloc VRAM):** training CE loss plunged `0.6091 → 0.2441 → 0.1510 → 0.0419`.
  - **Epoch 1 val running now:** `parse_ok` already jumped to **`100.0%` (`60/60`)**! Caught minor eval slowdown (`use_cache=False` inherited from `prepare_model_for_kbit_training` during `generate()`); patched `sort_tag_pilot1.py` on disk for future runs (`use_cache=True` in eval) without interrupting live `task-4181` (ETA `~09:05Z`).
  - **Live WDDM telemetry:** **`7,609 / 16,376 MiB` (`46.5%` total VRAM, `8.77 GiB` free for Windows WDDM, `54°C`, `37 W`)** — zero driver resets.
- **Disk check:** `C:` `83.2 GB` free (recovered from `40 GB`), `F:` `28.9 GB` free.
- **Next action queued immediately on `task-4181` exit:** Audit `sort_tag_pilot1_audit.json` + sample tagged `public_cc0_safe` chunks, update `README.md` + sync `sort-tag` release to `KokunoYumeto/open-weights-research-helpers`, and **immediately resume WDDM-guarded 59-volume `QUEUE_4LANG_PRODUCTION.json` (`Cauchy_S1_V03 p0073+` + auto post-vol `CC0-1.0` CPU Specialist CNN audit)** per Floris's standing directive.


---

## Self-Check (`2026-12-27 09:14Z`, Iteration 6)

- **Active GPU (`task-4181`, WDDM-safe Sort/Tag Pilot #1 — `Qwen/Qwen3-4B` `Apache-2.0` 4-bit NF4 QLoRA):**
  - **Training & Held-Out Entity-Disjoint Evaluation COMPLETE (`1,373` train / `223` unseen val across `183` disjoint groups, `0` OOMs, `4.69 GB` peak training VRAM, `0` WDDM driver resets):**
    - Zero-Shot `Qwen3-4B`: `overall_micro_f1 = 0.1933`, `mean_axis_f1 = 0.2102`, `parse_ok = 69.1%`.
    - **Fine-Tuned `Qwen3-4B` QLoRA (`Ep 2`, `best/` saved):** **`overall_micro_f1 = 0.8836` (`+69.0 pp`)**, **`mean_axis_f1 = 0.8678` (`+65.8 pp`)**, `parse_ok = 95.1% (212/223)`:
      - `role: 0.944` (exact `91.0%`), `stage: 0.942` (exact `89.2%`), `epistemic: 0.915` (exact `89.2%`), `training: 0.907` (exact `79.8%`), `verdict: 0.892` (exact `87.0%`), `check: 0.745` (exact `72.7%`), `domain: 0.731` (exact `71.3%`).
  - **Public CC0 Starter Corpus Tagging IN PROGRESS (`200 / 400`, `~25–30 min` left):** Live `nvidia-smi` = **`6,844 / 16,376 MiB` (`41.8%` total VRAM, `9.53 GiB` free for Windows WDDM, `41°C`, `30.9 W`)**.
- **Disk check:** `C:` `83.2 GB` free, `F:` `30.4 GB` free.
- **Next actions queued immediately upon `task-4181` completion (~`09:40Z`):** (1) Direct OOD spot-check of `tagged_public_cc0_v1.jsonl` + inspect the `11` Ep-2 JSON parse misses; (2) **immediately launch WDDM-guarded 59-volume `QUEUE_4LANG_PRODUCTION.json` (`Cauchy_S1_V03 p0073+` + auto post-vol `CC0-1.0` CPU Specialist CNN audit)** per Floris's standing directive; (3) package & publish `sort_tag_pilot1_qwen3_4b_qlora` (`Apache-2.0`) + update `README.md` top plain-English capability summary on `KokunoYumeto/open-weights-research-helpers`.


---

## Sort/Tag Pilot #1 COMPLETE & OOD Audited (`Qwen/Qwen3-4B` `Apache-2.0` 4-bit QLoRA, `2026-12-27 09:47Z`)

### Training & WDDM Telemetry (`runs/sort_tag_pilot1_qwen3_4b_qlora/best`, `task-4181`)
- **Base & config:** `Qwen/Qwen3-4B` (**`Apache-2.0`**), 4-bit NF4 QLoRA (`r=16`, `33.03M` trainable = `1.48%`), `PagedAdamW8bit`, `use_reentrant=False`, `max_length=1024`, `BELOW_NORMAL_PRIORITY_CLASS`, `worker_cap=8500 MiB`.
- **Runtime & WDDM safety:** `3h 35m` total (`1,373` train / `223` unseen entity-disjoint val across `183` groups + `400` public CC0 chunks), **`0` OOMs**, **`5.04 GB` peak training VRAM**, live total VRAM **`6,844–7,609 / 16,376 MiB (42–47%)`**, `0` `nvlddmkm` events.

### Direct Audit — Gaps & OOD Failure First, Then In-Domain Verified Gain
1. **CRITICAL OOD FAILURE CAUGHT ON `tomes_superstructure_tsv` (`data/sort_tag_stage0_v1/tagged_public_cc0_v1.jsonl`, `400` Stage 0 `public_cc0_safe` chunks):**
   - Because all `1,373` training rows in `Fable Hunch Lineages` were mathematical claim/audit lineages (with **0** training examples of `verdict:not_applicable_ops_record`, `epistemic:status_or_inventory_record`, or `domain:project_ops_governance`), Pilot #1 **collapsed to training priors on OOD inventory TSVs**: predicting `stage:6_audit_catch` on `352/353` parsed chunks, `verdict:proved_as_stated` on `224/353`, and `check:T1_targeted_proof_check` on `231/353` (even on `ours_total=0` bibliography rows like `bakalov-kirillov-2000` and `SGA3_EN_1970_ONLY_FINISH`).
   - OOD JSON `parse_ok` was `353/400 (88.2%)` (`47` truncated/empty JSONs at `max_new_tokens=160`). Mathematical topic routing partially transferred (e.g., `SER_ALPOGE_II_L_FUNCTIONS_papers -> domain:moonshine_l_functions`, `SP84_C13_149 -> domain:anabelian_sections`), **but Pilot #1 MUST NOT be used for OOD ops/inventory tagging until Pilot #2 adds ops/inventory & `conference_thread_turn` training examples + raises `max_new_tokens=220` + restores `use_cache=True` in eval!**
2. **Verified In-Domain Entity-Disjoint Gain (`223` unseen val items across `183` disjoint groups, `0` label keys in prompt):**
   - Zero-Shot `Qwen3-4B`: `overall_micro_f1 = 0.1933`, `mean_axis_f1 = 0.2102`, `parse_ok = 69.1%`.
   - **Fine-Tuned `Qwen3-4B` QLoRA (`Ep 2`, `best/`):** **`overall_micro_f1 = 0.8836` (`+69.0 pp`)**, **`mean_axis_f1 = 0.8678` (`+65.8 pp`)**, `parse_ok = 95.1% (212/223)`:
     - `role: 0.944` (`exact 91.0%`), `stage: 0.942` (`exact 89.2%`), `epistemic: 0.915` (`exact 89.2%`), `training: 0.907` (`exact 79.8%`), `verdict: 0.892` (`exact 87.0%`), `check: 0.745` (`exact 72.7%`), `domain: 0.731` (`exact 71.3%`).
- **Immediate GPU Handover (`task-4229`, daemon, `0` idle GPU time):** Resumed WDDM-guarded 59-volume `QUEUE_4LANG_PRODUCTION.json` (`Cauchy_S1_V03 p0073+`, `dots_i3a_2bands` MIT, `prio_below_normal=True`, `worker_cap=9500 MiB`, auto post-volume `CC0-1.0` CPU Specialist CNN audit).
