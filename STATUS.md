# Live Status & Working Notes

**Last synchronized:** 2026-12-26 22:20 CET (audited by `Gemini 4 Neon at extra high effort`)

## 1. What Currently Works Well (Verified on Primary Artifacts)
- **4-Language Single-Model Local Groundwork (`expI3a_dots_4lang_lora`, `dots.mocr` 3B, MIT):**
  - BF16-merged `2bands` (`1600px`) runs at **`~17.5–20.7 s/pg`** in `~7.4–7.7 GB` VRAM (`0/18` outliers on `benchmark_18p`, `40/63 = 63.5%` recall across 6 Frontier Witness A baselines).
  - First full ex-Euler volume transcribed locally at `$0` API cost: **Cauchy *Œuvres* S1 Vol. 1** (`536/536` `.tex` pages verified on disk; `5/515` leader-line `\ldots` loops, fixed via 32-token early-stop guard for subsequent volumes).
- **German *Sperrdruck* (`\Sperr{...}`) Directly From Pixels (`expI1_dots_multiauthor_19c_lora`, MIT):**
  - **`7/7 = 100.0%` exact phrase match, `0` FPs** across all 18 benchmark pages (verified with brace-balanced parsing across all 18 files), outperforming both paid `Claude Haiku 5.5 at high effort` (`3/7`) and frontier Gemini models (`0/7`).
- **Cross-Architecture Complementarity (`expI3a` + `expI3b` `chandra-ocr-2` 5.3B QLoRA):**
  - `chandra_i3b` achieved **`0.95` diffs/pg (`12/20` at `0` diffs, `16/20` at `≤ 1`)** on completely unseen German author `val_hecke20` (fixing `de_HE_p144 = 0` where `dots_i1`/`dots_i3a` had `22` Fraktur `\mathfrak{d}` errors).
  - `1/2-union (dots_i3a_2bands + chandra_i3b_1x)` reaches **`48/63 (76.2%)`** recall across all 6 baselines (within 2 errors of paid `Claude Haiku 5.5 at high effort` `50/63 = 79.4%`).
- **Tier-0 Local Disagreement Crop Filter (`expJ_tier0_crop_verifier_qlora`, `Qwen3-VL-8B-Instruct` Apache-2.0):**
  - Standalone Tesseract equation-aware cropper (`2/2 OR p_b >= 0.60`) cuts `1/2-union` arbiter flags **`4.69 → 1.83/pg (-61.0%)`** while retaining **`47/63 (74.6%)`** recall — bringing `Gemini Helium at low effort` 1p + local pair + Exp J + `Gemini 4 Neon at low effort` arbiter down to **`1.69 ¢/pg` Batch** (`7/8 = 87.5%` recall, **`-35.7%`** below 2-Frontier `2.63 ¢/pg`).

## 2. What Does Not Work / Open Issues
- **Do NOT use Exp J for silent autonomous editing:** Cauchy `pp. 25–45` Didot audit caught `6×` Fraktur `\mathfrak{U}/\mathfrak{V}/\mathfrak{W}` flips and `6×` oldstyle `0 → o` flips at `p >= 0.70`. Restrict strictly to Tier-0 escalation filtering.
- **Unseen 1882 French Didot ambiguity floor (`Cauchy` `pp. 25–45`):** 4-language training reduced 2-architecture Cauchy diffs only slightly (`4.81 → 4.67/pg`) because `39/98 (40%)` are 3 visually ambiguous Didot glyphs (`w/\omega`, `\nu/v`, `o/0`).
- **Minkowski Antiqua `\Gamma → I'`:** All `6` `\Gamma → I'` confusions on `M3_p312`/`M3_p313` persist.
- **`chandra-ocr-2` Modified OpenRAIL-M Section 8 Share-Alike / Output clause:** See `LICENSES/CHANDRA_OCR_2_OPENRAIL_M.txt`. Do NOT mix raw `chandra-ocr-2` generated text into `CC0-1.0` editions; keep `dots.mocr` (MIT) as the primary local producer and use `chandra-ocr-2` strictly for research / internal flag detection (or train an Apache-2.0 / MIT second architecture such as `Qwen3-VL` or `LightOnOCR-2` next).
- **Minor worker bug logged:** `corpus_worker.py` flushed `STATUS.json` every 20 pages without a final flush at volume end (`Cauchy S1 V01` showed `done_pages: 520` while `pages/` contained all `536/536` `.tex` files).

## 3. Currently Running Unattended on RTX 4080 SUPER
- **59-volume ex-Euler production queue** ([`results/QUEUE_4LANG_PRODUCTION.json`](results/QUEUE_4LANG_PRODUCTION.json), `dots_i3a_2bands` BF16-merged, `0` quarantined scans, `0` Euler volumes):
  - **Cauchy *Œuvres Complètes*** (S1 Vols. 2–12 + S2 Vols. 1–14; S1 Vol. 1 already done on `dots_i1_2bands`)
  - **Lagrange *Œuvres*** (Vols. 1–14 RGB), **Laplace *Œuvres*** (Vols. 1–14 RGB), **Hermite**, **Picard**, **Fourier** (clean Darboux RGB), **Sylvester Vol. II** (360 DPI RGB), **Möbius I–IV**, **Steiner Vol. II**, **Weierstrass**, **Hilbert**, **Desargues**, **Ramanujan**
- **Explicit Exclusions (Already Covered Externally):**
  - **Leonhard Euler:** Covered by [`Commutator-IO/euler-project`](https://github.com/Commutator-IO/euler-project) (`CC0-1.0`, 855 works `E001–E866` transcribed + Lean 4 proofs in `EulerArchivesProofs`); see [`KokunoYumeto/modern-latex-manuscripts#267`](https://github.com/KokunoYumeto/modern-latex-manuscripts/issues/267).
  - **Sophie Germain:** Covered by [`Commutator-IO/germain-project`](https://github.com/Commutator-IO/germain-project) (`CC0-1.0`).

## 4. Next Planned Experiments
1. **Fresh held-out validation of Exp J thresholds** (outside `benchmark_18p`, `val_hecke20`, and `val_abel30`) on audited Cauchy/Lagrange/Laplace pages to measure real out-of-sample escalation reduction without threshold-selection bias.
2. **Permissively-licensed (`MIT`/`Apache-2.0`) 2nd architecture exploration** (e.g., fine-tuning `Qwen3-VL-8B` or `LightOnOCR` as an OCR Witness B) to eliminate `chandra-ocr-2`'s Modified OpenRAIL-M Section 8 restriction for 100% CC0 downstream editions.
3. **Non-European script pilot readiness:** `19.78 GB` (`32,984+` verified pages across Sanskrit/Devanāgarī, Malayalam palm-leaf, Classical Chinese/Kanbun/Hanmun woodblocks, Arabic/Persian *abjad* MSS, Medieval Hebrew, Ge'ez computus, Maya *Dresden Codex*, Inca OKR, Babylonian CDLI/ORACC) archived locally — tracked in [`KokunoYumeto/modern-latex-manuscripts#268`](https://github.com/KokunoYumeto/modern-latex-manuscripts/issues/268).

## 5. Training Data Copyright Provenance (Zero Copyrighted Material Uploaded)
All `1,696` pages in `multiauthor_19c_v2_4lang/train.json` come from pre-1930 works whose authors died before 1940 (public domain in both the US and the EU including Spain's 80-year rule):
- Niels Henrik Abel (d. 1829; 1881 Sylow/Lie edition) — `370` FR pages
- Luigi Bianchi (d. 1928; *Lezioni* Vol. III, 1909) — `340` IT pages
- Arthur Cayley (d. 1895; *Collected Mathematical Papers* Vol. I, 1889) — `340` EN pages
- Georg Frobenius (d. 1917; papers 1873–1917), Edmund Landau (d. 1938; 1909–1918), Hermann Minkowski (d. 1909; 1896–1910), Ernst Steinitz (d. 1928; 1897–1923) — `646` DE pages
- **Excluded from public upload:** Erich Hecke (d. 1947; *Vorlesungen* 1923, still within Spain's 80-year pre-1987 post-mortem term through 31 Dec 2027) — used locally for unseen-author evaluation (`val_hecke20`) and Exp J crop training (`67` local crops), with zero Hecke text, scans, or crops uploaded to this repository.
