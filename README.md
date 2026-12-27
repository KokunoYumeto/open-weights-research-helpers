# Open-Weights Research Helpers (`RTX 4080 SUPER` Lab)

**Generated under the coordination of Floris Alderliefste.**
Orchestration, dataset engineering, training/gating scripts, and primary-artifact verification by **`Gemini 4 Neon at extra high effort`** (Antigravity sessions `dfca3b07`, `d144e497`, `6fea0dd9`) and **`Claude Opus 5.6 at reasoning effort max`** (Gauss 3-fold digit CNNs); open-weight specialist helper models trained locally on a single NVIDIA RTX 4080 SUPER (16 GB VRAM).

This unified public repository hosts our locally post-trained open-weight helper models, sorting/tagging schemas, reproducible training and evaluation scripts, honest benchmarks, and live operational logs across collaborative multi-agent mathematical research and historical-edition pipelines. Weights are distributed via **[GitHub Releases](https://github.com/KokunoYumeto/open-weights-research-helpers/releases)** (`KokunoYumeto/historical-math-ocr-models` redirects here permanently).

> **Honest framing:** These are **mid-sized, narrow specialist helper models** (0.5M–8B parameters) built to offload repetitive parts of agent workflows—historical print OCR groundwork, zoomed-crop disagreement filtering, numerical table digit checks, and large-scale corpus sorting/tagging. They are not substitutes for independent mathematical proof verification or final critical-edition review. We share the weights, failure modes, and workflow tooling openly so others can inspect or reuse them as-is.
>
> **Strict copyright & privacy boundary:** No copyrighted source texts, raw scans, privacy/circulation-held leaves (`Circulation.tsv`), `CC BY-NC-ND` / anti-TDM works, or non-EU-80-year-cleared texts (e.g., Erich Hecke, d. 1947) are uploaded here. Upstream `Modified OpenRAIL-M` adapters (`chandra-ocr-2`) are strictly isolated from `MIT` / `Apache-2.0` / `CC0-1.0` pipelines.

---

## Plain-English Capability Summary: What These Local Models Can Actually Do Right Now

*(Updated 27 Dec 2026 — honest snapshot without wading through benchmark logs. Full numbers live further down and in [`STATUS.md`](STATUS.md) / [`ocr/LOGBOOK.md`](ocr/LOGBOOK.md).)*

### Already genuinely useful right now
- **Reading 19th-century printed math books into LaTeX at \$0 API cost — now with TWO 100% permissive (`MIT` + `Apache-2.0`) architectures:**
  - **`dots.mocr` 3B (`MIT`, `expI3a`):** Fast bulk workhorse (~20–26 sec/page on one RTX 4080 SUPER). Already transcribed **2 complete volumes of Cauchy's *Œuvres*** (Vol. 1: 536 pp., Vol. 2: 412 pp. = **948 pages**) locally at zero API cost; ~1–2% of pages hit repetition loops and need a quick re-read.
  - **`LightOnOCR-3-4B` (`Apache-2.0`, `expI3c`, [`v0.3.0-expI3c-apache2`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/tag/v0.3.0-expI3c-apache2)):** Our highest-accuracy single local reader and a **full permissive replacement for `chandra-ocr-2` (Modified OpenRAIL-M)**. Reached **`14/20` (70%) completely error-free pages** (`0.60` diffs/page) on a completely unseen German author (Hecke) and **`2.28` diffs/page (`B2_p004 = 0`, `0/18` outliers, `44/63 = 69.8%` recall)** on blind 18-page benchmarks. Paired raw with `dots.mocr` (`MIT`), the 100% permissive pair reaches **`50/63 (79.4%)`** error recall — tying paid `Claude Haiku 5.5 at high effort` with zero OpenRAIL-M restrictions (trade-off: `~105 s/pg` in 4-bit, so `dots.mocr` stays the fast bulk producer while `LightOnOCR-3-4B` serves as the high-accuracy permissive second witness).
- **Spotting German letter-spaced emphasis (*Sperrdruck*, `\Sperr{...}`) straight from page scans:** Our 3-language `dots.mocr` adapter (`expI1`) caught **7/7 exact German spaced-letter phrases with 0 false positives** directly from pixels — something every frontier Gemini model (`0/7`) and paid Claude Haiku (`3/7`) struggled with.
- **Auditing dense numerical tables, accents, turned letters, and stubborn math symbols with tiny `2 MB` specialist CNNs (`vision-cnns/`, [`v0.2.0-vision-cnns`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/tag/v0.2.0-vision-cnns) + [`v0.5.0-vision-cnns-wave2`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/tag/v0.5.0-vision-cnns-wave2)):**
  - **Gauss numerical tables** (Claude Opus 5.6): `99.62%` unseen-page digit accuracy; caught **217 real transcription errors** (125 wrong digits, 92 dropped decimal points) + **37 printer misprints**.
  - **Wave 1 prose/digit/foundry CNNs (`CC0-1.0`, CPU-only, `0 MiB` VRAM):** **`99.70%`** on European acute/grave accents (`é`/`è`/`e`, `100.0%` at `p >= 0.95`; **`9/9 = 100%` precision, `0` FPs** across `48,218` glyphs in `948` Cauchy Vol. 1–2 pages); **`99.39%`** on multi-publisher lining digits & `0/o`, `1/I/l` (`99.96%` at `p >= 0.95`); **`99.0–99.2%`** on `rot180`-trained turned-letter `u`/`n` detection (`0.0052%` FP rate across `38,256` Cauchy glyphs; caught unseen Steinitz `M2_p051: Nnll` at `96.4%`); and a **4m 48s self-supervised Cauchy oldstyle `0` vs `o` CNN** that caught **`24/25`** real math `0→o` errors across Cauchy Vols. 1–2 (`12/12` on unseen `p0028`).
  - **Wave 2 math-symbol & Didot foundry CNNs (`CC0-1.0`, CPU-only, [`v0.5.0-vision-cnns-wave2`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/tag/v0.5.0-vision-cnns-wave2) + [`v0.5.1-cauchy-didot-vw`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/tag/v0.5.1-cauchy-didot-vw)):** **`partial_delta_d_v2`** (`99.18%` at `p >= 0.95`) caught **`6/6` thin `\partial`s** + **`4/4` intact `\delta`s** (`0` FPs) on unseen Cauchy `p0026` and caught a silent `dots.mocr` `\ldots` truncation on `Cauchy V01 p0320` (`0` FPs across `1,434` fraction bars); **`greek_omega_nu_v2`** (`99.30%` at `p >= 0.95`) hit `12/12` unseen German `\omega` + `8/8` unseen English `\nu`; **`cauchy_didot_vw_greek_v1`** (1-ch isolated ink, self-supervised on `Cauchy V01` with zero gold labels) caught **`33 / 33 (100% precision, 0 FPs)`** real `v → \nu` (`17` pp.) and `w → \omega` (`16` pp., `~175` total corruptions) across all `412` strictly unseen `Cauchy S1 V02` pages in `76.5s` CPU; **`gamma_vs_lookalikes_v2`** (`99.18%`) caught `2/6` broken Minkowski `\Gamma'` traps (`0` FPs across `1,726` CCs) — **use strictly inside math mode** (blind prose scanning false-alarms on Italian/French `l'`).
  - **Wave 3 Non-European Specialist CNNs (`CC0-1.0`, CPU-only, [`v0.7.0-vision-cnns-wave3-suanchou`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/tag/v0.7.0-vision-cnns-wave3-suanchou) + [`v0.7.1-vision-cnns-wave3-devanagari`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/tag/v0.7.1-vision-cnns-wave3-devanagari)):** First two non-European specialists in this repo — both trained with zero manual labels and zero Tesseract:
    - **`suanchou_rods_v1`** (Qin Jiushao 1247 CE 600 DPI woodblocks, 20 classes: `zero`, vertical `z1–z9`, horizontal `h1–h9`, `other_hanzi`): **`99.54%` raw / `99.87%` at `p >= 0.95` (`97.8%` cov)** on `1,531` strictly unseen `Juan 7–9` rod digits (`85/85 = 100%` on two visually audited unseen boards, with automatic alternating `z ↔ h` parity checks) and **`97.9%` at `p >= 0.95`** zero-shot on unseen 1248 Li Ye woodblocks.
    - **`devanagari_digits_v1`** (pre-1930 Benares/Bombay Sanskrit mathematical prints, 11 classes: `०–९` + `other_devanagari`): **`99.73%` (`363/364`)** on strictly unseen `Jagannātha 1902`, **`98.80%` (`82/83`, `100%` at `p >= 0.95`)** on a completely unseen 4th publisher (`Bhāskara II 1917`), and **`15/15 (100%)`** inline precision (`0` prose FPs) on an unseen 5th publisher (`Bhāskara II 1911`).
- **Cutting cloud transcription bills by ~36–39% as a free second reader:** Pairing one cheap low-effort cloud reader (`Gemini Helium Low`) with our free local 2-model OCR pair + local zoomed-crop filter (`expJ`) catches **7/8** of the cloud model's real errors (beating paid `Claude Haiku 5.5` at `4/8`) at **`1.60–1.69 ¢/page`** Batch (down from `2.63 ¢/page` for two cloud models).

### Useful in specific cases (with guardrails)
- **Zoomed-crop disagreement filter (`expJ`, `Qwen3-VL-8B` QLoRA):** Useful **strictly as a triage filter** to cut down how many disagreements get sent to a paid visual checker (`61–66%` fewer crops sent while keeping `73–76%` recall). **Not safe for automatic editing** — on 1882 French Cauchy it silently mis-read Fraktur capitals (`\mathfrak{U},\mathfrak{V},\mathfrak{W}`) and oldstyle `0` vs `o`, and its thresholds still need validation on a fresh held-out pack.
- **Pure-local 2-model self-checking (zero cloud OCR reader):** Good for cheap rough bulk drafts (`~1.32 ¢/page` to check disagreements), **not reliable enough alone for final publication** because both local models still miss `~0.7–1.1` shared tricky glyphs per page (e.g., Minkowski serif `\Gamma` vs `I'`).
- **Structured math-lineage sorting & tagging (`sort-tag/`, `Qwen3-4B` QLoRA [`v0.4.0-sort-tag-pilot1`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/tag/v0.4.0-sort-tag-pilot1), `Apache-2.0`):** On structured research-lineage records (strictly unseen entity groups, `223` items), fine-tuning jumped 7-axis orthogonal tagging from `0.193` zero-shot → **`0.884` overall micro-F1** (`role 0.944`, `stage 0.942`, `epistemic 0.915`, `verdict 0.892`, `parse_ok 95.1%`, only `5.0 GB` peak VRAM). **Not safe for general ops/inventory files yet:** direct audit of `400` OOD TSV inventory chunks showed it over-predicts `proved_as_stated` (`224/353`) and `T1_targeted_proof_check` (`231/353`) on plain bibliography/status tables because Pilot #1 training had zero ops-record negatives; Pilot #2 will add ops/inventory & conference-thread examples.
- **`chandra-ocr-2` 5.3B adapters (`expI2`, `expI3b`):** Superseded for permissive pipelines by `expI3c` (`LightOnOCR-3-4B`, `Apache-2.0`, which beats `chandra_i3b` on unseen Hecke `0.60` vs `0.95/pg` and `benchmark_18p` `1x` `44/63` vs `39/63`). Kept isolated under Datalab's Modified OpenRAIL-M license strictly for legacy research comparisons.

### Not reliable / not useful yet
- **General-purpose OOD sorting & tagging of status docs / inventories (`sort-tag/`):** Deterministic CPU rights/privacy/prose filter (`stage0_rights_gate.py`) is live (`3,330` clean public CC0 starter chunks audited), and Pilot #1 (`Qwen3-4B`) works well **in-domain** on structured math lineages (`0.884` F1), **but fails on out-of-distribution ops/inventory tables** (over-predicting `proved_as_stated`/`T1` due to zero ops training negatives). Needs Pilot #2 before automating general project-wide tagging.
- **Local mathematical translation (`translation/`):** Not trained yet (scaffolding only).
- **Full-page non-European OCR (Sanskrit, Arabic/Persian, Classical Chinese prose, Hebrew, Ge'ez, Maya):** `32,984+` primary scan pages are archived locally and our first two non-European specialist CNNs now read Classical Chinese counting-rod woodblock digits (`suanchou_rods_v1`, `99.5–99.9%`) and printed Devanāgarī numerals (`devanagari_digits_v1`, `98.8–99.7%` cross-publisher), **but no local open-weight full-page VLM has been fine-tuned on non-European prose/scripts yet**.
- **Hands-off "zero review" book publishing:** None of these 3B–8B helpers can replace independent checking on ambiguous historical typography (Minkowski `\Gamma`/`I'`, Didot `w`/`\omega` & `v`/`\nu`, band-seam footnotes).

---

## Domain Directory Map

| Directory | Scope | License Boundary | Current Status |
| --- | --- | --- | --- |
| **[`ocr/`](ocr/LOGBOOK.md)** | 19th-century historical mathematics VLM OCR LoRAs & Tier-0 crop escalation verifier | `MIT` (`dots.mocr`), `Apache-2.0` (`LightOnOCR-3-4B`, `Qwen3-VL-8B`), and isolated `Modified OpenRAIL-M` (`chandra-ocr-2`) | **8 adapters live** ([`v0.1.0-models`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/tag/v0.1.0-models) + [`v0.3.0-expI3c-apache2`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/tag/v0.3.0-expI3c-apache2)); 2 full Cauchy vols (`948` pp.) done at `$0` |
| **[`sort-tag/`](sort-tag/README.md)** | Continuous open-weight corpus sorting, orthogonal 8+2-axis tagging (`tags_schema_v2.1.json`), and CC0 training-data curation | `CC0-1.0` scripts/schemas; `Apache-2.0` models (`Qwen3-4B`) | Stage 0 rights/privacy/prose gate live (`3,330` CC0 chunks); **Pilot #1 live** in [`v0.4.0-sort-tag-pilot1`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/tag/v0.4.0-sort-tag-pilot1) (`0.884` F1 in-domain; OOD ops fix queued for Pilot #2) |
| **[`vision-cnns/`](vision-cnns/README.md)** | Lightweight `~2 MB` PyTorch CNNs for table digits, accents, turned letters, foundry confusables, math symbols, counting rods, and Devanāgarī digits | `CC0-1.0` | Gauss digit CNNs (`99.62%`) + **Wave 1 (`v0.2.0`)** + **Wave 2 (`v0.5.0`/`v0.5.1`)** + **Wave 3A *Suanchou* (`v0.7.0`, `99.87%`)** + **Wave 3B Devanāgarī `०–९` (`v0.7.1`, `99.73%` / `98.80%` cross-publisher)** live |
| **[`translation/`](translation/README.md)** | Permissive local mathematical translation helpers (public-domain / ToS-clean pairs only) | `Apache-2.0` / `CC0-1.0` (strictly excluding Frontier-ToS traces) | Scaffolding & rights boundary defined |
| **[`LICENSES/`](LICENSES/)** | Verbatim upstream base-model licenses (`MIT`, `Apache-2.0`, `Modified OpenRAIL-M`) | — | Audited & linked from every model card |

---

## Live OCR Model Registry (Releases [`v0.1.0-models`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/tag/v0.1.0-models) & [`v0.3.0-expI3c-apache2`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/tag/v0.3.0-expI3c-apache2))

| Adapter | Base Model (HuggingFace) | Upstream License | Training Split (Leak-Free) | Verified Zero-Leakage Performance | Release Asset |
| --- | --- | --- | --- | --- | --- |
| **`expI3c_lighton3_4lang_qlora`** *(best single model — 100% permissive `Apache-2.0`)* | `lightonai/LightOnOCR-3-4B` (4.5B) | **Apache-2.0** | `1,696` pp. (`DE+IT+EN+FR`, 67 PD sources) | All-time lowest unseen val loss **`0.0331`**; unseen German **`val_hecke20`: `0.60` diffs/pg (`14/20 = 70%` at `0` diffs, `17/20 = 85%` at `≤ 1`)**; `benchmark_18p` `1x`: **`2.28/pg` (`B2_p004 = 0`, `0/18` outliers, `44/63 = 69.8%` single-model recall)**; raw `1/2-union` with `dots_i3a_2bands` ties paid Haiku at **`50/63 (79.4%)`** with `0.67/pg` pure-local shared residual errors! | [`expI3c_lighton3_4lang_qlora.zip`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/download/v0.3.0-expI3c-apache2/expI3c_lighton3_4lang_qlora.zip) (`278.5 MB`) |
| **`expI3a_dots_4lang_lora`** *(recommended fast bulk workhorse)* | `rednote-hilab/dots.mocr` (3B) | **MIT** | `1,696` pp. (`DE+IT+EN+FR`, 67 PD sources) | `benchmark_18p` (`2bands` BF16-merged, `20.7 s/pg`, `0/18` outliers): `2.56` raw diffs/pg vs gold, **`40/63 (63.5%)`** recall across 6 Frontier Witness A baselines; beats paid `Claude Haiku 5.5 at high effort` on `Gemini Helium at low effort` (`5/8` vs `4/8`, `2.03 ¢/pg` Batch); `val_abel30`: `16/30` at `0` diffs (`2.13/pg`). | [`expI3a_dots_4lang_lora.zip`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/download/v0.1.0-models/expI3a_dots_4lang_lora.zip) (`177.5 MB`) |
| **`expJ_tier0_crop_verifier_qlora`** *(Tier-0 escalation filter)* | `Qwen/Qwen3-VL-8B-Instruct` (8B) | **Apache-2.0** | `1,157` disagreement crops (`DE+IT+FR`, `0` `benchmark_18p`/`Cauchy` overlap) | Prunes `1/2-union (i3a_2b + i3b_1x)` **`4.69 → 1.83` flags/pg (`-61.0%`, standalone Tesseract cropper)** keeping **`47/63 (74.6%)`** recall (`Helium Low 1p`: **`7/8 = 87.5%` at `1.69 ¢/pg` Batch**, `-35.7%` vs 2-Frontier `2.63 ¢/pg`); **`1.59/pg`** (`46/63`, `1.60 ¢/pg`) with `chandra` bboxes. **Filter only — never auto-edit.** | [`expJ_tier0_crop_verifier_qlora.zip`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/download/v0.1.0-models/expJ_tier0_crop_verifier_qlora.zip) (`182.7 MB`) |
| **`expI1_dots_multiauthor_19c_lora`** *(best native German `\Sperr`)* | `rednote-hilab/dots.mocr` (3B) | **MIT** | `1,300` pp. (`DE+IT+EN`, 65 PD sources) | `benchmark_18p` (`2bands`, `0/18` outliers): `2.50` raw diffs/pg, **`7/7 = 100.0%` exact native `\Sperr{...}`, `0` FPs** across all 18 pages; `39/63 (61.9%)` recall; `val_hecke20`: `10/20` at `0` diffs (`1.95/pg`). | [`expI1_dots_multiauthor_19c_lora.zip`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/download/v0.1.0-models/expI1_dots_multiauthor_19c_lora.zip) (`177.5 MB`) |
| `expC1_dots_cayley_lora` *(pilot)* | `rednote-hilab/dots.mocr` (3B) | **MIT** | `200` pp. Cayley Vol. I | Single-author English pilot establishing ViT+LLM LoRA recipe. | [`expC1_dots_cayley_lora.zip`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/download/v0.1.0-models/expC1_dots_cayley_lora.zip) (`177.5 MB`) |
| **`expI3b_chandra_4lang_qlora`** *(isolated research comparator)* | `datalab-to/chandra-ocr-2` (5.3B) | **Modified OpenRAIL-M** *(isolated)* | `1,696` pp. (`DE+IT+EN+FR`, 67 PD sources) | Unseen val loss `0.0349`; unseen German **`val_hecke20`: `0.95` diffs/pg (`12/20` at `0` diffs, `16/20` at `≤ 1`)**; `val_abel30`: `2.03/pg` (`15/30` at `0`); `1/2-union (i3a_2b + i3b_1x)` hits **`48/63 (76.2%)`**. *Isolated from CC0 pipelines (Section 8 Share-Alike).* | [`expI3b_chandra_4lang_qlora.zip`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/download/v0.1.0-models/expI3b_chandra_4lang_qlora.zip) (`278.5 MB`) |
| `expI2_chandra2_multiauthor_19c_qlora` *(isolated)* | `datalab-to/chandra-ocr-2` (5.3B) | **Modified OpenRAIL-M** *(isolated)* | `1,300` pp. (`DE+IT+EN`, 65 PD sources) | `2bands` (`0/18` outliers, `B2_p004=0`): `2.78/pg` raw; `val_hecke20`: `2.05/pg` (`de_HE_p144 = 0`). | [`expI2_chandra2_multiauthor_19c_qlora.zip`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/download/v0.1.0-models/expI2_chandra2_multiauthor_19c_qlora.zip) (`278.5 MB`) |
| `expC2_chandra2_cayley_lora` *(isolated pilot)* | `datalab-to/chandra-ocr-2` (5.3B) | **Modified OpenRAIL-M** *(isolated)* | `200` pp. Cayley Vol. I | Single-author English pilot (BF16, `16.06 GB` VRAM). | [`expC2_chandra2_cayley_lora.zip`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/download/v0.1.0-models/expC2_chandra2_cayley_lora.zip) (`278.5 MB`) |

---

## Verified Batch API Economics vs 2-Frontier Baseline

Official Google AI Studio Batch API rates (`50%` off Standard: `Gemini Helium at low effort` 1p = `0.88 ¢/pg`, `Gemini 4 Carbon at low effort` 2p = `1.54 ¢/pg`, `Gemini 4 Neon at low effort` blind visual arbiter = `0.432 ¢/place`; 2-Frontier baseline `Carbon Low 2p + Helium Low 1p + arbiter` = **`2.63 ¢/pg`**):

| Pipeline | Avg Escalations/pg (6 Baselines) | 6-Baseline True-Error Recall (`63` total) | `Helium Low 1p` Total Batch Cost & Recall | `Carbon Low 2p` Total Batch Cost & Recall |
| --- | ---: | --- | --- | --- |
| *Paid Reference: `Claude Haiku 5.5 at high effort` (2p)* | `2.16` | `50/63 (79.4%)` | `4/8 (50.0%)` | `6/7 (85.7%)` |
| **Free `dots_i3a_2bands` alone (MIT)** | `2.71` | `40/63 (63.5%)` | `5/8 (62.5%)` at **`2.03 ¢/pg`** | `5/7 (71.4%)` at `2.69 ¢/pg` |
| **Free `lighton3_i3c_1x` alone (`Apache-2.0`)** | `2.50` | **`44/63 (69.8%)`** | `4/8 (50.0%)` at **`1.86 ¢/pg`** | `4/7 (57.1%)` at **`2.54 ¢/pg`** |
| **Free 100% permissive `1/2-union (dots_i3a_2b [MIT] + lighton3_i3c_1x [Apache-2.0])` raw** | `4.12` | **`50/63 (79.4%)`** *(ties Haiku!)* | `5/8 (62.5%)` at **`2.60 ¢/pg`** | `5/7 (71.4%)` at `3.26 ¢/pg` |
| **Free 100% permissive `1/2-union` + Exp J Tier-0 (Tesseract, `2/2 OR p_a < 0.40`)** | **`1.90`** | `41/63 (65.1%)` *(loses 9 `lighton3` catches)* | `5/8 (62.5%)` at **`1.67 ¢/pg`** | `5/7 (71.4%)` at **`2.33 ¢/pg`** |
| **Legacy research `1/2-union (dots_i3a_2b + chandra_i3b_1x [OpenRAIL-M])` + Exp J Tier-0 (Tesseract, `2/2 OR p_b >= 0.60`)** | **`1.83`** | **`47/63 (74.6%)`** | **`7/8 (87.5%)` at `1.69 ¢/pg`** (`-35.7%` vs 2-Frontier) | **`6/7 (85.7%)` at `2.31 ¢/pg`** |
| **Free `1/2-union` + Exp J Tier-0 (`chandra bbox`, `2/2 OR p_b >= 0.60`)** | **`1.59`** | **`46/63 (73.0%)`** | **`7/8 (87.5%)` at `1.60 ¢/pg`** (`-39.2%` vs 2-Frontier) | **`6/7 (85.7%)` at `2.21 ¢/pg`** |

---

## Known Limitations & Honest Caveats (Read Before Using)
1. **Threshold-selection variance on Exp J:** Escalation thresholds (`p_b >= 0.60`, `p_a < 0.40`) were selected across 24 rules on `benchmark_18p` (`N=18` pages) and require fresh held-out validation outside `benchmark_18p`, `val_hecke20`, and `val_abel30`.
2. **Exp J is NOT safe for silent autonomous editing:** On unseen 1882 French Cauchy (`pp. 25–45`), Exp J at `p >= 0.70` mis-picked `6×` Fraktur `\mathfrak{U}/\mathfrak{V}/\mathfrak{W}` as `v/\omega`, `1×` `\delta → \partial`, and `6×` oldstyle `0 → o`. Use strictly as a Tier-0 escalation filter into a visual arbiter.
3. **`chandra-ocr-2` Modified OpenRAIL-M Isolation:** `datalab-to/chandra-ocr-2` (`LICENSES/CHANDRA_OCR_2_OPENRAIL_M.txt`) applies Section 8 Share-Alike to both *Derivatives* and *Outputs* and restricts commercial use (`>$2M` revenue/funding or competing services). Superseded for permissive CC0 pipelines by **`expI3c_lighton3_4lang_qlora` (`lightonai/LightOnOCR-3-4B`, `Apache-2.0`)**, which beats `chandra_i3b` on unseen Hecke (`0.60` vs `0.95/pg`) and `benchmark_18p` `1x` (`44/63` vs `39/63`). Note that current `expJ` (`Qwen3-VL-8B`) loses `9` of `lighton3_i3c_1x`'s subtle single-model math catches (`50/63 → 41/63`) at `p_a < 0.40` and needs retraining on `lighton3` hard math crops.
4. **German `\Sperr` regression on 4-lang `dots_i3a`:** 3-language `dots_i1_2bands` achieves `7/7` exact, `0` FPs; 4-language `dots_i3a_2bands` dropped to `5/7` exact + `1` FP on `M2_p051`. For German-only books needing verbatim *Sperrdruck*, prefer `expI1_dots_multiauthor_19c_lora`.
5. **Minkowski Antiqua `\Gamma → I'`:** All `6` `\Gamma → I'` confusions on `M3_p312`/`M3_p313` persisted even with `+159` `\Gamma` training pages.

---

## Quickstart: Loading an Adapter (`dots.mocr` MIT Example)

```python
import torch
from transformers import AutoModelForCausalLM, AutoProcessor
from peft import PeftModel

base_id = "rednote-hilab/dots.mocr"
adapter_dir = "./expI3a_dots_4lang_lora"  # extracted from GitHub Release v0.1.0-models

model = AutoModelForCausalLM.from_pretrained(
    base_id, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map="auto"
)
model = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()
processor = AutoProcessor.from_pretrained(base_id, trust_remote_code=True)
```

For full 2-band page transcription and queue execution, see [`ocr/scripts/corpus_worker.py`](ocr/scripts/corpus_worker.py) and [`ocr/scripts/run_corpus_queue.py`](ocr/scripts/run_corpus_queue.py). For deterministic CC0 rights/privacy gating of project notes, see [`sort-tag/scripts/stage0_rights_gate.py`](sort-tag/scripts/stage0_rights_gate.py).
