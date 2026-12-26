# Open-Weights Research Helpers (`RTX 4080 SUPER` Lab)

**Generated under the coordination of Floris Alderliefste.**
Orchestration, dataset engineering, training/gating scripts, and primary-artifact verification by **`Gemini 4 Neon at extra high effort`** (Antigravity sessions `dfca3b07`, `d144e497`, `6fea0dd9`) and **`Claude Opus 5.6 at reasoning effort max`** (Gauss 3-fold digit CNNs); open-weight specialist helper models trained locally on a single NVIDIA RTX 4080 SUPER (16 GB VRAM).

This unified public repository hosts our locally post-trained open-weight helper models, sorting/tagging schemas, reproducible training and evaluation scripts, honest benchmarks, and live operational logs across collaborative multi-agent mathematical research and historical-edition pipelines. Weights are distributed via **[GitHub Releases](https://github.com/KokunoYumeto/open-weights-research-helpers/releases)** (`KokunoYumeto/historical-math-ocr-models` redirects here permanently).

> **Honest framing:** These are **mid-sized, narrow specialist helper models** (0.5M–8B parameters) built to offload repetitive parts of agent workflows—historical print OCR groundwork, zoomed-crop disagreement filtering, numerical table digit checks, and large-scale corpus sorting/tagging. They are not substitutes for independent mathematical proof verification or final critical-edition review. We share the weights, failure modes, and workflow tooling openly so others can inspect or reuse them as-is.
>
> **Strict copyright & privacy boundary:** No copyrighted source texts, raw scans, privacy/circulation-held leaves (`Circulation.tsv`), `CC BY-NC-ND` / anti-TDM works, or non-EU-80-year-cleared texts (e.g., Erich Hecke, d. 1947) are uploaded here. Upstream `Modified OpenRAIL-M` adapters (`chandra-ocr-2`) are strictly isolated from `MIT` / `Apache-2.0` / `CC0-1.0` pipelines.

---

## Domain Directory Map

| Directory | Scope | License Boundary | Current Status |
| --- | --- | --- | --- |
| **[`ocr/`](ocr/LOGBOOK.md)** | 19th-century historical mathematics VLM OCR LoRAs & Tier-0 crop escalation verifier | `MIT` (`dots.mocr`), `Apache-2.0` (`Qwen3-VL-8B`, upcoming `Qwen3.5-4B`), and isolated `Modified OpenRAIL-M` (`chandra-ocr-2`) | **7 adapters live** in [`v0.1.0-models`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/tag/v0.1.0-models); 59-vol ex-Euler/ex-Germain `MIT` bulk OCR running |
| **[`sort-tag/`](sort-tag/README.md)** | Continuous open-weight corpus sorting, orthogonal 8+2-axis tagging (`tags_schema_v2.1.json`), and CC0 training-data curation | `CC0-1.0` scripts/schemas; `Apache-2.0` models (`Qwen3.5-4B`, `Qwen3-14B`) | Stage 0 deterministic rights/privacy/prose-span gate live; `Qwen3.5-4B` vs `Qwen3-14B` Pilot #1 queued |
| **[`vision-cnns/`](vision-cnns/README.md)** | Lightweight PyTorch CNNs for numerical table digit & symbol verification | `CC0-1.0` | 6 trained 3-fold Gauss digit CNNs published (`99.62%` unseen-page accuracy, `217` table fixes) |
| **[`translation/`](translation/README.md)** | Permissive local mathematical translation helpers (public-domain / ToS-clean pairs only) | `Apache-2.0` / `CC0-1.0` (strictly excluding Frontier-ToS traces) | Scaffolding & rights boundary defined |
| **[`LICENSES/`](LICENSES/)** | Verbatim upstream base-model licenses (`MIT`, `Apache-2.0`, `Modified OpenRAIL-M`) | — | Audited & linked from every model card |

---

## Live OCR Model Registry (Release [`v0.1.0-models`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/tag/v0.1.0-models))

| Adapter | Base Model (HuggingFace) | Upstream License | Training Split (Leak-Free) | Verified Zero-Leakage Performance | Release Asset |
| --- | --- | --- | --- | --- | --- |
| **`expI3a_dots_4lang_lora`** *(recommended single-model workhorse)* | `rednote-hilab/dots.mocr` (3B) | **MIT** | `1,696` pp. (`DE+IT+EN+FR`, 67 PD sources) | `benchmark_18p` (`2bands` BF16-merged, `20.7 s/pg`, `0/18` outliers): `2.56` raw diffs/pg vs gold, **`40/63 (63.5%)`** recall across 6 Frontier Witness A baselines; beats paid `Claude Haiku 5.5 at high effort` on `Gemini Helium at low effort` (`5/8` vs `4/8`, `2.03 ¢/pg` Batch); `val_abel30`: `16/30` at `0` diffs (`2.13/pg`). | [`expI3a_dots_4lang_lora.zip`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/download/v0.1.0-models/expI3a_dots_4lang_lora.zip) (`177.5 MB`) |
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
| **Free `1/2-union (dots_i3a_2b + chandra_i3b_1x)` + Exp J Tier-0 (Tesseract, `2/2 OR p_b >= 0.60`)** | **`1.83`** | **`47/63 (74.6%)`** | **`7/8 (87.5%)` at `1.69 ¢/pg`** (`-35.7%` vs 2-Frontier) | **`6/7 (85.7%)` at `2.31 ¢/pg`** |
| **Free `1/2-union` + Exp J Tier-0 (`chandra bbox`, `2/2 OR p_b >= 0.60`)** | **`1.59`** | **`46/63 (73.0%)`** | **`7/8 (87.5%)` at `1.60 ¢/pg`** (`-39.2%` vs 2-Frontier) | **`6/7 (85.7%)` at `2.21 ¢/pg`** |

---

## Known Limitations & Honest Caveats (Read Before Using)
1. **Threshold-selection variance on Exp J:** Escalation thresholds (`p_b >= 0.60`, `p_a < 0.40`) were selected across 24 rules on `benchmark_18p` (`N=18` pages) and require fresh held-out validation outside `benchmark_18p`, `val_hecke20`, and `val_abel30`.
2. **Exp J is NOT safe for silent autonomous editing:** On unseen 1882 French Cauchy (`pp. 25–45`), Exp J at `p >= 0.70` mis-picked `6×` Fraktur `\mathfrak{U}/\mathfrak{V}/\mathfrak{W}` as `v/\omega`, `1×` `\delta → \partial`, and `6×` oldstyle `0 → o`. Use strictly as a Tier-0 escalation filter into a visual arbiter.
3. **`chandra-ocr-2` Modified OpenRAIL-M Isolation:** `datalab-to/chandra-ocr-2` (`LICENSES/CHANDRA_OCR_2_OPENRAIL_M.txt`) applies Section 8 Share-Alike to both *Derivatives* and *Outputs* and restricts commercial use (`>$2M` revenue/funding or competing services). Keep strictly isolated from `CC0-1.0` text pipelines; Experiment I3c (`Apache-2.0` `Qwen3.5-4B` math-OCR backbone) is queued next to establish a 100% `MIT + Apache-2.0` 2-architecture stack.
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
