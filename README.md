# Historical Mathematics Free-Weight OCR Models (`RTX 4080 SUPER` Lab)

**Generated under the coordination of Floris Alderliefste.**
Orchestration, dataset engineering, training scripts, and independent primary-artifact verification by **`Gemini 4 Neon at extra high effort`** (Antigravity sessions `dfca3b07` & `d144e497`); fine-tuned open-weight models trained locally on a single NVIDIA RTX 4080 SUPER (16 GB VRAM).

This public repository tracks our local open-weight VLM/OCR fine-tuning program for **19th-century historical mathematics transcription** (German, Italian, English, and French): what works, exact verified metrics, failure modes, reproducible training/evaluation scripts, live corpus production status, and downloadable LoRA/QLoRA adapter weights via **[GitHub Releases](https://github.com/KokunoYumeto/historical-math-ocr-models/releases)**.

> **No copyrighted source material is uploaded here.** Only original scripts, aggregate numeric audit logs, status notes, and LoRA/QLoRA adapter weights/metadata are published. All raw scans, datasets, and non-EU-80-year-cleared texts (such as Erich Hecke, d. 1947, protected in Spain through 31 Dec 2027) are strictly excluded.

---

## Live Model Registry (Release [`v0.1.0-models`](https://github.com/KokunoYumeto/historical-math-ocr-models/releases/tag/v0.1.0-models))

| Adapter | Base Model (HuggingFace) | Upstream License | Training Split (Leak-Free) | Verified Zero-Leakage Performance | Release Asset |
| --- | --- | --- | --- | --- | --- |
| **`expI3a_dots_4lang_lora`** *(recommended single-model workhorse)* | `rednote-hilab/dots.mocr` (3B) | **MIT** | `1,696` pp. (`DE+IT+EN+FR`, 67 sources) | `benchmark_18p` (`2bands` BF16-merged, `20.7 s/pg`, `0/18` outliers): `2.56` raw diffs/pg vs gold, **`40/63 (63.5%)`** recall across 6 Frontier Witness A baselines; beats paid Haiku on `Helium Low` (`5/8` vs `4/8`, `2.03 ¢/pg` Batch); `val_abel30`: `16/30` at `0` diffs (`2.13/pg`). | [`expI3a_dots_4lang_lora.zip`](https://github.com/KokunoYumeto/historical-math-ocr-models/releases/download/v0.1.0-models/expI3a_dots_4lang_lora.zip) (`177.5 MB`) |
| **`expI3b_chandra_4lang_qlora`** *(2nd architecture)* | `datalab-to/chandra-ocr-2` (5.3B) | **Modified OpenRAIL-M** *(see notice below)* | `1,696` pp. (`DE+IT+EN+FR`, 67 sources) | Unseen val loss `0.0349`; unseen German **`val_hecke20`: `0.95` diffs/pg (`12/20` at `0` diffs, `16/20` at `≤ 1`)**; `val_abel30`: `2.03/pg` (`15/30` at `0`); `1/2-union (i3a_2b + i3b_1x)` hits **`48/63 (76.2%)`** (vs paid Haiku `50/63 = 79.4%`). | [`expI3b_chandra_4lang_qlora.zip`](https://github.com/KokunoYumeto/historical-math-ocr-models/releases/download/v0.1.0-models/expI3b_chandra_4lang_qlora.zip) (`278.5 MB`) |
| **`expJ_tier0_crop_verifier_qlora`** *(Tier-0 escalation filter)* | `Qwen/Qwen3-VL-8B-Instruct` (8B) | **Apache-2.0** | `1,157` disagreement crops (`DE+IT+FR`, `0` `benchmark_18p`/`Cauchy` overlap) | Prunes `1/2-union (i3a_2b + i3b_1x)` **`4.69 → 1.83` flags/pg (`-61.0%`, standalone Tesseract cropper)** keeping **`47/63 (74.6%)`** recall (`Helium Low 1p`: **`7/8 = 87.5%` at `1.69 ¢/pg` Batch**, `-35.7%` vs 2-Frontier `2.63 ¢/pg`); **`1.59/pg`** (`46/63`, `1.60 ¢/pg`) with `chandra` bboxes. **Filter only — never auto-edit.** | [`expJ_tier0_crop_verifier_qlora.zip`](https://github.com/KokunoYumeto/historical-math-ocr-models/releases/download/v0.1.0-models/expJ_tier0_crop_verifier_qlora.zip) (`182.7 MB`) |
| **`expI1_dots_multiauthor_19c_lora`** *(best native German `\Sperr`)* | `rednote-hilab/dots.mocr` (3B) | **MIT** | `1,300` pp. (`DE+IT+EN`, 65 sources) | `benchmark_18p` (`2bands`, `0/18` outliers): `2.50` raw diffs/pg, **`7/7 = 100.0%` exact native `\Sperr{...}`, `0` FPs** across all 18 pages; `39/63 (61.9%)` recall; `val_hecke20`: `10/20` at `0` diffs (`1.95/pg`). | [`expI1_dots_multiauthor_19c_lora.zip`](https://github.com/KokunoYumeto/historical-math-ocr-models/releases/download/v0.1.0-models/expI1_dots_multiauthor_19c_lora.zip) (`177.5 MB`) |
| **`expI2_chandra2_multiauthor_19c_qlora`** | `datalab-to/chandra-ocr-2` (5.3B) | **Modified OpenRAIL-M** | `1,300` pp. (`DE+IT+EN`, 65 sources) | `2bands` (`0/18` outliers, `B2_p004=0`): `2.78/pg` raw; `1/2-union (i1_2b + i2_2b)` hits `46/63 (73.0%)` at `3.75/pg`; `val_hecke20`: `2.05/pg` (`de_HE_p144 = 0`, fixing `dots_i1`'s `22` Fraktur errors). | [`expI2_chandra2_multiauthor_19c_qlora.zip`](https://github.com/KokunoYumeto/historical-math-ocr-models/releases/download/v0.1.0-models/expI2_chandra2_multiauthor_19c_qlora.zip) (`278.5 MB`) |
| `expC1_dots_cayley_lora` *(pilot)* | `rednote-hilab/dots.mocr` (3B) | **MIT** | `200` pp. Cayley Vol. I | Single-author English pilot establishing ViT+LLM LoRA recipe. | [`expC1_dots_cayley_lora.zip`](https://github.com/KokunoYumeto/historical-math-ocr-models/releases/download/v0.1.0-models/expC1_dots_cayley_lora.zip) (`177.5 MB`) |
| `expC2_chandra2_cayley_lora` *(pilot)* | `datalab-to/chandra-ocr-2` (5.3B) | **Modified OpenRAIL-M** | `200` pp. Cayley Vol. I | Single-author English pilot (BF16, `16.06 GB` VRAM). | [`expC2_chandra2_cayley_lora.zip`](https://github.com/KokunoYumeto/historical-math-ocr-models/releases/download/v0.1.0-models/expC2_chandra2_cayley_lora.zip) (`278.5 MB`) |

---

## Verified Batch API Economics vs 2-Frontier Baseline

Using official Google AI Studio Batch API rates (`50%` off Standard: `Gemini Helium at low effort` 1p = `0.88 ¢/pg`, `Gemini 4 Carbon at low effort` 2p = `1.54 ¢/pg`, `Gemini 4 Neon at low effort` blind visual arbiter = `0.432 ¢/place`; 2-Frontier baseline `Carbon Low 2p + Helium Low 1p + arbiter` = **`2.63 ¢/pg`**):

| Pipeline | Avg Escalations/pg (6 Baselines) | 6-Baseline True-Error Recall (`63` total) | `Helium Low 1p` Total Batch Cost & Recall | `Carbon Low 2p` Total Batch Cost & Recall |
| --- | ---: | --- | --- | --- |
| *Paid Reference: `Claude Haiku 5.5 at high effort` (2p)* | `2.16` | `50/63 (79.4%)` | `4/8 (50.0%)` | `6/7 (85.7%)` |
| **Free `dots_i3a_2bands` alone (MIT)** | `2.71` | `40/63 (63.5%)` | `5/8 (62.5%)` at **`2.03 ¢/pg`** | `5/7 (71.4%)` at `2.69 ¢/pg` |
| **Free `1/2-union (dots_i3a_2b + chandra_i3b_1x)` + Exp J Tier-0 (Tesseract, `2/2 OR p_b >= 0.60`)** | **`1.83`** | **`47/63 (74.6%)`** | **`7/8 (87.5%)` at `1.69 ¢/pg`** (`-35.7%` vs 2-Frontier) | **`6/7 (85.7%)` at `2.31 ¢/pg`** |
| **Free `1/2-union` + Exp J Tier-0 (`chandra bbox`, `2/2 OR p_b >= 0.60`)** | **`1.59`** | **`46/63 (73.0%)`** | **`7/8 (87.5%)` at `1.60 ¢/pg`** (`-39.2%` vs 2-Frontier) | **`6/7 (85.7%)` at `2.21 ¢/pg`** |
| **Free pure-local self-audit (`dots_i1_2b` vs `chandra_i2_2b`, zero Frontier Witness A)** | `3.06` | `54.5–64.0%` of single-model errs (`~1.0–1.1/pg` shared residual) | **`1.32 ¢/pg`** (arbiter only — bulk groundwork, not final publication) | — |

---

## Known Limitations & Honest Caveats (Read Before Using)
1. **Threshold-selection variance on Exp J:** Escalation thresholds (`p_b >= 0.60`, `p_a < 0.40`) were selected across 24 rules on `benchmark_18p` (`N=18` pages) and need validation on a fresh held-out pack.
2. **Exp J is NOT safe for silent autonomous editing:** On unseen 1882 French Cauchy (`pp. 25–45`), Exp J at `p >= 0.70` mis-picked `6×` Fraktur `\mathfrak{U}/\mathfrak{V}/\mathfrak{W}` and `6×` oldstyle `0 → o`. Use strictly as a Tier-0 escalation filter into a visual arbiter.
3. **`2bands` vs `1x` trade-off:** Full-page `1x` triggers rare loops (`M7_p126`) or footnote drops (`B2_p485`); `2bands` eliminates loops (`0/18` outliers on `dots_i1`/`dots_i3a`) at the cost of occasional band-seam footnote splits (`B2_p485`/`B2_p573`).
4. **German `\Sperr` regression on 4-lang `dots_i3a`:** Under strict brace-balanced parsing across all 18 pages, 3-language `dots_i1_2bands` achieves **`7/7` exact, `0` FPs**, whereas 4-language `dots_i3a_2bands` dropped to `5/7` exact + `1` paragraph FP on `M2_p051`. For German-only books needing verbatim *Sperrdruck*, prefer `expI1_dots_multiauthor_19c_lora` (or pair with `scripts/cv_sperrdruck_detector.py`).
5. **Minkowski Antiqua `\Gamma → I'`:** All `6` `\Gamma → I'` confusions on `M3_p312`/`M3_p313` persisted even with `+159` `\Gamma` training pages.
6. **`chandra-ocr-2` License Warning (Important for CC0 Editions):** `datalab-to/chandra-ocr-2` uses a **Modified AI PUBS OpenRAIL-M License** (`LICENSES/CHANDRA_OCR_2_OPENRAIL_M.txt`) whose **Section 8** applies Share-Alike to both *Derivatives* and *Outputs*, and whose **Attachment A** restricts commercial use (`>$2M` revenue/funding or competing services; personal & research use allowed). Keep `chandra-ocr-2` strictly isolated from `CC0-1.0` text release pipelines (use `dots.mocr` MIT as the primary local transcriber, or use `chandra-ocr-2` solely as an internal diff-flag comparator whose text is not copied into CC0 outputs).

---

## Repository Layout
- [`STATUS.md`](STATUS.md) — Current operational status, active 59-volume ex-Euler production queue, what works, and next steps.
- [`LOGBOOK.md`](LOGBOOK.md) — Chronological engineering log of Experiments A through J.
- [`models/`](models/) — Model cards, `adapter_config.json`, `train_summary.json`, and `SHA256SUMS.txt` (weights hosted on [Releases](https://github.com/KokunoYumeto/historical-math-ocr-models/releases)).
- [`results/`](results/) — Persisted aggregate evaluation JSONs and audit reports (`0` copyrighted texts).
- [`scripts/`](scripts/) — Training, inference, 2-band worker, CV `\Sperr` detector, disagreement crop localizer, audit scripts, and [`sync_from_lab.py`](scripts/sync_from_lab.py).
- [`LICENSES/`](LICENSES/) — Verbatim upstream base-model licenses (`MIT`, `Apache-2.0`, `Modified OpenRAIL-M`).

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

For full 2-band page transcription and corpus queue execution, see [`scripts/corpus_worker.py`](scripts/corpus_worker.py) and [`scripts/run_corpus_queue.py`](scripts/run_corpus_queue.py).
