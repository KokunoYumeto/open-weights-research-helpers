# Model Card: `ministral3_8b_pure_cpt_qlora` (`v0.8.0-math-ministral3-8b-cpt`)

**Generated under the coordination of Floris Alderliefste.**
Corpus curation, Stage 0 `prose_index` / `Circulation.tsv` gating, training, and zero-leakage evaluation by **`Gemini 4 Neon at extra high effort`**.

## Model & Rights Summary
- **Base model:** [`mistralai/Ministral-3-8B-Reasoning-2512`](https://huggingface.co/mistralai/Ministral-3-8B-Reasoning-2512) (`Apache-2.0`, Mistral AI)
- **Adapter license:** **`Apache-2.0`**
- **Training data & attribution:**
  - OpenAI [`openai/math`](https://github.com/openai/math) (commit `0364b3e0`, **`Apache-2.0`**): 53 priority manuscripts (*Synthetic Arithmetic Cohomology I–IV*, *Strong / Abelian-Variety / Equivariant BSD*, *Arithmetic Tensor Geometry*, *Adelic Comparison*, *Asymptotic Spectrum of Tensors*, complexity/circuit bounds, Hodge/Tate/Schanuel/Zilber–Pink/Vojta), all `382` `overview.tex` catalog entries, and Lean 4 `ComparatorChallenges`.
  - Local verified **`CC0-1.0`** proof corpus (`Stage-0 prose_index == 0` & `Circulation.tsv == 0` verified).
- **Release asset:** [`ministral3_8b_pure_cpt_qlora.zip`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/download/v0.8.0-math-ministral3-8b-cpt/ministral3_8b_pure_cpt_qlora.zip) (`165,146,118` bytes)
- **SHA-256:** `a97afb50e0c32c122455d7ba9972a5b60392dc9c2700de68a24ec3f712065432`

## Architecture & Training Recipe (Pure-CPT, Zero Chat-SFT)
- **LoRA config:** `r = 16`, `alpha = 32`, `dropout = 0.05`, text-only target modules `language_model.(model.)?layers.\d+.(self_attn.(q|k|v|o)_proj|mlp.(gate|up|down)_proj)` (`44.56M / 5,040.9M = 0.88%` trainable; `vision_tower` untouched).
- **WDDM-safe 4-bit NF4 training:** `1` epoch on `1,800` strictly `mode == "cpt"` documents (`0` `[INST]`/`[THINK]` SFT rows so Ministral-3's native RL scratchpad policy stays intact), `lr = 3e-5` (cosine decay, `6%` warmup), `grad_accum = 8`, `max_length = 1024`, `PagedAdamW8bit`, frozen BF16 `embed_tokens`/`lm_head` (avoiding PEFT's `+4.3 GB` FP32 upcast), `gradient_checkpointing(use_reentrant=False)`, `logits_to_keep`, `BELOW_NORMAL` priority, `worker_cap = 8,800 MiB`.
- **Hardware telemetry:** Trained in `1h 19m` on a single RTX 4080 SUPER (`16 GB` shared WDDM display GPU); peak alloc `9.04 GB`, `11/1800` (`0.6%`) longest target-slice OOMs cleanly skipped outside `except`, **`0` `nvlddmkm` driver resets**.

## Verified Zero-Leakage 5-Track Held-Out NLL & Perplexity (`math_qlora_audit.json`)
Evaluated on `181` strictly group/section/run/file-disjoint held-out records (`78,788` target tokens). Notice that **all 5 tracks improved**, including `M3` and `M5` which received **zero** training rows in `--cpt-only` mode:

| Held-Out Track | Mode | `n` (`tokens`) | Zero-Shot NLL (PPL) | Pure-CPT Ep 1 NLL (PPL) | PPL Delta |
| --- | --- | ---: | ---: | ---: | ---: |
| **`M1_openai_atg_sac_bsd`** (`Apache-2.0`) | `cpt` | `50` (`13,300`) | `2.4696` (`11.818`) | **`2.2327` (`9.325`)** | **`-21.1%`** |
| **`M2_cc0_verified_proofs`** (`CC0-1.0`) | `cpt` | `50` (`20,089`) | `2.0256` (`7.581`) | **`1.7931` (`6.008`)** | **`-20.7%`** |
| **`M3_cc0_refutation_repair`** *(untrained track)* | `chat_think` | `21` (`8,483`) | `2.2226` (`9.231`) | **`2.0691` (`7.918`)** | **`-14.2%`** |
| **`M4_openai_lean4_statements`** (`Apache-2.0`) | `cpt` | `50` (`33,697`) | `1.2603` (`3.527`) | **`1.1636` (`3.202`)** | **`-9.2%`** |
| **`M5_real_reasoning_chains`** *(untrained track)* | `chat_think` | `10` (`3,219`) | `3.3217` (`27.709`) | **`3.2490` (`25.764`)** | **`-7.0%`** |
| **Mean across 5 tracks** | — | `181` (`78,788`) | `2.2600` (`9.583`) | **`2.1015` (`8.178`)** | **`-14.7%`** |
| **Pooled token overall** | — | `181` (`78,788`) | `1.8474` (`6.343`) | **`1.6873` (`5.405`)** | **`-14.8%`** |

## Native `[THINK]` Retention & Offline RAG Shootout (`rag_shootout_summary.json`)
- **Cold 6-probe interactive `[INST]` check (`max_new_tokens = 1536`):** Zero-Shot opened `[THINK]` on `6/6` (`0/6` closed within `1,536` tokens, `7,235` mean think chars); Pure-CPT opened `[THINK]` on `6/6` with **`4/6` cleanly closing `[/THINK]` and emitting structured answers** (`5,919` mean think chars, **`0` template hijackings**, **`0` repetition loops**).
- **Primary-source RAG 5-probe shootout (`38,159`-doc `math_corpus_fts5.sqlite`, `max_new_tokens = 1536`):**
  - **`Base 8B + RAG`:** `1/5` closed `[/THINK]` within `1,536` tokens (`147–176 s/probe`). Grounded accurately on retrieved theorems, though tripped on $\mathbb{Z} \subset \frac{1}{2}\mathbb{Z}$ for `Q:lambda-schemes-bad-factors`.
  - **`Pure-CPT 8B + RAG`:** **`3/5` closed `[/THINK]`** (`188–316 s/probe`), cleanly synthesizing `openai_cat::382` (Schanuel/ATG), delivering a concise grounded refutation citing `CHAIN-001` (`2,748` vs `5,848` think chars), and handling the proper vs non-separated $\Lambda$-scheme bad Euler factor lines accurately.

## Honest Limitations
1. **Requires RAG grounding for exact 2026 citations/formulas:** Cold 1-epoch CPT weights alone still confabulate niche definitions if queried without `--rag-db`.
2. **Inference overhead:** 4-bit NF4 + PEFT LoRA adds ~`1.8×` per-token latency compared to unadapted 4-bit base; use `--max-new-tokens 2560–3072` on multi-source research questions so `[THINK]` finishes cleanly.
3. **Loading requirement in `transformers >= 5.0`:** Always load with `AutoTokenizer.from_pretrained(..., fix_mistral_regex=True)` and `Mistral3ForConditionalGeneration.from_pretrained(..., use_kernels=False, attn_implementation="sdpa")` on Windows without `triton`/`liger-kernels`.
