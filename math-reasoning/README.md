# Local Open-Weight Math-Reasoning & Primary-Source RAG Suite (`math-reasoning/`)

**Generated under the coordination of Floris Alderliefste.**
Corpus curation, Stage 0 `prose_index` / `Circulation.tsv` gating, offline FTS5/BM25 indexing, WDDM-safe QLoRA training, and direct qualitative/quantitative auditing by **`Gemini 4 Neon at extra high effort`**; trained and evaluated locally on a single NVIDIA RTX 4080 SUPER (16 GB shared Windows WDDM display GPU).

This module builds a **100% offline, non-refusing open-weight Mistral 3 Math-Reasoning workbench** (`Apache-2.0`: `mistralai/Ministral-3-8B-Reasoning-2512`) pairing:
1. **Pure-CPT QLoRA domain adaptation (`v0.8.0-math-ministral3-8b-cpt`, `Apache-2.0`):** Text-only LoRA (`r=16`, `44.56M` trainable params = `0.88%`, `vision_tower` untouched) trained strictly on raw Continued Pre-Training (`mode == "cpt"`, **zero `[INST]`/`[THINK]` SFT tokens**) over:
   - **`M1_openai_atg_sac_bsd` (`Apache-2.0`, attribution to OpenAI [`openai/math`](https://github.com/openai/math) commit `0364b3e0`):** Structured theorem/proposition/lemma/definition/proof documents from 53 priority manuscripts (*Synthetic Arithmetic Cohomology I–IV*, *Strong / Abelian-Variety / Equivariant BSD*, *Arithmetic Tensor Geometry*, *Adelic Comparison*, *Euclidean Geometry in the Asymptotic Spectrum of Tensors*, *Artin Holomorphy*, *Tate*, *Elliptic RH*, *Schanuel*, *Zilber–Pink*, *Vojta*, *Hodge*, complexity/circuit bounds) plus all `382` result-family catalog summaries from `overview.tex`.
   - **`M2_cc0_verified_proofs` (`CC0-1.0`, Stage-0 `prose_index == 0` & `Circulation.tsv == 0` verified):** Checked `proved`/`corrected` LaTeX theorems and proofs across `algebraic-complexity`, `gct`, `padic-crystalline`, `hodge-cycles`, `motives-periods`, `fermat-selmer`, `spectral-rh`, `zeros-l-functions`, `arithmetic-cm`, `anabelian`, `homotopy-categories`, and `algebraic-geometry`.
   - **`M4_openai_lean4_statements` (`Apache-2.0`, `openai/math/lean/ComparatorChallenges/`):** Informal specification + Mathlib Lean 4 formal statement modules.
2. **Offline SQLite FTS5 + BM25 Primary-Source Index (`build_math_fts_index.py` + `local_math_repl.py --rag-db`):** Pure-CPU (`0 MiB` VRAM, `22.6s` build, `130.4 MB`) search engine indexing **`38,159` primary-source documents** (`382` OpenAI catalog entries, `579` preprint abstracts, `7,572` preprint theorem/definition environments, `733` Lean 4 files, `22,728` verified `CC0` proofs, `6,097` open `CC0` research questions, and `68` `PUBLIC_READY` multi-step argument chains) with self-echo suppression and dated-manuscript deduplication. Supports instant pure-CPU search (`--search-only`, `< 0.5 s`) and retrieval-grounded offline reasoning with explicit `[Source k]` citations.

---

## Critical Empirical Lesson: Why Pilots #1 and #2 Failed Qualitatively & Were Held Off Release

Perplexity drops alone **do not** verify a reasoning model. Direct inspection of blind side-by-side generations caught two distinct failure modes on earlier pilots before we released Pilot #3:

| Pilot | Base Model & Recipe | Held-Out NLL/PPL | Direct Blind Generation Audit (Why Released or Held) |
| --- | --- | --- | --- |
| **Pilot #1** *(held off release)* | `Ministral-3-3B-Reasoning-2512` (`2` ep, `lr=1.2e-4`, synthetic 1-sentence `[THINK]...[/THINK]` on all tracks) | `11.242 → 4.727` (`-58.0%`) | **FAILED qualitatively:** Synthetic 1-line `[THINK]` boilerplate contradicted Ministral-3's native scratchpad policy, collapsing `[THINK]` and inducing greedy repetition loops on `2/8` probes. |
| **Pilot #2** *(held off release)* | `Ministral-3-8B-Reasoning-2512` (`2` ep, `lr=8e-5`, mixed `CPT` + `266` `[INST]` `M3`/`M5` `chat_think` rows) | `9.220 → 5.291` (`-42.6%`) | **FAILED qualitatively:** Because `100%` of `[INST]` training rows used short `Let us examine...[/THINK]**Resolution (...):**` templates, open-ended interactive `[INST]` prompts got hijacked by that template (`**Resolution (refines):**`, hallucinated `|\Sha|` irrelevance & fabricated project names). |
| **Pilot #3** *(published: [`v0.8.0-math-ministral3-8b-cpt`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/tag/v0.8.0-math-ministral3-8b-cpt))* | `Ministral-3-8B-Reasoning-2512` (`1` ep, `lr=3e-5`, **`--cpt-only`**, **ZERO `[INST]`/`[THINK]` SFT rows**) | **`9.583 → 8.178` (`-14.7%`)** — all 5 tracks improved (incl. unseen `M3` `-14.2%`, `M5` `-7.0%`) | **PASSED:** Zero template bleed, zero loops, native multi-step `[THINK]` preserved (`6/6` open, `5,919` mean think chars, `4/6` cleanly closing `[/THINK]` cold vs `0/6` Zero-Shot; `3/5` closing `[/THINK]` under RAG vs `1/5` Base `8B`). |

## Honest Scope, Grounding Requirement & Hardware Limits
- **Always pair with `--rag-db` for specific 2026 theorems/definitions:** Without retrieval grounding, even Pure-CPT 8B (just like Base 8B) still hallucinates specific parametric definitions when prompted cold. Pairing `local_math_repl.py` with the `38,159`-doc offline FTS5 index eliminated those cold hallucinations in our 5-probe shootout (correctly citing OpenAI Dec 2026 Strong BSD `thm:bsd`, Adelic Comparison `def:defect`/`def:term-cong`, `CHAIN-001`'s 6-element monoid counterexample over $\mathbb{F}_2$, and proper vs non-separated $\Lambda$-scheme bad Euler factors, while explicitly flagging where retrieved sources do *not* establish a VP-vs-VNP separation).
- **Inference budget & speed:** 4-bit NF4 + LoRA runs `~1.8×` slower than unadapted 4-bit base (`~188–316 s` vs `~147–176 s` per `1,536`-token reasoning probe on an RTX 4080 SUPER). For deep multi-source questions, pass `--max-new-tokens 2560` so `[THINK]` completes with full room for the final answer.
- **14B VRAM limit on a shared 16 GB WDDM display GPU:** `Ministral-3-14B-Reasoning-2512` (`Apache-2.0`) requires `~9.70 GiB` for 4-bit NF4 base weights alone (untied `131,072 × 5,120` embeddings + `lm_head`), cleanly hitting our `9.94 GiB` WDDM safety cap (`4.75 GiB` kept free, `0` driver resets) during 4-doc RAG prefill. Use **`Ministral-3-8B-Reasoning-2512`** (`~6.2–7.2 GiB` VRAM, leaving `>= 7 GiB` free) as the primary local workstation model, or run 14B with `--rag-k 2` / GGUF partial CPU offload.
- **Not a proof verifier:** These local 8B reasoning + retrieval helpers are offline research readers, cross-referencers, and refutation-practice partners. Novel mathematical claims still require independent formal or line-by-line verification.

## Scripts & Quickstart
- [`scripts/build_math_reasoning_corpus.py`](scripts/build_math_reasoning_corpus.py): Builds strictly group-disjoint 5-track `math_reasoning_v2` splits (`zero_leakage_verified: true`, Stage-0 `prose_index == 0` & `Circulation.tsv == 0`).
- [`scripts/train_mistral_math_qlora.py`](scripts/train_mistral_math_qlora.py): WDDM-safe 4-bit NF4 text-only QLoRA trainer (`--cpt-only`, frozen BF16 `embed_tokens`/`lm_head` avoiding PEFT's `+4.3 GB` FP32 upcast, `fix_mistral_regex=True`, `use_kernels=False`, `PagedAdamW8bit`, `logits_to_keep`).
- [`scripts/build_math_fts_index.py`](scripts/build_math_fts_index.py): Pure-CPU SQLite FTS5 + BM25 primary-source indexer (`38,159` docs in `~23s`).
- [`scripts/local_math_repl.py`](scripts/local_math_repl.py): Instant pure-CPU `--search-only` corpus search OR offline retrieval-grounded interactive / batch Mistral 3 reasoning workbench.

```bash
# 1. Pure-CPU primary-source search across all 38,159 indexed theorems, proofs, and Lean 4 modules (0 MiB VRAM)
python math-reasoning/scripts/local_math_repl.py \
  --rag-db ./math_corpus_fts5.sqlite \
  --search-only "flat Lambda-scheme bad Euler factors zeta divisor lines" --rag-k 4

# 2. Offline retrieval-grounded interactive reasoning with Ministral-3-8B + Pure-CPT adapter (v0.8.0)
python math-reasoning/scripts/local_math_repl.py \
  --model-dir /path/to/Ministral-3-8B-Reasoning-2512 \
  --adapter-dir ./ministral3_8b_pure_cpt_qlora \
  --rag-db ./math_corpus_fts5.sqlite \
  --max-new-tokens 2560
```

See the full model card and verified metrics in [`models/ministral3_8b_pure_cpt_qlora/README.md`](models/ministral3_8b_pure_cpt_qlora/README.md).
