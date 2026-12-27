# Specialist Vision CNN Helpers (`vision-cnns/`)

Small, task-specific PyTorch micro-CNNs (`~506K–510K` parameters, **`~2.0 MB` per fold**) trained locally from scratch on public-domain pre-1930 mathematical print to solve narrow, high-precision visual verification bottlenecks at **\$0 API cost** and **100% `CC0-1.0` weights** (zero upstream model license encumbrance).

All generalized scripts live in [`specialist_kit/`](specialist_kit/README.md), all training/live-trap benchmark JSONs and SHA-256 checksums live in [`models/`](models/), and all trained Wave 1 `.pt` weights are distributed in GitHub Release **[`v0.2.0-vision-cnns`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/tag/v0.2.0-vision-cnns)**.

---

## 1. Original Recipe: Gauss Collected Works 3-Fold Digit CNNs

- **Trained by:** `Claude Opus 5.6 at reasoning effort max` (Fork 1, 24 Dec 2026) directly on Carl Friedrich Gauss's *Werke* (`178,645` table cells across 14 books; `973,326` self-supervised crops, `7m 49s` on RTX 4080 SUPER).
- **Verified performance:** **`99.48–99.62%`** unseen-page digit accuracy across 3 blind folds; surfaced **`217`** verified table fixes (`125` misread digits + `92` restored decimal points) and **`37`** original print misprints.
- **Canonical public location:** [`KokunoYumeto/gauss-collected-works/tree/main/reading-editions/table-audit`](https://github.com/KokunoYumeto/gauss-collected-works/tree/main/reading-editions/table-audit) (`CC0-1.0`).

---

## 2. Generalized Wave 1 Specialist CNN Web (`v0.2.0-vision-cnns`, `CC0-1.0`)

Generalized by **`Gemini 4 Neon at extra high effort`** (27 Dec 2026) into a DPI-independent, reusable 2-round self-cleaning 3-fold OOF toolkit ([`specialist_kit/`](specialist_kit/README.md)) trained strictly on CPU (`0 MiB` VRAM, zero GPU contention) over `1,696` strictly US+EU public-domain pre-1930 pages (`67` sources across German, English, French, and Italian — zero overlap with `benchmark_18p`, Bianchi Vol. II, Minkowski/Steinitz `M2/M3/M7`, or Cauchy `pp. 1–45`) and evaluated on `77` strictly unseen validation pages plus real unseen benchmark traps.

| Specialist Model | Task / Classes | Input Mode | Round-2 Unseen-Page OOF | Strictly Held-Out 77-Page Test | Selective `p >= 0.95` Acc (Cov.) | Status & Honest Scope |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **`accent_eu_v1`** | European acute/grave accents (`é`, `è`, `e`) | 2-ch (`iso + ctx`) | `99.53%` (`13,593` crops) | **`99.70%`** (`3,977` crops) | **`100.00%`** (`3,157/3,157`, `79.4%`) | **Ready.** Beat Tesseract `2/2` on unseen Bianchi Vol. II `cioè` (`99.92–99.96%`). |
| **`turn_un_iso_v1`** *(recommended for turned letters)* | Turned-letter ink detector (`u` vs `n`) | 1-ch isolated ink + `rot180` turned-type aug | `99.36%` (`23,948` crops) | **`99.04%`** normal / **`99.17%`** `rot180`-turned (`3,011` crops) | **`99.93%`** (`2,903/2,905`, `96.5%`) | **Ready.** Caught unseen Steinitz `M2_p051: Nnll` at **`p = 0.964`** (missed by all 11 VLMs + Gemini); auto-confirmed control `B2_p094: indichiamo` (`p = 0.988`); flagged ink-bled `B2_p573: iudichiamo` below `0.95` (`p = 0.815`) for review. |
| **`digits_confusables_v1`** | Multi-publisher 19c lining digits & confusables (`0–9`, `o`, `I`, `l`) | 2-ch (`iso + ctx`) | **`99.59%`** (`24,387` crops, 67 publishers) | **`99.39%`** (`2,796` crops) | **`99.96%`** (`2,535/2,536`, `90.7%`) | **Ready for lining numerals.** Cross-foundry limit verified honestly: misses Gauthier-Villars oldstyle x-height `0` (use foundry adaptation below). |
| **`cauchy_didot_0o_iso_v1`** | Foundry-adapted 1882 Gauthier-Villars oldstyle `0` vs Roman `o` | 1-ch isolated ink + DPI-norm geometry | `94.96%` (`2,184` crops, `91.9%` `0` recall, `95.3%` `o` recall) | **Live unseen `Cauchy S1 V01 p0028`: `12/12 (100%)`** | — | **Ready (foundry-adapted proof).** Trained in `4m 48s` CPU with **zero gold labels** on Cauchy `pp. 46–536`; caught **`6/6`** unseen `p0028` oldstyle `0`s (`p = 0.65–0.84`, where `dots.mocr` and `Qwen3-VL-8B` both went `0/6`) + **`6/6`** prose `o` controls (`p = 0.96–0.99`). |
| `math_greek_fraktur_v1` | Math `\mathfrak` + rare Greek (`v`, `\nu`, `w`, `\omega`, `\delta`, `\mathfrak`) | 2-ch (`iso + ctx`) | `99.70%` (`8,667` crops) | `99.48%` (`575` crops; **`\mathfrak` `40/40 = 100%` recall, `97.6%` prec**) | `100.00%` (`47/47`) | **Partial / experimental.** `\mathfrak` (`719` train, `40` val) is strong; rare Greek (`\nu`: `31`, `\omega`: `47`, `\delta`: `62` train crops; `0–4` val) is too small-sample yet and needs Wave 2 display-equation harvesting. |
| `turn_un_v1` *(ablation baseline)* | `u` vs `n` with 2-ch neighbor context | 2-ch (`iso + ctx`) | `99.60%` | `99.70%` | `99.97%` | **Superseded by `turn_un_iso_v1`.** Retained to document the visual-audit finding: seeing flanking letters (`i_d`, `N_ll`) in Ch 1 taught a trigram prior that caused misses on real turned letters (`Nnll`, `iudichiamo`). |

---

## 3. Live Production Volume Audits (`audit_transcribed_volume.py`, Zero VRAM, \$0 API Cost)

Ran [`specialist_kit/audit_transcribed_volume.py`](specialist_kit/audit_transcribed_volume.py) on CPU (`0 MiB` VRAM, `~0.34 s/page`) across both locally transcribed volumes of Cauchy's *Œuvres* (**`948` total pages** — `Cauchy S1 V01` `536` pp. in `3m 07s` + completely unseen `Cauchy S1 V02` `412` pp. in `2m 21s`), visually inspecting every single surfaced crop:

- **`accent_eu_v1` (`48,218` checked prose `e`/`é`/`è` glyphs across `948` pages):** **`9 / 9` real catches (`100%` verified precision after separating accent vs `u/n` anchor folding; `0` false positives across `48,218` glyphs!):**
  - `4×` meaning-changing verb/adjective accent errors (`précédent` → `précèdent` on `V01 p0121, p0188, p0286`, `V02 p0103`),
  - `2×` dropped accents (`V01 p0075: egard → égard`, `V02 p0098: Decouverte → Découverte`),
  - `3×` 1882 orthography modernizations caught (`V01 p0032, p0057, p0076: complètement → complétement`, matching the original 1882 acute `é` ink).
- **`cauchy_didot_0o_iso_v1` (`25` pages with `47` isolated math `o` occurrences in `.tex`):** Visually confirmed **`24 / 25`** located scan crops as Gauthier-Villars oldstyle `0` (`p = 0.72–0.91`), catching real math errors like `V02 p0220: \frac{o}{o}`, `V02 p0250: o &= ...`, `V02 p0316: - o,` (actually `> 0.`), `V01 p0186/p0191: o = \int_0 ...`, `V01 p0250: 8× F(o)`, and `V01 p0414: \frac{o}{...}=o` (`1` `\varpi` FP on `V01 p0198`).
- **`turn_un_iso_v1` (`38,256` checked prose `u`/`n` glyphs across `948` pages):** `0` true turned letters in Cauchy Vols. 1–2; only **`2` split-`m` false alarms out of `38,256` glyphs (`0.0052%` FP rate)** (`V01 p0272: formules`, `V02 p0328: maximum`).

## 4. Key Empirical Lessons Built Into `specialist_kit/`

1. **1-channel isolated ink vs 2-channel context:** Seeing neighboring pixels in Channel 1 is a superpower for accents (`é`/`è`) and lining digits vs letters (`0`/`o`, `1`/`I`/`l`), **but a trap for turned-letter detection** (`u` vs `n`) where Channel 1 memorizes spelling bigrams (`N_ll → u`, `i_d → n`). Isolating Channel 0 + adding `rot180` turned-type augmentation (`rot180(u) ↔ n`) fixed `M2_p051: Nnll` from `p(n) = 0.22` → **`0.964`**.
2. **Foundry adaptation beats cross-foundry wishful thinking:** 1882 Gauthier-Villars oldstyle `0` (`24×25 px`) is `22%` shorter and rounder than Roman `o` (`25×32 px`), unlike Abel/Bianchi/German tall lining `0`. Running Claude's self-supervised 2-round loop directly on the target book's own ink (`4m 48s` CPU, zero gold labels) jumped unseen Cauchy `p0028` oldstyle `0` accuracy from **`0/6` → `6/6`** (with `6/6` prose `o` controls intact).

## 5. Planned Wave 2 Specialists
- Display-equation math aligner (`500+` crops each of `\Gamma` vs `I'`, `\omega` vs `w`, `\nu` vs `v`, `\delta` vs `\partial`, Fraktur capitals `\mathfrak{U}/\mathfrak{V}/\mathfrak{W}`).
- Non-European deterministic-sieve companions on our `32,984+` archived primary scan pages: Arabic/Persian *abjad* sexagesimal table cells (al-Bīrūnī, Ulugh Beg), Chinese counting-rod (*suanchou*) cells (Qin Jiushao), Devanāgarī numerals/conjuncts (Bhāskara II, Kerala School), and later writer-adapted handwriting specialists (Quillen notebooks).
