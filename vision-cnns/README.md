# Specialist Vision CNN Helpers (`vision-cnns/`)

Small, task-specific PyTorch micro-CNNs (`~506K–510K` parameters, **`~2.0 MB` per fold**) trained locally from scratch on public-domain pre-1930 mathematical print to solve narrow, high-precision visual verification bottlenecks at **\$0 API cost** and **100% `CC0-1.0` weights** (zero upstream model license encumbrance).

All generalized scripts live in [`specialist_kit/`](specialist_kit/README.md), all training/live-trap benchmark JSONs and SHA-256 checksums live in [`models/`](models/), and all trained `.pt` weights are distributed via GitHub Releases:
- **Wave 1 (`v0.2.0-vision-cnns`):** [`v0.2.0-vision-cnns`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/tag/v0.2.0-vision-cnns) (`accent_eu_v1`, `turn_un_iso_v1`, `digits_confusables_v1`, `cauchy_didot_0o_iso_v1`, `math_greek_fraktur_v1`)
- **Wave 2 (`v0.5.0-vision-cnns-wave2`):** [`v0.5.0-vision-cnns-wave2`](https://github.com/KokunoYumeto/open-weights-research-helpers/releases/tag/v0.5.0-vision-cnns-wave2) (`partial_delta_d_v2`, `greek_omega_nu_v2`, `gamma_vs_lookalikes_v2`)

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

## 3. Wave 2 Math-Symbol Specialists (`v0.5.0-vision-cnns-wave2`, `CC0-1.0`)

Trained purely on CPU (`0 MiB` VRAM, `~38 min` total via [`specialist_kit/train_wave2_clean.py`](specialist_kit/train_wave2_clean.py)) by **`Gemini 4 Neon at extra high effort`** (27 Dec 2026) to attack the hardest math-symbol confusions left behind by 3B–8B local VLMs (`\partial` vs `\delta` vs italic `d`, `\omega`/`\nu` vs `w`/`v`, and broken-serif `\Gamma` vs `I'`/`T`/`F`).

Two empirical engineering fixes discovered during 1:1 visual audits are baked into Wave 2:
1. **Explicit `other_glyph` background class (`4,480` diverse non-target CCs)** during both OOF seed mining and Round-1/Round-2 training — lifted mined `\delta` visual purity from `~60%` → **`15/15 (100%)`**, mined `\omega` from `~40%` → **`15/15 (100%)`**, and mined `\nu` from `~15%` → **`13/15 (86.7%)`**, and eliminated out-of-set `)`/`t^2`/`y` full-page false positives.
2. **Stroke-weight & contrast augmentation + self-supervised thin Cauchy fraction harvesting (`pp. 46–536`, strictly holding out `pp. 1–45`)** — broke the Bianchi-boldness shortcut and jumped `partial_delta_d_v2` on completely unseen 1882 French Cauchy `p0026` from **`0/4` → `6/6 (100%)`**.

| Specialist Model | Task / Classes | Round-2 Unseen-Page OOF | Strictly Held-Out `val` (`p >= 0.95` Acc / Cov.) | Live Unseen-Scan Visual Audit (`audit_wave2_traps.py`) | Status & Honest Scope |
| --- | --- | ---: | ---: | --- | --- |
| **`partial_delta_d_v2`** | `\partial`, `\delta`, italic math `d`, `other_glyph` | `98.74%` (`6,888` crops; `\partial` `99.3%` rec, `\delta` `99.7%` rec) | `97.60%` raw / **`99.18%`** (`89.7%` cov; `\partial` `72/72 = 100%` rec) | Completely unseen 1882 French Cauchy `p0026` display equations (`154` glyphs): caught **`6/6 (100%)` `\partial`** (`p = 0.954–0.989`) + **`4/4` intact `\delta`** (`p = 0.936–0.987`, plus `1` broken-hook `\delta` at `0.676`), **`0` FPs** across all `154` glyphs. | **Ready.** Works across both bold Italian/German and thin light French Didot print. |
| **`greek_omega_nu_v2`** | `latin_v`, `\nu`, `latin_w`, `\omega`, `other_glyph` | `99.36%` (`7,706` crops; `\omega` `99.6%` prec / `99.0%` rec; `\nu` `98.0%` prec / `100.0%` rec) | `97.66%` raw / **`99.30%`** (`86.0%` cov) | Full-page unseen scans: **`12/12 (100%)` pure `\omega`** (`p = 0.995–0.999`, unseen German author) + **`8/8 (100%)` pure `\nu`** (`p = 0.999`, unseen English Cayley) + **`0` false `\omega`/`\nu`** on unseen Cauchy `p0026` Didot `v_0`/`w_0` controls (`1` low-conf `0.850` FP on an Abel double prime `''`, filtered out by `p >= 0.95`). | **Ready (use `p >= 0.95` gate).** |
| **`gamma_vs_lookalikes_v2`** | `\Gamma`, `I`, `T`, `F`, `cap_other`, `other_glyph` | `99.41%` (`4,910` crops; `\Gamma` `99.75%` prec / `100.0%` rec) | `97.93%` raw / **`99.18%`** (`84.3%` cov; `\Gamma` `7/7 = 100%` rec) | Unseen Minkowski `M3_p312` + `M3_p313` (`1,726` capital CCs): surfaced **`2/6` broken-serif `\Gamma'` traps (`p = 0.808, 0.740`) with `0` FPs** across both full pages (`4/6` ultra-broken stems stayed `< 0.70`). Unseen Bianchi `B2_p271`: caught **`3/4` bold `\Gamma`s** (`p = 0.986–0.997`), but blind full-page scanning fired on **`5×` Italian prose `l'`** (`p = 0.85–0.96`, mimicking broken `\Gamma'` in Ch 1) + `1` faded `F`. | **Ready for targeted math-mode verification only.** Do NOT run blind over Italian/French prose (`l'` false alarms); apply to `$...$` disagreements (`\Gamma` vs `I'`/`T`/`F`) or gate intact `\Gamma` by `w/h >= 0.55`. |

---

## 4. Live Production Volume Audits (`audit_transcribed_volume.py`, Zero VRAM, \$0 API Cost)

Ran [`specialist_kit/audit_transcribed_volume.py`](specialist_kit/audit_transcribed_volume.py) on CPU (`0 MiB` VRAM, `~0.34 s/page`) across both locally transcribed volumes of Cauchy's *Œuvres* (**`948` total pages** — `Cauchy S1 V01` `536` pp. in `3m 07s` + completely unseen `Cauchy S1 V02` `412` pp. in `2m 21s`), visually inspecting every single surfaced crop:

- **`accent_eu_v1` (`48,218` checked prose `e`/`é`/`è` glyphs across `948` pages):** **`9 / 9` real catches (`100%` verified precision after separating accent vs `u/n` anchor folding; `0` false positives across `48,218` glyphs!):**
  - `4×` meaning-changing verb/adjective accent errors (`précédent` → `précèdent` on `V01 p0121, p0188, p0286`, `V02 p0103`),
  - `2×` dropped accents (`V01 p0075: egard → égard`, `V02 p0098: Decouverte → Découverte`),
  - `3×` 1882 orthography modernizations caught (`V01 p0032, p0057, p0076: complètement → complétement`, matching the original 1882 acute `é` ink).
- **`cauchy_didot_0o_iso_v1` (`25` pages with `47` isolated math `o` occurrences in `.tex`):** Visually confirmed **`24 / 25`** located scan crops as Gauthier-Villars oldstyle `0` (`p = 0.72–0.91`), catching real math errors like `V02 p0220: \frac{o}{o}`, `V02 p0250: o &= ...`, `V02 p0316: - o,` (actually `> 0.`), `V01 p0186/p0191: o = \int_0 ...`, `V01 p0250: 8× F(o)`, and `V01 p0414: \frac{o}{...}=o` (`1` `\varpi` FP on `V01 p0198`).
- **`turn_un_iso_v1` (`38,256` checked prose `u`/`n` glyphs across `948` pages):** `0` true turned letters in Cauchy Vols. 1–2; only **`2` split-`m` false alarms out of `38,256` glyphs (`0.0052%` FP rate)** (`V01 p0272: formules`, `V02 p0328: maximum`).
- **Wave 2 `partial_delta_d_v2` (`--math-deriv`, `1,434` self-similar fraction bars across `948` pages in `3m 52s` CPU):** **`0` false positives across all `1,434` fraction bars for `\partial`**, and cleanly caught a silent `dots.mocr` `\ldots` repetition-loop truncation on **`Cauchy S1 V01 p0320`** (`CNN 16× \partial` vs `12` in `.tex` — `dots.mocr` dropped the entire bottom eq. (3) containing 3 display lines / 12 partial derivatives!). *Honest finding from this audit:* `math_d` fired `14` false alarms on ordinary non-derivative fractions (`h/h^2`, `u/u^2`, `1/(1-x)`) because `other_glyph` training crops lacked horizontal fraction bars in Ch 1, so `audit_transcribed_volume.py --math-deriv` scopes blind fraction-bar alerting to `partial` & `delta` (fixing `math_d` requires adding non-derivative fraction crops to `other_glyph`).

## 5. Key Empirical Lessons Built Into `specialist_kit/`

1. **1-channel isolated ink vs 2-channel context:** Seeing neighboring pixels in Channel 1 is a superpower for accents (`é`/`è`) and lining digits vs letters (`0`/`o`, `1`/`I`/`l`), **but a trap for turned-letter detection** (`u` vs `n`) where Channel 1 memorizes spelling bigrams (`N_ll → u`, `i_d → n`). Isolating Channel 0 + adding `rot180` turned-type augmentation (`rot180(u) ↔ n`) fixed `M2_p051: Nnll` from `p(n) = 0.22` → **`0.964`**.
2. **Foundry adaptation beats cross-foundry wishful thinking:** 1882 Gauthier-Villars oldstyle `0` (`24×25 px`) is `22%` shorter and rounder than Roman `o` (`25×32 px`), unlike Abel/Bianchi/German tall lining `0`. Running Claude's self-supervised 2-round loop directly on the target book's own ink (`4m 48s` CPU, zero gold labels) jumped unseen Cauchy `p0028` oldstyle `0` accuracy from **`0/6` → `6/6`** (with `6/6` prose `o` controls intact).
3. **Always include an `other_glyph` background class + stroke-weight augmentation:** Without an explicit `other_glyph` sink class, OOF seed mining pulls parentheses/punctuation into rare Greek symbols (`40–85%` junk); without stroke/contrast jitter, `\partial` models overfit bold Italian print and fail `0/4` on thin French Didot print. Adding both brought Cauchy `p0026` `\partial` from `0/4` → `6/6` (`0` FPs) and mined `\delta`/`\omega` contact sheets to `15/15 (100%)` purity.

## 6. Planned Wave 3 Specialists
- Non-European deterministic-sieve companions on our `32,984+` archived primary scan pages: Arabic/Persian *abjad* sexagesimal table cells (al-Bīrūnī, Ulugh Beg), Chinese counting-rod (*suanchou*) cells (Qin Jiushao), Devanāgarī numerals/conjuncts (Bhāskara II, Kerala School), and later writer-adapted handwriting specialists (Quillen notebooks).
