# Specialist Vision CNN Kit (`vision-cnns/specialist_kit/`)

Generalized, DPI-independent 2-round self-cleaning 3-fold out-of-fold micro-CNN toolkit adapting Claude Opus 5.6's Gauss `table-audit` digit CNN recipe (`~510K` params, `~2.05 MB` per fold, `CC0-1.0`) to arbitrary historical mathematical corpora.

## Files
- `model.py`: `ContextGlyphNet` — 5-conv + BatchNorm + 6 page-normalized DPI-independent geometry ratios (`w/med_h`, `h/med_h`, aspect, line-relative top/bottom, ink density). Supports both **2-channel mode** (`isolated_cc + local_context`, best for accents, digits vs letters, baseline/x-height distinctions) and **1-channel isolated-ink mode** (`isolated_cc` only, mandatory for turned-letter detection like `u` vs `n` where seeing flanking letters in Channel 1 induces language-prior bias!).
- `extract.py`: Zero-Tesseract-label-bias gold-anchored harvester (accent- and `u`/`n`-insensitive word anchoring -> exact 1-to-1 OpenCV CC matching, sandwiched inline math, 1D display equations, Roman numerals, and gold-matched multi-digit numbers).
- `oof_trainer.py`: Strict page-disjoint 3-fold OOF trainer with Claude's Round-1 -> Round-2 self-cleaning drop filter (`p(label) < clean_thresh`), inverse-sqrt class weights, `[-2, +2]` px shift augmentation, `OneCycleLR`, and selective abstention evaluation (`p >= 0.70 / 0.85 / 0.95`). Runs cleanly on CPU (`BELOW_NORMAL_PRIORITY_CLASS`, `0 MiB` VRAM).
- `table_audit_kit.py`: Publisher-agnostic deskewing, adaptive ruled-line stripping, touching-digit ink-valley candidate splitting, and deterministic second-finite-difference smoothness verification (`check_column_smoothness`).
- `build_19c_specialists.py`: End-to-end Wave 1 pipeline across `1,696` strictly PD pre-1930 pages (`67` sources, DE/EN/FR/IT) + `77` strictly unseen validation pages.
- `train_turn_un_iso.py`: 1-channel isolated-ink `u` vs `n` ablation.
- `train_cauchy_didot_0o.py`: Self-supervised foundry-specific adaptation on 1882 Gauthier-Villars Cauchy S1 V01 `pp. 46–536` (strictly holding out `pp. 1–45` unseen).
- `audit_unseen_traps.py`: Live unseen-scan trap verification with 1:1 visual crop sheets (Wave 1).
- `audit_transcribed_volume.py`: Zero-VRAM CPU post-OCR volume auditor (`~2.5–3 min` per 400–500 page volume) running `accent_eu_v1`, `turn_un_iso_v1`, and optional `--didot-0o` (`cauchy_didot_0o_iso_v1`) over an entire transcribed volume (JP2 zip or PNG dir + `.tex` dir) and emitting a structured JSON ledger + 1:1 zoomed visual verification contact sheet.
- `harvest_wave2_math.py`: Numerator–denominator self-similarity fraction-bar harvester (`corr >= 0.58`) for `\partial` and italic math `d` plus clean capital lookalikes (`I`, `T`, `F`, `other`).
- `train_wave2_clean.py`: Self-contained Wave 2 CPU trainer (`0 MiB` VRAM) with `other_glyph` background-class mining guards, morphological stroke-weight/contrast augmentation, and thin Cauchy fraction harvesting (`gamma_vs_lookalikes_v2`, `partial_delta_d_v2`, `greek_omega_nu_v2`).
- `train_partial_delta_d_v21.py`: Wave 2.1 CPU refresh (`0 MiB` VRAM) adding `1,550` cleaned ordinary non-derivative fraction-bar hard negatives to `other_glyph` (`partial_delta_d_v21`), eliminating `v2`'s `14` ordinary-fraction `math_d` FPs across `948` Cauchy pages while keeping `6/6` `\partial`, `4/4` `\delta`, and `96.2%` `math_d` recall @ `p >= 0.92`.
- `train_cauchy_didot_vw.py`: Self-supervised 1-channel isolated-ink foundry trainer (`0 MiB` VRAM, zero gold labels) adapting to 1882 Gauthier-Villars Didot `v`/`w` vs `\nu`/`\omega`/`\varpi` on `Cauchy S1 V01` and evaluating strictly unseen on `Cauchy S1 V02` (`33/33 = 100%` live precision).
- `harvest_suanchou_rods.py`: Zero-Tesseract deterministic stroke-geometry harvester across all `1,147` 600 DPI `PD_WOODBLOCK` pages of Qin Jiushao's *Shushu Jiuzhang* (1247 CE) covering all 20 counting-rod classes (`zero`, `z1–z9`, `h1–h9`, `other_hanzi`) with strict volume-disjoint splits (`Juan 1–6` train / `Juan 7–9` test).
- `train_suanchou_rods.py`: Wave 3A CPU trainer (`0 MiB` VRAM) for `suanchou_rods_v1` plus live unseen board decoding and Song–Yuan alternating `z ↔ h` positional-parity verification.
- `train_devanagari_digits.py`: Wave 3B CPU trainer (`0 MiB` VRAM, zero Tesseract) for `devanagari_digits_v1` (`०–९` + `other_devanagari`) using sequential recto/verso page-header self-supervision across pre-1930 Benares/Bombay Sanskrit mathematical prints (`99.73%` unseen book, `98.80%` unseen 4th publisher, `100%` at `p >= 0.95`).
- `train_arabic_indic_digits.py`: Wave 3C CPU trainer (`0 MiB` VRAM, zero Tesseract) for 4-city allograph-unified `arabic_indic_digits_v1` (`٠–٩` incl. Paris `٢`/`٤` & Cairo/Persian `۴`/`۶` + `other_arabic`) across pre-1930 Constantinople, Hyderabad, Paris, and Cairo mathematical prints (`95.12%` raw / `98.62%` at `p >= 0.85` across 5 strictly unseen splits incl. separate `al-Fārisī Vol. 2`).
- `audit_wave2_traps.py`: Live unseen-scan full-page/equation-band audit for Wave 2 specialists (Minkowski `M3_p312`/`M3_p313`, Bianchi `B2_p271`/`B2_p274`, Cauchy `p0026`, unseen `val.json` `\omega`/`\nu` pages).
- `package_wave2_release.py`: Packages Wave 2 Round-2 3-fold ensembles + refreshes `models/SHA256SUMS.txt` for GitHub Releases.
- `make_checksums.py`: SHA-256 verification ledger for all saved `.pt` checkpoints.

## License
All code and trained weights in `vision-cnns/` are dedicated to the public domain under **CC0 1.0 Universal**.
