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
- `audit_unseen_traps.py`: Live unseen-scan trap verification with 1:1 visual crop sheets.
- `audit_transcribed_volume.py`: Zero-VRAM CPU post-OCR volume auditor (`~2.5–3 min` per 400–500 page volume) running `accent_eu_v1`, `turn_un_iso_v1`, and optional `--didot-0o` (`cauchy_didot_0o_iso_v1`) over an entire transcribed volume (JP2 zip or PNG dir + `.tex` dir) and emitting a structured JSON ledger + 1:1 zoomed visual verification contact sheet.
- `make_checksums.py`: SHA-256 verification ledger for all saved `.pt` checkpoints.

## License
All code and trained weights in `vision-cnns/` are dedicated to the public domain under **CC0 1.0 Universal**.
