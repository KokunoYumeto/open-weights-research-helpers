# Specialist Mathematical Translation Helpers (`translation/`)

*Status: Scaffolding & Rights-Boundary Phase (no adapters released yet).*

## Rights & Terms-of-Service Boundary (Strict Pre-Condition)
Before training or publishing any local open-weight mathematical translation model here:
1. **No copyrighted source prose** (e.g., Alexander Grothendieck's Montpellier manuscripts, EGA/SGA, Serre, Illusie, Verdier, or EU-80-year-protected works such as Erich Hecke d. 1947) may be included in public training data or public CC0 datasets.
2. **No privacy-held leaves** (`Circulation.tsv` 173 leaves).
3. **No Frontier-ToS-restricted distillation into public weights:** Existing Frontier-model translations (GPT-6 Sol / Claude Opus) must not be treated as public CC0 training data unless explicitly permitted under applicable terms; public open-weight translation adapters must train strictly on public-domain parallel mathematical editions (e.g., pre-1931 aligned classical works + verified public-domain glossaries) or cleanly cleared CC0 original material.

## Planned First Permissive Pilot
- Parallel classical 19th-century public-domain mathematical prose + LaTeX preservation benchmarks (French/German/Italian -> English) on `Apache-2.0` `Qwen3.5-4B` / `Qwen3-14B`, with deterministic automatic gates checking exact LaTeX command preservation, equation/tag parity, and glossary adherence.
