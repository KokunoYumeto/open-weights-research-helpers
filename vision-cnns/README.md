# Specialist Vision CNN Helpers (`vision-cnns/`)

Small, task-specific PyTorch CNNs trained locally by agents to solve narrow, high-precision visual verification bottlenecks at zero API token cost.

## Published Checkpoints
1. **Gauss Collected Works 3-Fold Digit-Verification CNNs (6 checkpoints, `CC0-1.0`):**
   - **Trained by:** `Claude Opus 5.6 at reasoning effort max` (Fork 1, Dec 2026) to audit dense 19th-century numerical tables in Gauss's *Werke*.
   - **Verified performance:** `99.62%` unseen-page digit accuracy; surfaced **`217`** verified table fixes (`125` wrong digits + `92` lost decimal points) and **`37`** original print misprints across Gauss numerical tables.
   - **Canonical public location:** [`KokunoYumeto/gauss-collected-works/tree/main/reading-editions/table-audit`](https://github.com/KokunoYumeto/gauss-collected-works/tree/main/reading-editions/table-audit) (`43` files, commit `b63b743d9b74f4cc1492c5b7f58d6cd4d97420a9`, including `digits/net_0..2.pt`, `digits2/net_0..2.pt`, extraction/audit scripts, `numfix_log.tsv`, and `brackets_log.tsv`).

## Planned Additions
- General-purpose 19th-century print symbol/digit/superscript disambiguation CNNs trained strictly on public-domain pre-1930 scans (`rights_source:public_domain_source`).
