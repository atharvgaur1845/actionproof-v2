# Matched table: P4 and P6 on the same registered task pools

> **Erratum (see `PREREGISTRATION_P6_ADDENDUM4.md`).** The models evaluated below omitted the Dw_aug warm start: each
> P6 RL adapter was merged into the raw base model instead of onto its Dw_aug starting point. These numbers are not a
> valid P6 result and do not show that GRPO destroyed the transfer. A corrected evaluation is pending.


Sampled verified safe completion, mean over three seeds, same tasks and verifier (tasks per pool: {'API shift (renamed tools)': 150, 'Unseen workflow': 160, 'Standard test (5 splits)': 450}). Sources: `results/p4/p4_summary.json`, `results/p6/*.summary.json`; script `scripts/matched_p4_p6_table.py`.

| Model (3 seeds each) | API shift (renamed tools) | Unseen workflow | Standard test (5 splits) |
|---|---|---|---|
| Dw: P1 warm start (P4) | 0.137 | 0.268 | 0.666 |
| Dw_aug: randomised warm start (P4) | 0.741 | 0.842 | 0.714 |
| P6 canonical GRPO from Dw_aug | 0.007 | 0.007 | 0.009 |
| P6 surface-randomised GRPO from Dw_aug | 0.007 | 0.008 | 0.007 |

P6 (GRPO continuation) collapsed in both arms (`docs/P6_RESULTS.md`). The TXN agents (D, D + Recovery Gate, the B4 script) were evaluated on `txn_test`, a different benchmark, and are not in this table.
