# P6 results (registered analysis, all three seeds)

> **Erratum (see `PREREGISTRATION_P6_ADDENDUM4.md`).** The models evaluated below omitted the Dw_aug warm start: each
> P6 RL adapter was merged into the raw base model instead of onto its Dw_aug starting point. These numbers are not a
> valid P6 result and do not show that GRPO destroyed the transfer. A corrected evaluation is pending.


Run 2026-11-29: seeds 0-2 of both arms on HF Jobs H200 (addenda 1 and 3); analysis `scripts/p6_stats.py` (task 2320)
after `freeze_p6.py --check` passed. Output: `results/p6/p6_summary.json`; per-run summaries `results/p6/*.summary.json`.

| Registered test | Estimate | 95% CI | Seed deltas | Outcome |
|---|---|---|---|---|
| H1 surface-randomised vs canonical RL, held-out API | +0.0006 | [-0.0028, +0.0039] | -0.0017, +0.0017, +0.0017 | not supported |
| H2 surface RL retains API transfer (vs P4 Dw_aug) | -0.734 | [-0.793, -0.672] | -0.753, -0.737, -0.712 | not supported |
| H3 surface RL retains unseen-workflow transfer | -0.833 | [-0.869, -0.795] | -0.842, -0.847, -0.811 | not supported |
| H4 surface RL retains canonical performance | -0.707 | [-0.737, -0.676] | -0.701, -0.692, -0.727 | not supported |
| False-completion guardrail (surface vs Dw_aug, canonical) | -0.115 | [-0.141, -0.088] | | passes |

**Finding.** GRPO continuation from the P4 Dw_aug warm start collapsed in all six runs, in both arms. Greedy verified
completion is at most 0.05 on every split, and the registered differences from Dw_aug are -0.71 to -0.83 (table above). The collapse is behavioural, not a parsing
failure: of 600 `p1_test_full` episodes of `P6S_s0`, 389 end with no tool call, 104 hit the 16-turn limit and 107 end
with a report; the agent re-runs steps the workflow does not ask for and refunds valid payments, leaving duplicate
unrefunded payments in 0.83-0.89 of `s4_api` episodes. The guardrail "passes" only because a collapsed agent rarely
claims success.

**What this means.** Surface randomisation during RL did not preserve P4's transfer, because the RL stage itself
destroyed the warm start's competence. P4's randomised demonstrations remain the best transfer result; the P6 recipe
should not be used. The cause (learning rate, KL weight or reward on these warm starts) was not diagnosed and no
post-hoc rerun is reported. Adapters: `runs/p6_{canonical,surface}_s{0,1,2}/final` (HF `actionproof-jobs`, outputs/).
