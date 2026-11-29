# P6 results (corrected re-evaluation of the registered design, all three seeds)

**Read first.** The first registered evaluation of P6 was invalid: each RL adapter was merged into the raw base model
instead of onto its Dw_aug warm start, so the evaluated models did not contain the warm start
(`PREREGISTRATION_P6_ADDENDUM4.md`). Its outputs are kept, unchanged, in `results/p6_invalid_rawbase/` and must not be
cited. The defect was found after the invalid results had been read. The corrected evaluation below re-merges the same
six trained adapters onto their seeds' Dw_aug models and re-runs the unchanged registered evaluation
(`scripts/p6_eval.py`, tasks `slurm/tasks/2330_p6_reeval_s*.sh`, cluster H200 and A100, 2026-11-29) and analysis
(`scripts/p6_stats.py`, bootstrap seed 20261129). Hypotheses and decision rules are unchanged; because the correction
came after the first results were seen, read this as a corrected re-evaluation of the registered design.

Output: `results/p6/p6_summary.json`; per-run summaries `results/p6/*.summary.json`.

| Registered test | Estimate | 95% CI | Seed deltas | Outcome |
|---|---|---|---|---|
| H1 surface-randomised vs canonical RL, held-out API | -0.001 | [-0.007, +0.004] | -0.002, +0.002, -0.003 | not supported |
| H2 surface RL retains API transfer (vs P4 Dw_aug, margin -0.03) | +0.016 | [+0.006, +0.027] | +0.007, +0.020, +0.020 | supported |
| H3 surface RL retains unseen-workflow transfer | +0.071 | [+0.056, +0.087] | +0.066, +0.056, +0.092 | supported |
| H4 surface RL retains canonical performance | +0.154 | [+0.133, +0.174] | +0.158, +0.166, +0.137 | supported |
| False-completion guardrail (surface vs Dw_aug, canonical, upper margin +0.02) | -0.166 | [-0.187, -0.145] | -0.166, -0.187, -0.144 | passes |

Sampled verified completion (VSC) and false completion, mean over three seeds:

| Split | VSC Dw_aug (SFT) | VSC P6 canonical | VSC P6 surface | FC Dw_aug | FC P6 canonical | FC P6 surface |
|---|---|---|---|---|---|---|
| `s4_api` | 0.741 | 0.758 | 0.757 | 0.046 | 0.026 | 0.026 |
| `s4_wf4` | 0.809 | 0.868 | 0.873 | 0.077 | 0.024 | 0.019 |
| `p1_test_full` | 0.683 | 0.808 | 0.797 | 0.222 | 0.034 | 0.047 |
| `p1_test_pp` | 0.506 | 0.900 | 0.872 | 0.478 | 0.085 | 0.114 |
| `p1_test_rec` | 0.853 | 0.905 | 0.901 | 0.070 | 0.025 | 0.028 |
| `p1_test_wf4` | 0.896 | 0.971 | 0.979 | 0.083 | 0.024 | 0.014 |
| `p1_test_combo` | 0.625 | 0.825 | 0.822 | 0.358 | 0.165 | 0.164 |

**Finding.** GRPO continued from the P4 randomised warm start kept its transfer and improved on it: on the held-out
renamed-tool API (H2), the unseen four-step workflow (H3) and the canonical test splits (H4) the surface-randomised arm
is at least as good as Dw_aug and better, and false completion on the canonical splits falls (guardrail passes).
Surface randomisation during RL added nothing measurable over canonical GRPO on the held-out API (H1 not supported):
both arms reach about the same scores, so the gain comes from RL from the stronger warm start, not from the
randomised surfaces. One simulator and one model family.
