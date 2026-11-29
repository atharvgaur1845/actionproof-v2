# Deck v5 evidence map

Every number on every slide, its source and its evidence status. Statuses are never merged:
**math** (exact computation or proof), **registered-supported**, **registered-not-supported**, **registered-untestable**,
**registered-descriptive** (a registered secondary estimate), **descriptive** (post hoc or audit; never a test),
**illustration** (constructed for exposition, not data).

Checked on 2026-11-29 (12:30-12:45 IST) against: `paper/main_v4.tex`, `paper/EVIDENCE_LEDGER_V4.md`, local
`results/theory/*.json`, cluster copies `/scratch/pabitra/actionproof/results/ad/{c1_summary.json,c2/c2_summary.json,conf/*.summary.json}`
(read only), and `claims/claims.yaml` (for TXN, P3, P4, audit numbers whose result files are not in this sparse checkout).

| Slide | Number(s) | Source (file → key) | Status |
|---|---|---|---|
| 1 | G = 8 rollouts (illustrative group size) | AD training uses 8 attempts per task (paper §5) | illustration |
| 2 | c = 0.05; w = 0.68 / 0.30 / 0.02; β = −0.05, −0.05, +1.95 (×1000: +1950) | `scripts/theory/scan.py` `severity()` witness: `verification([0.3, 0.02], [0, 1], [0, 1], c=0.05)`; β from `actionproof/theory/problems.py` (V = 1) | math |
| 2 | vote −0.96 | `results/theory/scan.json` → `severity.grid[]` row p_mild 0.3, p_rare 0.02, L_rare 1, s_rare 1 → `vote` | math |
| 2, 4 | value ΔQ −0.010 → +38.95 | `results/theory/scan.json` → `severity.rescaled_delta_q` = [−0.0100, 38.951] | math |
| 3 | rewards 0.95 / 1.00 / −1; advantages −0.03, +1.22, ±1.29 | computed from the slide-2 rewards, 3 of 8 verify, population std, ε = 0 | illustration |
| 4 | Theorem 1, Corollary 1, Proposition 1 text; ε = 10⁻⁴ | `paper/main_v4.tex` (thm:inv, cor:vote, prop:bern; §2 estimators) verbatim | math |
| 4 | GRPO update −2.961 → −2.961; std-free −0.015 → +57.3 (c 0.05, G 8, π 0.3, ε 0) | `results/theory/scan.json` → `severity.rescale_witness.grpo` = [−2.96103, −2.96103], `.nostd` = [−0.0147, 57.258]; settings in `scripts/theory/scan.py` | math |
| 5 | 731 cells | `results/theory/th1_heldout_summary.json` → `cells_complete` | registered (design) |
| 5 | H1 median abs. error 0.0003 | same → `H1.by_est.*.median_abs_err` (0.00026 / 0.00025 / 0.00022) | registered-supported |
| 5 | H2 721/721 | same → `H2` | registered-supported |
| 5 | H3 152/152; 77/77 where vote ≠ value | same → `H3`, `H3.cells_where_vote_and_delta_q_disagree` | registered-supported |
| 5 | H4 67/69, CI [0.928, 1.000] | same → `H4.grpo_below_0.95` | registered-supported |
| 5 | H5 661/661 | same → `H5` | registered-supported |
| 5 | H6 53/75 = 0.707, threshold 0.90 | same → `H6` | registered-not-supported |
| 5 | H7 3 eligible pairs, 10 required | same → `H7.pairs_pred_diff_ge_0.05`, criteria | registered-untestable |
| 5 | Bayes agreement GRPO 0.596 [0.561, 0.632], std-free 0.970 [0.956, 0.982] | same → `descriptive.{grpo,nostd}.agrees_bayes_cell` | registered-descriptive |
| 5 | 10 estimators, 10 seeds | paper §4 design | registered (design) |
| 6 | warm start VSC 0.687, reads 0.000 | `results/ad/conf/ad_base_warm__cw_conf.summary.json` (vsc 0.68667, reads 0.0; n 300) | registered-descriptive |
| 6 | GRPO 5 runs all 0.687, reads 0.000 | `results/ad/conf/ad_grpo_s{0..4}__cw_conf.summary.json` (identical) | registered-descriptive |
| 6 | std-free per run 0.827, 0.797, 0.823, 0.743, 0.843; mean 0.807; reads 0.93–2.02 | `results/ad/c1_summary.json` → `results.H_nostd.cand_per_seed`; reads from `ad_nostd_s*__cw_conf.summary.json` (0.927–2.017) | registered-descriptive |
| 6 | +0.120, CI [0.088, 0.153] runs fixed; [0.075, 0.167] two-level; 5/5 pairs | `results/ad/c1_summary.json` → `H_nostd.est`, `ci95_runs_fixed`, `ci95_two_level`, `n_positive_same_index` | registered-supported |
| 6 | Holm p = 0.016 = floor (1/252 × 4) | same → `p_perm_one_sided` 0.00397, `p_holm` 0.01587 | registered-supported (degenerate arm) |
| 6 | 300 tasks, 121 faulted; 3.35B; 5 runs | paper §5 | design |
| 6 | sampled reads warm 0.189, GRPO 0.000–0.001, std-free 1.051 (seed 0) | cluster `results/ad/conf/{ad_base_warm,ad_grpo_s*,ad_nostd_s0}__cw_conf.t1_s{0..3}.summary.json` → mean of `reads` over 4 samples (0.1892; 0.0000–0.0008; 1.0508) | descriptive (post hoc) |
| 7 | reads/ep, VSC, faulted VSC per arm (0.000/0.707/0.267; 0.000/0.707/0.267; 2.723/0.883/0.708; 1.810/0.803/0.508; 2.630/0.883/0.708) | `results/ad/c2/c2_summary.json` → `arms.{grpo_c005,grpo_c001,grpo_c000,nostd_c005,nostd_c001}.greedy_{reads,vsc,faulted_vsc}` | registered-supported (one run per arm) |
| 7 | D1 +0.113 [0.077, 0.152] | same → `differences.D1_vsc_nostd_minus_grpo_c001` | registered-supported (one run per arm) |
| 7 | 3/3 primary, 2/2 secondary predictions held | same → `predictions.P1..P5` all true | registered-supported (one run per arm) |
| 7 | 300 tasks, 120 faulted, 5 episodes per task | same → `n_tasks`, `episodes_per_task`; paper §5 | design |
| 8 | c = 0.05; 60% clean; 4 tasks × 8 rollouts, 200 steps; 3.35B | paper §5 | design |
| 8 | 800/800 logged groups share a fault plan | `docs/research/MECHANISM_DIAGNOSTICS.md` (ledger row) | descriptive |
| 9 | B4 0.864 vs D 0.724 (seed 0), 440 tasks | `claims/claims.yaml` TXN-DESC → `results/txn/stats__txn_test.json` (`models.B4.all.VTC.rate`, `models.D_s0.all.VTC.rate`) | descriptive |
| 9 | 308 of 440 (read-free same-key double send) | `claims/claims.yaml` → `results/audit/txn_validity.json` (`policies["BD blind same-key double send"].txn_test.VTC.num`) | descriptive (post-hoc audit) |
| 9 | P3 0.813 vs 0.819, −0.007 [−0.013, −0.001] | `results/p3/p3_summary.json` → `H1.Dn_mean` 0.8126, `H1.D_mean` 0.8193, `delta`, `ci95` | registered-not-supported |
| 9 | P4 renamed tools 0.137 → 0.741; unseen workflow 0.268 → 0.842; 3 seeds | `claims/claims.yaml` P4 → `results/p4/p4_summary.json` (`H1.Dw`, `H1.Dwaug`, `H2.Dw`, `H2.Dwaug`) | registered-supported (SFT warm start only) |
| 9 | P6 | `PREREGISTRATION_P6_ADDENDUM4.md`, `docs/P6_RESULTS.md`: first evaluation invalid; corrected result from `results/p6/p6_summary.json` (registered stats, 3 seeds). Element `#p6-status` in `slides/s09-limits.html` is a placeholder for the integrator. No P6 number is shown. | pending |
| 10 | none | — | — |

Not shown anywhere: TXN v2, ATK1, RG3 and the self-healing loop (no trained-model results; one "next" line on slide 9).

`scripts/s2_numcheck.py` scans only the documents listed under `documents:` in `claims/claims.yaml`; deck v5 is not in
that list, so the checker does not cover these files. This map is the audit trail instead.
| 9b | R1: every GRPO arm within -0.012 to +0.011 of its warm start (IFEval 541, BFCL v4) | `results/r1/r1_summary.json` contrasts `*_vs_warm` | registered (retention) |
| 9b | A15/A16: probe accuracy 1.0 at layer 18 in 25 checkpoints; patching rule 0/5 R_V seeds; ablation rule 5/5 | `results/a16/a16_summary.json` (`trajectory`, `causal`) | registered (decodable; causal not established) |
