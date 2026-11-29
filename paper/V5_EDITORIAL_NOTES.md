# V5 editorial notes (candidate rewrite of main_v4)

Started 2026-11-29 12:38 IST (from `date`). v4 files are untouched; v5 is `paper/main_v5.tex` +
`paper/submission_v5.tex` + `paper/appendix_v5.tex`, reusing `figures_v4/`, `tables_v4/` and `refs_v4.bib`.

## Pass 1: argument audit of v4

The v4 argument, reduced to its spine:

1. A tool reply is not proof; reading back costs; the right policy weighs how likely each hidden situation is and
   how costly missing it would be.
2. GRPO standardises rewards within a group; in tool environments the group shares one hidden world.
3. Theorem 1: under the shared law, per-world affine rescaling leaves GRPO's expected update unchanged.
4. Corollary 1: with deterministic per-world rewards the update has the sign of the vote V.
5. Proposition (Bernstein/centred): std-free update = (G-1) pi(1-pi) Delta Q under every exchangeable law.
6. Corollary 2: independent worlds do not rescue GRPO (endogenous homogeneity).
7. TH1 tests 1-6 on exact simulations; AD-C1 and AD-C2 test derived predictions on a language agent.

Weaknesses of v4 as an argument (not as evidence):

- The tension is stated but the gap is not positioned: the reader is not told why known normalisation results
  (Dr. GRPO's difficulty bias, Bay & Yearick's identity, Fontana et al.'s AdamW invariance) do not already answer the
  question. Related work comes after the experiments and is one paragraph.
- The central insight ("a vote, not a value") is in the abstract but the theory section opens with a theorem, not
  with the picture that makes it obvious (one world per group, so the divisor is that world's own scale).
- The three experiments are introduced by name, not by the question each answers. In particular the reason AD-C2 is
  needed (AD-C1's GRPO arm did not move, so it cannot by itself say whether GRPO is cost-blind or inert) is buried in a
  caveat.
- "What to do about it" is a recommendation section; the discussion of where the math applies and where the
  language-model evidence stops is spread across limitations.
- P6 appears in the credits plan with "results after this submission"; since then its first evaluation was found
  invalid (PREREGISTRATION_P6_ADDENDUM4.md). v5 must state that and nothing else about P6.

## Claim-to-evidence map (all values as in v4 and EVIDENCE_LEDGER_V4.md)

| Claim in v5 | Evidence | Class | Kept / weakened |
|---|---|---|---|
| Stakes cancel under shared law (Thm 1) | proof, App. B | math | kept, scope unchanged |
| Vote corollary, exact at finite G under deterministic per-world rewards | proof | math | kept |
| Severity x1000: GRPO -2.961 unchanged, std-free -0.015 -> +57.3 | results/theory/scan.json | math | kept |
| Std-free = (G-1)pi(1-pi)Delta Q under every law (A1-A3) | proof | math | kept |
| Independent worlds: always-verify unstable when V<0<Delta Q; 59.7% worked case | proof; scan.json | math | kept |
| TH1: 731 cells, 721/721 decided, 5 of 7 supported, H6 53/75 not supported, H7 untestable (3 < 10 pairs) | results/theory/th1_heldout_summary.json | confirmatory | kept; H6 explanation labelled post hoc |
| Bayes agreement 0.596 / 0.970 / 0.974 | same, descriptive | registered-descriptive | kept |
| AD-C1: 0.687 warm start = GRPO in all five seeds (greedy outcomes); std-free 0.807; +0.120 [0.088, 0.153]; [0.075, 0.167]; Holm p = 0.016 = floor of exact 5v5 test | results/ad/c1_summary.json, conf_summaries | confirmatory | kept; degenerate-arm disclosure moved into the main observation, not a caveat |
| Sampled reads 0.189 / 0.000-0.001 / 1.051 | conf_summaries t1 | descriptive, post hoc | kept, labelled post hoc |
| AWRB +0.192, reads 2.7 | c1_summary, T6 | confirmatory | kept |
| AD-C2: GRPO 0 reads at 0.05 and 0.01, 2.72 at 0; std-free 1.81 -> 2.63; D1 +0.113 [+0.077, +0.152]; 5/5 predictions | results/ad/c2/c2_summary.json | confirmatory, ONE seed per arm | kept; one-seed stated in abstract, section and limitations |
| P3 free reads: 0.813 vs 0.819 | results/p3/p3_summary.json | confirmatory (not supported) | kept, explanation labelled post hoc |
| P4 transfer | practical study | SFT warm-start result, not RL | kept in appendix, labelled SFT |
| P6 | PREREGISTRATION_P6_ADDENDUM4.md | first evaluation invalid; corrected evaluation pending | only status macro \PSixStatus; no P6 numbers |

## Citation audit plan

Only keys in `paper/refs_v4.bib` (metadata checked on arXiv/ACL Anthology on 2026-11-24/28 per the file header).
Newly cited in v5 from that bib (not cited in v4): yu2025dapo, feng2025gigpo, zhu2025stratified, liu2026gdpo,
bereket2025uncalibrated, mroueh2025grpo, howard1966information, schulman2017ppo. Each is described only at the level
of its title/abstract claim. No new bib entries.
