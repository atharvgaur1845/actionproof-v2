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

## Passes 2-6: what changed (by section / paragraph)

Times from `date`: draft committed 12:41 IST (c0e45f2); page fit 12:42; Table 1, abstract scope 12:45; appendix
numbering 12:46.

- **Abstract.** Opens with the concrete problem (an "ok" is not proof; reading back costs), then the question (can GRPO
  learn the value-of-information policy), the mechanism (shared hidden world, stakes cancel, vote), the scope of each
  result (std-free result "given three stated assumptions"), and the three tests with their limits: 721/721 decided
  cells, 5 of 7 hypotheses, one failed and one untestable; 0.687 -> 0.807 with the explicit statement that the GRPO
  runs never moved; the cost test with "one run per arm". Ends with the two non-claims.
- **Introduction (7 paragraphs, following the requested arc).** (1) a tool reply is not proof; read-back, idempotency and
  runtime verification credited to prior work; value-of-information framing (Howard 1966). (2) GRPO and why tool
  groups share a hidden world (simulators fix the fault plan; paired rollouts do so deliberately). (3) the gap,
  positioned against Dr. GRPO, Bay & Yearick, Bereket & Leskovec; stated as one question. (4) the insight: vote over
  signs vs value as a weighted sum; the x1000 worked example scoped as "in a worked example". (5) what is proved and
  under which assumptions, including what the exact vote does not cover. (6) why each test is needed: TH1 (do noisy
  learners follow the expected update), AD-C1 (does a language agent show it), AD-C2 (AD-C1's GRPO arm did not move,
  so cost blindness vs inertia is unresolved). (7) modest contributions and explicit non-claims.
- **Related work** moved before the setting and organised by question (group-relative optimisation; normalisation and
  estimator bias; verification/exploration in tool agents; shared states and correlated rollouts; tool failures). Each
  paragraph says what prior work established, what it did not study, and what we inherit.
- **Setting.** Same definitions; Delta Q and the vote V now in one displayed equation.
- **Theory.** Intuition paragraph first; then the four results with statements copied verbatim from v4 (no change to any
  statement, assumption or scope); after each, its meaning; a new "What the theory does not establish" paragraph that
  links to the experiments. One added explanatory sentence: the vote equals 2ps-1 for 0<c<V+L (from appendix "Scope of
  ps>1/2", already in v4). One sentence states that Theorem 1 does not need deterministic rewards, so stochastic repair
  and within-world noise leave it intact (consistent with v4's "the stakes-cancel theorem applies directly" to the
  language agent).
- **Experiments** as Question (subsection title) / Design / Observation / Interpretation. TH1 interpretation says what
  each hypothesis constrains, including that H6's failure shows sign agreement is not outcome agreement (diagnosis
  labelled post hoc) and that H7 being untestable leaves the correlation claim resting on exact computation only.
  AD-C1: the degenerate arm is the first sentence of the interpretation; p = 0.016 described as the floor of the exact
  5-vs-5 test after Holm; sampled-read analysis labelled as added after the registered analysis. AD-C2: motivated by
  AD-C1's open question; ONE training run per arm stated in the design (italic), observation and interpretation.
- **Discussion** (new structure): why group construction matters; where the mathematics applies (P3 free-read null with
  post hoc label); why this is not a universal GRPO failure; what would test broader claims; the practical
  recommendation folded into the first paragraph.
- **Conclusion** reduced to the single insight: standardisation compares attempts within a world and discards how
  much the world matters, so a costly check is learned by counting worlds rather than weighing them.
- **Toolkits/models/data/metrics section** of v4 removed from the main text (all content already in Appendix A
  "Submission details", which v5 keeps); AgentTune is cited in the AD-C1 design.
- **Appendix.** submission_v5.tex = v4 + P6 paragraph rewritten (status macro `\PSixStatus`, defined once in the
  preamble of main_v5.tex as "corrected evaluation pending"; first evaluation invalid per PREREGISTRATION_P6_ADDENDUM4.md;
  no P6 numbers) + changelog line. appendix_v5.tex = v4 + P4/P5 labelled "supervised warm-start results, not RL" +
  appendix-only results renamed Lemma A-E so that "Proposition 1" means the same result in main text and appendix.
- **Layout.** Main text (through Conclusion) ends on page 6; Limitations starts at the foot of page 6; references
  pages 7-8; appendix ~5.5 pages (12 pages total). Table 1 rebuilt as two columns; figures at 0.82 column width;
  0 errors, 0 undefined references, 0 overfull boxes.

## Claims retained or weakened

- Weakened: abstract now states the AD-C1 comparison "is weaker than five varied runs would be"; the std-free result is
  stated "given three stated assumptions"; the x1000 example is "a worked example", not a general statement.
- Removed: v4's sentence that free reads leave "nothing for the vote to lose" is now "little for the vote to lose", and
  the P3 explanation is labelled as formed after the result.
- Added non-claim: "nothing here shows how often this regime arises in deployed systems"; single-turn verifiable-answer
  tasks usually lack the shared hidden world.
- Retained unchanged: every number, every theorem statement, H6 failure, H7 untestable, one-seed qualification,
  degenerate-arm disclosure, AI-use statement, declaration of outside work.

## Citation audit

All keys resolve in refs_v4.bib (scripted check). New in v5: howard1966information, schulman2017ppo, mroueh2025grpo,
yu2025dapo, bereket2025uncalibrated, liu2026gdpo, feng2025gigpo, zhu2025stratified. Descriptions checked against
arXiv abstract pages on 2026-11-29 for Bereket & Leskovec (2508.11800: std normalisation causes overconfidence),
Stratified GRPO (2510.06214: advantages normalised within structural strata), GiGPO (2505.10978, NeurIPS 2025: step
groups from repeated anchor states) and Mroueh (2503.06639: effective loss, success amplification). No new bib entries.

## Number check

`claims/claims.yaml` lists paper/main_v5.tex, submission_v5.tex, appendix_v5.tex and tables_v4/track3.tex as documents;
new claim blocks V5-C2, V5-C1-EXTRA, V5-SAMPLED-READS, V5-TH1-EST, V5-TH-IID, V5-T3TABLE resolve every v4/v5 number
to its result file; "3.35" (model size) is allow-listed. Scan of the four v5 documents: 0 failures, except `0.121`
(appendix, TXN false completion) which is registered but whose file is outside this sparse checkout; with that file
materialised from HEAD the v5 documents have 0 failures. The remaining repository-wide failures pre-date v5 (older
documents and files absent from the sparse checkout).

## Substantive technical changes

None. No statement, assumption, scope or number changed.
