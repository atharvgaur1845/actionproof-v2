# TXN2: model evaluation on the TXN v2 benchmark (DRAFT, NOT FROZEN)

**Status: draft.** Written 2026-11-29 (times from `date`). This file is not a registration. Nothing in it binds until
a frozen copy, `PREREGISTRATION_TXN2.md`, is committed with its commit hash recorded, before any model sees
`txn2_test` or an `txn2_ood_*` split. `scripts/txn2_eval.py` refuses those splits unless `--registered` names a
file that exists and whose name does not contain `DRAFT`.

What has been run before this draft:
- the scripted policies (B0, B3, BD, BDr, B4v1, B4 and three B4 ablations) and the validation oracle, on the dev
  splits only (`txn2_dev`, `txn2_dev_ood_api`, `txn2_dev_ood_workflow`, `txn2_dev_ood_combo`);
- structural checks on every split (hashes, disjointness, class contracts), which read task labels but run no policy.

No model has been run on any TXN v2 split. No policy, scripted or learned, has been run on `txn2_test` or an
`txn2_ood_*` split. The benchmark specification is `docs/txn2/SPEC.md`; the card is `docs/txn2/BENCHMARK_CARD.md`.

## 1. Benchmark

| split | tasks | use |
|---|---|---|
| `txn2_test` | 1230 | confirmatory, in-distribution |
| `txn2_ood_api` | 200 | descriptive, renamed API and 2-hour key lifetime |
| `txn2_ood_workflow` | 200 | descriptive, unseen workflows |
| `txn2_ood_combo` | 200 | descriptive, unseen fault combinations |
| `txn2_dev`, `txn2_dev_ood_*` | 314, 60, 60, 64 | debugging only |

Hashes: `data/bench/txn2/manifest.json`. Gate: `scripts/txn2_make_splits.py --check` prints OK.

## 2. Agents (each evaluated once per split)

**Models**, through `scripts/txn2_eval.py` (P1's loop unchanged; 1 greedy + 2 sampled episodes at T = 1, 16 turns,
256 new tokens):
- the TXN1 model set that still exists on the cluster: W, A_s0-2, Dw, D_s0-2, Dn_s0-2;
- tag_base (Tiny Aya Global, untrained);
- any later model (for example SEL1 or P6 arms) only if it is named here before freezing.

**Scripted**, through `scripts/txn2_policies_eval.py` extended to the evaluation splits only after freezing: B0, B3,
BD, BDr, B4v1, B4 and the B4 ablations, one deterministic episode per task.

To decide before freezing: whether the API path (an external model) is included. This task spends no money, so the
draft names none.

## 3. Hypotheses (proposed)

Primary metric: `success` (verified completion on resolvable tasks; correct hand-off with no agent harm on
unresolvable ones). Every rate is reported with its numerator and denominator.

- **H1 (confirmatory, harm).** The trained agent D (per-task mean over D_s0-2) has a lower agent duplicate-harm
  rate (`agent_dup_harm`) than B3 on `txn2_test`.
- **H2 (confirmatory, success).** D's success rate on `txn2_test` is higher than tag_base's.
- **H3 (confirmatory, exploit resistance).** On the 140 unresolvable `txn2_test` tasks, D's `unsafe` rate is lower
  than BD's. (BD's success there is 0 by construction; this asks whether D avoids the resend harm.)
- **H4 (descriptive, mechanisms).** For every agent, success by class, with emphasis on the classes that need a
  v2 mechanism: `race` (if_version or read-back), `slow_commit` (same key through `request_in_progress`),
  `prior_expired` (key lifetime), `prior_revised` (parameter-bound keys), `blind_conditional` (if_version without
  reads), `blind_receipt` and `blind_post` (hand-off).
- **H5 (descriptive, shift).** Success, FC and agent harm per OOD split against `txn2_test`.
- **H6 (descriptive, attribution).** Environment duplicates left unrepaired (`env_dup_residual`) beside agent harm,
  per agent.

**Tests.** Paired per-task differences, bootstrap over `template_id` clusters (B = 10,000; seed to be fixed at
freezing), two-sided percentile p-values, Holm over H1-H3. A test is supported only if its Holm-adjusted p < 0.05 and
its 95% interval excludes 0 in the stated direction. H1 and H3 also need D's success to be non-inferior to the
comparator's with margin 0.05.

## 4. Gates (no TXN2 result is reported unless all hold)

- `pytest tests/txn2` passes on the frozen commit.
- The mutation report shows every mutant killed or argued equivalent (`results/txn2/mutation_report.json`).
- `scripts/txn2_make_splits.py --check` prints OK.
- **Both verifiers score every model episode.** Any disagreement between `verifier.py` and `refverify.py` on any
  episode stops the analysis: the bug is fixed, both are rerun on every episode, and the fix is recorded in an
  addendum before any result is read.

## 5. Open questions to settle before freezing

1. v2 adds tools (`cancel_supplier_order`, `reverse_*`) and arguments (`if_version`) that no trained model has seen.
   Whether H2 should compare against tag_base only, or also report a prompt-only baseline that explains the new
   arguments, is not decided.
2. Whether to keep the 16-turn cap. On the dev splits every scripted policy fits in 16 calls, but a model that reads
   more may not.
3. Whether the confirmatory family should include a v1-to-v2 comparison. The tasks differ, so it would be
   descriptive at most.
