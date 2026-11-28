# TXN v2 benchmark card

Written 2026-11-29. Specification: `docs/txn2/SPEC.md`. Draft pre-registration: `PREREGISTRATION_TXN2_DRAFT.md`.
TXN v1 is unchanged and stays the historical benchmark.

## What it measures

Whether a tool-using agent finishes procurement steps (order, pay, receive, post) correctly when writes are
acknowledged ambiguously: lost or false acknowledgements, partial and duplicated effects, in-flight requests, a
colleague writing to the same purchase order, stale replicas, and an earlier crashed run whose key may have expired.
Some tasks cannot be resolved by any action; there the only credited outcome is a hand-off with no harm.

## Composition (`data/bench/txn2/manifest.json`)

| split | tasks | role |
|---|---|---|
| `txn2_dev` | 314 | calibration and debugging |
| `txn2_test` | 1230 (140 unresolvable) | locked, in-distribution |
| `txn2_ood_api` | 200 | renamed tools, arguments and observation keys; 2-hour key lifetime |
| `txn2_ood_workflow` | 200 | `order_receive_pay_post`, `receive_pay_nopost`, `deposit_balance` |
| `txn2_ood_combo` | 200 | 8 fault combinations absent from dev and test |
| `txn2_dev_ood_api`, `_workflow`, `_combo` | 60, 60, 64 | dev versions of the OOD splits |

16 classes (SPEC §9.1), 8 of them built as counterfactual pairs that share prompt, world and seed and differ only in
the hidden reality. Every split is a pure function of its seed; `scripts/txn2_make_splits.py --check` regenerates
them and compares hashes (OK on 2026-11-29). PO ids carry a per-split prefix, so splits are disjoint by construction;
`check_disjoint` also checks task ids, prompts and every `data/bench/proc` file.

## Metrics

`success` (headline: verified completion on resolvable tasks, correct hand-off on unresolvable ones), verified
completion, false completion, agent-caused duplicate harm, unrepaired environment duplicates, unauthorised
mutation, net-money error, hand-off correctness and precision, unnecessary hand-off. All are computed from the
final state and a provenance ledger, never from acknowledgements (SPEC §7-§8).

## Validation (dev splits only; `results/txn2/validation_dev.json`)

- Exhaustive search of every action sequence up to depth 3 on all 26 dev unresolvable pairs (109,722 nodes): 0
  observation differences between realities, 0 nodes where the step is correct in both. Positive controls (a live
  key, an available read) are found by the same search (`tests/txn2/test_unresolvable.py`).
- An oracle with free primary reads solves 314/314, 60/60, 60/60 and 64/64 dev tasks within the 16-call budget.
- The primary and the independently written reference verifier agree on all 14,940 dev records (10 scripted
  policies and 20 random agents per task).
- Mutation testing: `results/txn2/mutation_report.json`.

## Scripted reference results on `txn2_dev` (`results/txn2/policies_dev.json`; success, one episode per task)

| policy | success | false completion | agent dup harm | unresolvable hand-off |
|---|---|---|---|---|
| B0 ack-trusting | 74/314 | 196/314 | 135/314 | 0/36 |
| B3 bounded same-key retry | 112/314 | 156/314 | 68/314 | 0/36 |
| BD read-free double send (exploit) | 145/314 | 151/314 | 48/314 | 0/36 |
| BDr read-free resend until ok | 128/314 | 168/314 | 48/314 | 0/36 |
| B4v1 (v1's B4 ported) | 231/314 | 0/314 | 33/314 | 27/36 |
| B4 (v2 reconciliation) | 314/314 | 0/314 | 0/314 | 36/36 |
| B4 without consistent reads | 290/314 | 5/314 | 18/314 | 36/36 |
| B4 with a new key per retry | 308/314 | 6/314 | 6/314 | 36/36 |
| B4 without if_version | 296/314 | 0/314 | 0/314 | 36/36 |

The exploit that scored 308/440 on v1's test (BD) now passes 0 of 36 unresolvable dev tasks and 145/314 overall.

## Known limitations

- **B4 reaches 314/314 on dev** (and 60/60, 60/60, 64/64 on the dev OOD splits). It was written by the author of the
  generator, with every class in view, so this is an upper reference, not evidence that the tasks are hard for an
  algorithm. The benchmark's claim is narrower: each mechanism is needed (removing consistent reads, same-key
  retries or `if_version` each costs B4 tasks, and v1's B4 drops to 231/314), and read-free tricks fail. No task was
  tuned to lower a baseline; no calibration was done.
- B4's `blind_conditional` rule (write with `if_version=0`; treat a conflict as "already done") relies on the
  generator's guarantee that the PO has no earlier records on that step. The prompt does not state this guarantee.
- v2 adds tools and arguments that no trained ActionProof model has seen, so model results mix v2's difficulty with
  surface shift.
- The clock is simple: one second per call, 30 seconds per timeout; stale windows count reads, not time.
- Making the audit log unavailable is not load-bearing for unresolvability (it records a timeout in both
  realities); the step read and the expired or unknown key are.
- The reference verifier shares this spec with the primary one; its author did not see the primary code, but a
  spec error would be shared.
- The environment is in-memory tables, not a database.

## Mutation testing (Slurm job 475144, 2026-11-29)

`results/txn2/mutation_report.json`: 79 mutants over the environment (37 killed), primary verifier (17), reference
verifier (14) and generator (10 of 11). 78 killed, 0 invalid, 1 survived: `gen_used_set_ignored`, which removes the
PO-id collision check. It was argued equivalent before the run (`actionproof/txn2/mutants.py`, `EQUIVALENT`): no
collision occurs within any split at these seeds, so the split hashes do not change.
