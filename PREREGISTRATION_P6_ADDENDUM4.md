# P6 addendum 4 (erratum): the evaluated P6 models omitted the warm start

Written 2026-11-29 12:08 IST, after the registered P6 analysis (`results/p6/p6_summary.json`, commit 221e4e6) was run and read.

## The defect
`actionproof/stage3/train.py` (line 61) loads the merged initial model (`merge(init_adapter, base)`, here the P4
Dw_aug warm start) and trains a **new** LoRA on top of it, so `runs/p6_<arm>_s<k>/final` holds only the RL update.
The registered P6 task body `slurm/p6_train_common.sh` (line 35) then merged that update into the **raw base model**
(`python -m actionproof.train.merge "$out/final" CohereLabs/tiny-aya-global`). Every evaluated "P6" model was
therefore Tiny Aya Global plus the RL update, without the Dw_aug warm start. The project's earlier studies evaluate a
GRPO adapter on top of its warm start (for example P1 arm D: `runs/p1_dwarm/merged` plus `runs/p1_d_s1/final`).

## Consequence
The registered P6 numbers (near-zero verified completion in all six runs; H1-H4 not supported) measure the wrong
models. They are **not** evidence that GRPO continuation destroyed the warm start's transfer, and must not be cited
as a P6 result or a "collapse". The training runs themselves are unaffected: each was trained on top of the correct
Dw_aug warm start, and the six adapters are stored (`outputs/p6_<arm>_s<k>/runs/.../final` in the jobs dataset).

## Correction
The corrected evaluation merges each P6 adapter onto its seed's Dw_aug merged model
(`runs/p4_dwaug_s<k>/merged`) and re-runs the unchanged registered evaluation and analysis (`scripts/p6_eval.py`,
`scripts/p6_stats.py`, same splits, samples and bootstrap seed). Because the defect was found after the original
results were read, the corrected run is reported as a corrected re-evaluation of the registered design, next to this
erratum; the hypotheses and decision rules are unchanged. Until it has run, P6 has no valid result.
