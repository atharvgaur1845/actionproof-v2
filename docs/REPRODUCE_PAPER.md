# Reproducing the main paper

Paper: `paper/main_v5.pdf`, *The Hidden World in the Group: How GRPO Mislearns Costly Verification in Agentic RL*.

Everything below runs from a fresh clone plus **anonymous** Hugging Face access (no token). It is reported at four
separate levels, and the levels are not interchangeable:

| Level | What it establishes | What it does not establish |
|---|---|---|
| (a) exact analytical reproduction | The TH1 testbed (731 registered held-out cells) is regenerated from its registered seed with the repository's theory code, and every committed row, the registered H1-H7 analysis and the post-hoc H6 table come out the same. | Nothing about the language-model experiments. |
| (b) recomputation from released episodes | The AD-C1 and AD-C2 statistics in the paper follow from the released evaluation episodes through the registered statistics scripts, unchanged. Every per-model evaluation summary follows from its episodes. | **This is not a model reproduction.** No model is trained or run; the episodes are taken as given. |
| (c) artifact integrity | The released adapters are the files listed in `release/HIDDEN_WORLD_ADAPTERS.json` (HF revision and per-file sha256). The released dataset copies of the theory shards and summaries are byte-identical to the repository copies the paper's numbers resolve to. | That the adapters produce the episodes (that needs (e) below). |
| (d) number check | Every published number resolves through `claims/claims.yaml` to a committed result file (`scripts/s2_numcheck.py`). | That the result files are right; that is (a) and (b). |

## One command

```bash
pip install -e ".[dev]" huggingface_hub pyyaml          # Python >= 3.12, numpy, scipy
python scripts/verify_paper.py --all                     # quick theory mode, about 6 min with 4 workers
python scripts/verify_paper.py --all --theory-mode full --workers 32   # every TH1 cell simulated, about 13 min on 32 cores
```

Per part: `--theory [--theory-mode quick|full] [--stride 25]`, `--episodes`, `--adapters`, `--numcheck`.
`--json-out FILE` writes the checks as JSON. Downloads go to `~/.cache/actionproof_verify` (`--cache`).
On the cluster: `sbatch --export=ALL,MODE=full slurm/theory/verify_paper.sh` (CPU only).

**Theory modes.** `quick` computes the exact mean-field predictions and all cell quantities for all 731 cells x 10
estimators, runs the full sampled-group training simulations (10 registered seeds per estimator) for every 25th cell
(30 cells), and reruns the registered analysis on the *released* shards. `full` simulates all 731 cells (about 6
CPU-hours) and reruns the registered analysis on the *regenerated* shards. The table below says which ran.

## Group-level training table

`scripts/theory/training_groups.py --download` rebuilds every GRPO group of the 31 released hidden-world training runs
(24,800 groups = 31 runs x 200 steps x 4 groups of 8) from `hidden_world/training_rollouts/` into
`results/theory/training_groups/training_groups.jsonl.gz` (3.5 MB). Per group: run, estimator, read cost, step,
task_id, hidden world (`fault_class`; every group has exactly one), the 8 rewards the trainer optimised
(`actionproof/ad/rewards.py`: `r_v` or `ad.r_bar` minus `c * n_verify`; IRC: `c * n_inf_reads`), `r_v`, `r_bar`,
`n_verify`, `read` (n_verify > 0), group mean, group std (Bessel-corrected, as TRL's `nanstd`), `adv_grpo`
(`(R - mean) / (std + 1e-4)`, TRL 1.7.1 `scale_rewards='group'`), `adv_nostd` (`R - mean`), and `adv_trainer`, the
episode-level advantage that run's trainer used (EMA arms: `adv_nostd / divisor`, divisor recomputed with
`actionproof/ad/scale.py`). The IRC arm's token-local `-c / divisor` credit for uninformative-read turns is not in the
table.

Cross-check against the logged trainer state (`hidden_world/train_state/`), per step, tolerance 1e-5 (float32 logs),
written to `results/theory/training_groups/training_groups_crosscheck.json`:

| Logged quantity | Agreement | Max abs diff |
|---|---|---|
| `reward` (mean R over the step's 32 rollouts) | 6200/6200 steps | 9.5e-08 |
| `reward_std` | 6200/6200 | 7.4e-08 |
| `frac_reward_zero_std` | 6200/6200 | 0 |
| EMA arms: `divisor` (`*.ema_scale.jsonl`, `*.irc_scale.jsonl`) | 1200/1200 | 1.3e-08 |
| EMA arms: `batch_mean_group_std` | 1200/1200 | 2.0e-08 |

TRL does not log per-rollout advantages, so the advantage columns are checked through these inputs (the rewards, the
group statistics and the EMA divisor), not directly.

## Results of `verify_paper.py --all`

Run on 2026-11-29 at commit 6035af5 (the commit that added the script), on the sharanga cluster (CPU node,
Slurm `slurm/theory/verify_paper.sh`, Python 3.12.15), HF dataset revision d1790b3d28ac, adapter repo revision
0957c3aa021d. Two runs started together at 21:22:13 IST.

**Full mode** (`--all --theory-mode full --workers 32`; job 476747, ended 21:34:49 IST, 756 s):

| Level | Check | Status | Detail |
|---|---|---|---|
| (a) exact analytical reproduction | TH1 code = registered hashes (freeze_th1.py --check) | PASS | OK: TH1 matches the registration |
| (a) exact analytical reproduction | held-out grid regenerated from seed 20261124 | PASS | 731 cells generated; committed shards hold 731 cells, 7310 rows |
| (a) exact analytical reproduction | exact mean-field predictions + cell quantities, all 731 cells x 10 estimators | PASS | 7310 rows (7310 fully bit-identical); 208335 values, 208335 bit-identical, max abs diff 0, 0 mismatches |
| (a) exact analytical reproduction | sampled-group training simulations (10 registered seeds), all 731 cells | PASS | 7310 rows (7310 fully bit-identical); 3205435 values, 3205435 bit-identical, max abs diff 0, 0 mismatches; 715 s |
| (a) exact analytical reproduction | registered H1-H7 analysis (th1_analyze.py) on regenerated shards vs committed summary | PASS | 425 values, 425 bit-identical, max abs diff 0, 0 mismatches; criteria met 12/14 (as registered) |
| (a) exact analytical reproduction | post-hoc H6 table (th1_posthoc_h6.py) on regenerated shards | PASS | 1060 values, 1060 bit-identical, max abs diff 0, 0 mismatches |
| (a) exact analytical reproduction | TH1 part runtime | INFO | 728 s wall (full mode) |
| (b) recomputation from released episodes | released episodes downloaded anonymously | INFO | atharvgaur18/actionproof-traces revision d1790b3d28ac1c21850728e481dce800949604ae |
| (b) recomputation from released episodes | AD-C1 statistics (c1_stats.py) vs results/ad/c1_summary.json | PASS | 129 values, 129 bit-identical, max abs diff 0, 0 mismatches; H_awrb +0.192 (Holm p 0.016), H_awrbn +0.032 (Holm p 0.048), H_nostd +0.120 (Holm p 0.016), H_AWRB_none -0.088 (Holm p 1.000) |
| (b) recomputation from released episodes | AD-C1 statistics vs released hidden_world/c1_summary.json | PASS | 129 values, 129 bit-identical, max abs diff 0, 0 mismatches |
| (b) recomputation from released episodes | AD-C2 statistics (c2_stats.py) vs results/ad/c2/c2_summary.json | PASS | 110 values, 110 bit-identical, max abs diff 0, 0 mismatches; D1 +0.113 [+0.077, +0.152]; predictions met 5/5 |
| (b) recomputation from released episodes | AD-C2 table (c2_summary.md) byte-identical | PASS | c2_summary.md |
| (b) recomputation from released episodes | per-model evaluation summaries recomputed from episodes (evaluate.summarize) | PASS | 280 comparisons (140 against repo copies, rest against released summaries), 0 differ |
| (b) recomputation from released episodes | episode part runtime | INFO | 24 s wall |
| (c) artifact integrity | adapter repo holds every adapter the paper names | PASS | 24 folders, 143 files |
| (c) artifact integrity | adapter per-file sha256 + size vs release/HIDDEN_WORLD_ADAPTERS.json | PASS | 286 values compared, 0 differ |
| (c) artifact integrity | adapter repo revision vs manifest | PASS | live 0957c3aa021d vs manifest 0957c3aa021d |
| (c) artifact integrity | released dataset files = repository copies (sha256) | PASS | 32 files, dataset revision d1790b3d28ac |
| (d) number check | scripts/s2_numcheck.py (claims/claims.yaml) | PASS | 1167 numbers checked against files, 23 documents scanned, 0 failures |

| Level | Verdict |
|---|---|
| (a) exact analytical reproduction | PASS (6/6 checks) |
| (b) recomputation from released episodes | PASS (5/5 checks) |
| (c) artifact integrity | PASS (4/4 checks) |
| (d) number check | PASS (1/1 checks) |

started 2026-11-29T21:22:13+05:30, ended 2026-11-29T21:34:49+05:30, 756 s; theory mode full

**Quick mode** (`--all --theory-mode quick --workers 4`; job 476748, ended 21:28:11 IST, 358 s; TH1 part 286 s,
30 simulated cells, analysis rerun on the released shards). Every check passed, with the same numbers in (b)-(d):

| Level | Verdict |
|---|---|
| (a) exact analytical reproduction | PASS (6/6 checks) |
| (b) recomputation from released episodes | PASS (5/5 checks) |
| (c) artifact integrity | PASS (4/4 checks) |
| (d) number check | PASS (1/1 checks) |

started 2026-11-29T21:22:13+05:30, ended 2026-11-29T21:28:11+05:30, 358 s; theory mode quick

Every compared value in (a) and (b) is bit-identical, not merely within tolerance. "criteria met 12/14" is the
registered TH1 outcome already recorded in the committed summary (not met: H6 "grpo regret <= nostd regret + 0.01"
and the H7 count "pairs with predicted difference >= 0.05"), reproduced exactly; it is not a verification failure.

## Re-running the models (not covered by verify_paper.py)

Training and evaluation need the gated base model **CohereLabs/tiny-aya-global** (accept its licence on Hugging Face;
`HF_TOKEN` with access), one GPU per run (vLLM colocated with training), and the GPU stack of
`requirements.lock` (torch 2.11.0, TRL 1.7.1, vLLM, PEFT, the vendored AgentTune at `d4db4c12d523`). The warm start
`runs/rft_proc/final` is the released `warm_start` folder of `atharvgaur18/actionproof-hidden-world-adapters`; the
task pools are `data/bench/proc/cw_train.jsonl`, `cw_conf.jsonl` and `cw_c2.jsonl` (in this repository). Each task
script first checks the registered file hashes (`scripts/ad/freeze.py`, `freeze_c1.py`, `freeze_c2.py --check`).

Exact commands, as the queue ran them (`slurm/tasks/`, from the repository root, after `source slurm/env.sh`):

**AD-C1** (`PREREGISTRATION_AD_C1.md`): 4 estimators x 5 seeds, 200 steps each, then cw_conf evaluation.

```bash
# seeds 0-1 (tasks 1201-1208): source slurm/ad_arm.sh <est> <seed> 200   -> also runs the dev evaluation
source slurm/ad_arm.sh grpo 0 200        # likewise nostd, awrbn, awrb; seeds 0 and 1
# seeds 2-4 (tasks 1220-1231): training only
source slurm/ad_arm_c1.sh grpo 2         # likewise grpo/awrb/nostd/awrbn x seeds 2,3,4
# the underlying call (slurm/ad_arm.sh, slurm/ad_arm_c1.sh):
python -m actionproof.ad.train --estimator <grpo|nostd|awrb|awrbn> --pools data/bench/proc/cw_train.jsonl \
  --seed <s> --steps 200 --init-adapter runs/rft_proc/final --out runs/ad_<est>_s<s> --use-vllm
# evaluation (tasks 1240_ad_c1_eval_a.sh, 1241_ad_c1_eval_b.sh), per model:
python -m actionproof.train.merge runs/rft_proc/final CohereLabs/tiny-aya-global
python -m actionproof.ad.evaluate --model runs/rft_proc/merged --adapter runs/ad_<est>_s<s>/final \
  --tag ad_<est>_s<s> --split cw_conf --samples 4 --cost 0.05 --out-dir results/ad/conf
# statistics (slurm/sbatch_ad_c1_stats.sh)
python scripts/ad/c1_stats.py --out results/ad/c1_summary.json
```

**AD-C2** (`PREREGISTRATION_AD_C2.md`, addenda 1-2): three new seed-0 arms, then the sealed cw_c2 evaluation of five
models and the registered analysis (tasks 2000-2002, 2004).

```bash
source slurm/ad_arm_c2.sh grpo c001 0.01 0     # 2000_c2_grpo_c001.sh
source slurm/ad_arm_c2.sh nostd c001 0.01 0    # 2001_c2_nostd_c001.sh
source slurm/ad_arm_c2.sh grpo c000 0.0 0      # 2002_c2_grpo_c000.sh
# underlying call:
python -m actionproof.ad.train --estimator <est> --cost <c> --pools data/bench/proc/cw_train.jsonl --seed 0 \
  --steps 200 --init-adapter runs/rft_proc/final --out runs/ad_c2_<est>_<ct>_s0 --use-vllm
# 2004_c2_eval_stats_rerun.sh: for t in ad_grpo_s0 ad_nostd_s0 ad_c2_grpo_c001_s0 ad_c2_nostd_c001_s0 ad_c2_grpo_c000_s0
python -m actionproof.ad.evaluate --model runs/rft_proc/merged --adapter runs/$t/final --tag $t --split cw_c2 \
  --samples 4 --cost 0.05 --out-dir results/ad/c2
python scripts/ad/c2_stats.py
```

To evaluate the released adapters instead of retraining, download a folder of the adapters repo (checking it
against `release/HIDDEN_WORLD_ADAPTERS.json`) and pass it as `--adapter`. Sampled episodes depend on vLLM version
and hardware; greedy episodes are expected to match closely but are not guaranteed bit-identical across GPU types.
