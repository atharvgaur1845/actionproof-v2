# minutes: 180
# AD-C3 frozen-gradient mechanism pilot (PREREGISTRATION_AD_C3_DRAFT.md §4). PREPARED, NOT SUBMITTED.
# No training. Samples rollouts from frozen policies with forced hidden worlds on cw_dev base tasks, computes
# per-rollout LoRA policy gradients (CountSketch) and the counterfactual-stakes analysis for grpo / nostd / rloo
# under the shared and independent laws. Policies: the AD-C1 warm start and the AD-C1 seed-0 GRPO and std-free finals.
set -uo pipefail
source slurm/claim.sh || exit 0
source slurm/env.sh
mkdir -p results/ad/c3_pilot logs
.venv/bin/python -m pytest -q tests/adc3/test_frozen_gradient_pilot.py || exit 1
.venv/bin/python scripts/theory/frozen_gradient_pilot.py --toy > results/ad/c3_pilot/toy.txt || exit 1
[ -f runs/rft_proc/merged/config.json ] || .venv/bin/python -m actionproof.train.merge runs/rft_proc/final \
  CohereLabs/tiny-aya-global > logs/ad_merge.log 2>&1 || exit 1
pilot() {  # tag adapter-or-empty
  [ -f results/ad/c3_pilot/$1.json ] || .venv/bin/python scripts/theory/frozen_gradient_pilot.py --llm \
    --base runs/rft_proc/merged ${2:+--adapter $2} --tag $1 --tasks data/bench/proc/cw_dev.jsonl --n-tasks 40 \
    --cost 0.10 --out results/ad/c3_pilot > logs/c3_pilot_$1.log 2>&1 || { tail -30 logs/c3_pilot_$1.log; exit 1; }
}
pilot ws_c1
pilot c1_grpo_s0 runs/ad_grpo_s0/final
pilot c1_nostd_s0 runs/ad_nostd_s0/final
echo PILOT_DONE
