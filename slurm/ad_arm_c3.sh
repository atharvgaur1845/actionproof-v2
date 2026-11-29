# AD-C3 training arm (training only; c3_test is evaluated by slurm/ad_eval_c3.sh in the final task) (PREREGISTRATION_AD_C3_DRAFT.md). PREPARED, NOT USED BY ANY QUEUED TASK.
#   usage (from a task script): source slurm/ad_arm_c3.sh <estimator> <law> <stakes> <seed> <ws> [<model>]
#   estimator grpo|nostd|rloo; law group|independent; stakes low|high; ws: run dir of the warm start (c3 ws or rft_proc)
EST=$1; LAW=$2; ST=$3; SEED=$4; WS=$5; MODEL=${6:-CohereLabs/tiny-aya-global}
TAG=c3_${WS}_${EST}_${LAW}_${ST}_s${SEED}; OUT=runs/$TAG
.venv/bin/python scripts/ad/freeze_c3.py --check || exit 1   # written at registration
mkdir -p runs logs results/ad/rollouts results/ad/train_state
export AP_ROLLOUT_LOG=results/ad/rollouts/${TAG}.jsonl
[ -f runs/$WS/merged/config.json ] || .venv/bin/python -m actionproof.train.merge runs/$WS/final $MODEL \
  > logs/${WS}_merge.log 2>&1 || exit 1
[ -f $OUT/final/adapter_config.json ] || .venv/bin/python -m actionproof.adc3.train --estimator $EST --cost 0.10 \
  --group-law $LAW --stakes $ST --pools data/bench/proc/c3_train.jsonl --model $MODEL --seed $SEED --steps 200 \
  --init-adapter runs/$WS/final --out $OUT --use-vllm > logs/${TAG}.full.log 2>&1 || { tail -40 logs/${TAG}.full.log; exit 1; }
[ -f $AP_ROLLOUT_LOG ] && gzip -f $AP_ROLLOUT_LOG
cp $OUT/log_history.json results/ad/train_state/${TAG}.json
rm -rf $OUT/checkpoint-*/optimizer.pt
echo TRAINED $TAG
