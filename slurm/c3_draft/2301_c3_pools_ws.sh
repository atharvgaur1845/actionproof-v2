# minutes: 420
# AD-C3 pools and warm-start candidates (PREREGISTRATION_AD_C3_DRAFT.md §2.3). PREPARED, NOT SUBMITTED.
# Writes c3_train / c3_dev / c3_test once (no model is evaluated on c3_test here), builds per-write Bernoulli(q)
# demonstrations for q in {0.5, 0.7, 0.9}, trains each warm start exactly as runs/rft_proc (actionproof.train.rft,
# 2 epochs) and measures its sampled read probability on c3_dev (4 samples, T = 1). Selection by the registered band
# rule is done by the author from results/ad/c3_ws/*.summary.json before the freeze.
set -uo pipefail
source slurm/claim.sh || exit 0
source slurm/env.sh
mkdir -p data/rft logs results/ad/c3_ws
[ -f data/bench/proc/c3_test.jsonl ] || .venv/bin/python -m actionproof.adc3.pools || exit 1
for Q in 0.5 0.7 0.9; do
  T=c3_ws_q${Q/./}
  [ -f data/rft/${T}.jsonl ] || .venv/bin/python -m actionproof.adc3.warm_demos --q $Q --out data/rft/${T}.jsonl || exit 1
  [ -f runs/$T/final/adapter_config.json ] || .venv/bin/python -m actionproof.train.rft --data data/rft/${T}.jsonl \
    --out runs/$T --epochs 2 > logs/${T}.full.log 2>&1 || { tail -30 logs/${T}.full.log; exit 1; }
  rm -rf runs/$T/checkpoint-*/optimizer.pt
  [ -f results/ad/c3_ws/${T}__c3_dev.summary.json ] || .venv/bin/python -m actionproof.ad.evaluate \
    --model CohereLabs/tiny-aya-global --adapter runs/$T/final --tag $T --split c3_dev --samples 4 --cost 0.10 \
    --out-dir results/ad/c3_ws > logs/${T}_dev.log 2>&1 || { tail -20 logs/${T}_dev.log; exit 1; }
done
[ -f results/ad/c3_ws/ws_c1__c3_dev.summary.json ] || .venv/bin/python -m actionproof.ad.evaluate \
  --model runs/rft_proc/merged --tag ws_c1 --split c3_dev --samples 4 --cost 0.10 --out-dir results/ad/c3_ws \
  > logs/ws_c1_c3dev.log 2>&1 || exit 1
echo WS_DONE
