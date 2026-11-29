# AD-C3 sealed evaluation of one trained run on c3_test (PREREGISTRATION_AD_C3_DRAFT.md §6). PREPARED, NOT USED.
# Called only by the final evaluation task, after every training run of the analysed seed blocks has finished.
#   usage: source slurm/ad_eval_c3.sh <tag> <ws>
TAG=$1; WS=$2
.venv/bin/python scripts/ad/freeze_c3.py --check || exit 1   # written at registration
mkdir -p results/ad/c3 logs
s=results/ad/c3/${TAG}__c3_test.summary.json
[ -f $s ] || .venv/bin/python -m actionproof.ad.evaluate --model runs/$WS/merged --adapter runs/$TAG/final --tag $TAG \
  --split c3_test --samples 4 --cost 0.10 --out-dir results/ad/c3 > logs/${TAG}_c3test.log 2>&1 \
  || { tail -20 logs/${TAG}_c3test.log; exit 1; }
rm -rf runs/$TAG/merged
