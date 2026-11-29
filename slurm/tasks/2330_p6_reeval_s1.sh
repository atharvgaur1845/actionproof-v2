# minutes: 60
# P6 addendum 4 (erratum): corrected evaluation of seed 1. Each stored P6 RL adapter is merged onto its seed's Dw_aug
# merged model (as P1/P4 do for adapters trained on a merged warm start), then the unchanged registered eval runs.
set -euo pipefail
source slurm/claim.sh || exit 0
source slurm/env.sh
.venv/bin/python scripts/freeze_p6.py --check
mkdir -p logs
.venv/bin/python -m actionproof.train.merge runs/p4_dwaug_s1/final CohereLabs/tiny-aya-global > logs/p6fix_dwaug_s1_merge.log 2>&1
for arm in canonical surface; do
  tag=$([ "$arm" = canonical ] && echo P6C || echo P6S)_s1
  rm -rf runs/p6_${arm}_s1/merged
  .venv/bin/python -m actionproof.train.merge runs/p6_${arm}_s1/final runs/p4_dwaug_s1/merged > logs/p6fix_${arm}_s1_merge.log 2>&1
  grep -q "p4_dwaug_s1/merged" runs/p6_${arm}_s1/merged/merged_from.json
  cat runs/p6_${arm}_s1/merged/merged_from.json
  for split in s4_api s4_wf4 p1_test_full p1_test_pp p1_test_rec p1_test_wf4 p1_test_combo; do
    .venv/bin/python scripts/p6_eval.py --model runs/p6_${arm}_s1/merged --tag $tag --split $split --samples 4 \
      > logs/p6fix_${tag}__${split}.log 2>&1 || { tail -40 logs/p6fix_${tag}__${split}.log; exit 1; }
    tail -1 logs/p6fix_${tag}__${split}.log
  done
done
