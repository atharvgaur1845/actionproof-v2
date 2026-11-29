# minutes: 90
# after: 2301_c3_pools_ws
# AD-C3 pilot on the selected C3 warm start: the lam_H calibration gate G-P2 (PREREGISTRATION_AD_C3_DRAFT.md §4.3).
# PREPARED, NOT SUBMITTED. Set WS to the candidate chosen by the band rule (e.g. c3_ws_q07) before copying.
set -uo pipefail
source slurm/claim.sh || exit 0
source slurm/env.sh
WS=${WS:?set WS to the selected warm start}
[ -f runs/$WS/merged/config.json ] || .venv/bin/python -m actionproof.train.merge runs/$WS/final \
  CohereLabs/tiny-aya-global > logs/${WS}_merge.log 2>&1 || exit 1
.venv/bin/python scripts/theory/frozen_gradient_pilot.py --llm --base runs/$WS/merged --tag ws_c3 \
  --tasks data/bench/proc/c3_dev.jsonl --n-tasks 40 --cost 0.10 --out results/ad/c3_pilot \
  > logs/c3_pilot_ws_c3.log 2>&1 || { tail -30 logs/c3_pilot_ws_c3.log; exit 1; }
echo PILOT_WS_DONE
