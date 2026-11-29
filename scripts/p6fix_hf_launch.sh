#!/bin/bash
# P6 addendum 4: launch the corrected evaluation (one HF H200 job per seed, 60 min cap) from /scratch/pabitra/p6.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=atharvgaur18/actionproof-jobs; VENV=/scratch/pabitra/actionproof/.venv
export HF_HOME=/scratch/pabitra/.cache/huggingface HF_HUB_OFFLINE=0
$VENV/bin/python scripts/freeze_p6.py --check
mkdir -p .cache/p6
tar czf .cache/p6/code_p6fix.tar.gz actionproof scripts slurm data/bench pyproject.toml PREREGISTRATION_*.md \
  docs/stage2/VERIFIER_SPEC.md docs/stage2/OPSIM_SPEC.md results/*_hashes.json results/p4/Dwaug_s*__*.jsonl \
  runs/p4_dwaug_s0/final runs/p4_dwaug_s1/final runs/p4_dwaug_s2/final runs/p6_*_s*/final tests/test_p6_stats.py
$VENV/bin/hf upload $REPO .cache/p6/code_p6fix.tar.gz bundle/code_p6fix.tar.gz --repo-type dataset --quiet
$VENV/bin/hf upload $REPO slurm/p6fix_hfjob_run.sh bundle/p6fix_hfjob_run.sh --repo-type dataset --quiet
for k in 0 1 2; do
  $VENV/bin/hf jobs run --detach --flavor h200 --timeout 60m --secrets HF_TOKEN --name ap-p6fix-s$k \
    -e AP_REPO=$REPO -e AP_TAG=p6fix_s$k -e AP_TASKS=2330_p6_reeval_s$k -e "AP_OUTPUTS=results/p6" \
    ghcr.io/astral-sh/uv:python3.12-bookworm \
    bash -c "uvx hf download $REPO bundle/p6fix_hfjob_run.sh --repo-type dataset --local-dir /tmp/b && bash /tmp/b/bundle/p6fix_hfjob_run.sh" | tail -1
done
