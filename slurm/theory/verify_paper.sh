#!/bin/bash
# scripts/verify_paper.py --all on a CPU node (no GPU). Run from a copy of the repository (here /scratch/pabitra/verifypaper/repo).
#   sbatch --export=ALL,MODE=full,AP_VERIFY_COMMIT=<sha> slurm/theory/verify_paper.sh
#SBATCH -p compute
#SBATCH --mem=32G
#SBATCH -c 32
#SBATCH -t 03:00:00
#SBATCH -J verify_paper
#SBATCH -o /scratch/pabitra/verifypaper/logs/verify_%x_%j.log
set -euo pipefail
cd /scratch/pabitra/verifypaper/repo
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export HF_HOME=/scratch/pabitra/verifypaper/hfhome
echo "host $(hostname) start $(date -Is) mode ${MODE:-quick} commit ${AP_VERIFY_COMMIT:-?}"
/scratch/pabitra/actionproof/.venv/bin/python scripts/verify_paper.py --all --theory-mode "${MODE:-quick}" \
  --workers "${WORKERS:-$SLURM_CPUS_PER_TASK}" --cache /scratch/pabitra/verifypaper/cache \
  --json-out /scratch/pabitra/verifypaper/verify_${MODE:-quick}_${SLURM_JOB_ID}.json || echo "verify_paper exit $?"
echo "end $(date -Is)"
