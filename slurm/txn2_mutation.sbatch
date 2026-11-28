#!/bin/bash
#SBATCH -p compute
#SBATCH -J txn2_mut
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 04:00:00
#SBATCH -o /scratch/pabitra/txn2/logs/%x_%j.out
# TXN v2 mutation testing in a scratch copy (never a git checkout).
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
PY=/scratch/pabitra/actionproof/.venv/bin/python
rm -rf /scratch/pabitra/txn2/mutwork
cp -r /scratch/pabitra/txn2/repo /scratch/pabitra/txn2/mutwork
cd /scratch/pabitra/txn2/mutwork
date
$PY scripts/txn2_mutation.py --root /scratch/pabitra/txn2/mutwork --out /scratch/pabitra/txn2/repo/results/txn2/mutation_report.json
date
