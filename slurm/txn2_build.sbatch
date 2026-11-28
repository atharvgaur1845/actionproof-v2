#!/bin/bash
#SBATCH -p compute
#SBATCH -J txn2_build
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 02:00:00
#SBATCH -o /scratch/pabitra/txn2/logs/%x_%j.out
# TXN v2: write and check the splits, run the test suite, validate on dev, run the scripted policies on dev.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
PY=/scratch/pabitra/actionproof/.venv/bin/python
cd /scratch/pabitra/txn2/repo
date
$PY -c "import actionproof; print(actionproof.__file__)"
$PY scripts/txn2_make_splits.py
$PY scripts/txn2_make_splits.py --check
$PY -m pytest tests/txn2 -q -p no:cacheprovider
$PY scripts/txn2_validate.py --depth 3 --out results/txn2/validation_dev.json
$PY scripts/txn2_policies_eval.py --out results/txn2/policies_dev.json
date
