#!/usr/bin/env bash
# Train the held-out SetProgramNet of Tables II, III, V and VI (nt_s51 and nt_s51_ft): ~17 h on an RTX 5090.
# Its training sources (runs/comp2/split_notest.npz, 163,617 wafers) contain no source of set A.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-python}
W=${WORKERS:-6}
"$PY" -W ignore -u scripts/comp2_run.py train --config configs/comp2_5090_notest40.yaml --tag re_nt_s51 \
    --set seed=51 num_workers="$W"
# number of fine-tuning steps from 4-fold cross-validation (ours: 500)
"$PY" -W ignore -u scripts/comp2_run.py finetune --config configs/comp2_5090_notest40.yaml --tag re_nt_s51 \
    --tags re_nt_s51 --set num_workers="$W"
