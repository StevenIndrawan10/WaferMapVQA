#!/usr/bin/env bash
# ABLATION ONLY (docs/ABLATIONS.md section 4), not part of the submission. Rebuild nt_s51_ft: the same
# architecture as fe_s141_ft, trained WITHOUT any WM-811K wafer that the test wafers were built from. Tags get the
# prefix re_. One GPU with >= 24 GB (peak 22.0 GB); ~17 h on an RTX 5090.
#   bash pipelines/ablation/train_no_test_sources.sh
# Training sources: runs/comp2/split_notest.npz = runs/comp2/split.npz minus the 2,578 WM-811K wafers listed in
# runs/comp2/exclude_test.txt (see docs/SCORING.md). Removing data can only make the task harder.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-python}
W=(); [ -n "${WORKERS:-}" ] && W=("num_workers=$WORKERS")
echo "=== re_nt_s51: 150k steps on split_notest (aug 0.5, checkpoint chosen on held-out simulated wafers)"
"$PY" -W ignore -u scripts/comp2_run.py train --config configs/comp2_5090_notest40.yaml --tag re_nt_s51 \
    --set seed=51 ${W[@]+"${W[@]}"}
echo "=== answer fine-tuning, step count chosen by 4-fold cross-validation (ours chose 500)"
"$PY" -W ignore -u scripts/comp2_run.py finetune --config configs/comp2_5090_notest40.yaml --tag re_nt_s51 \
    --tags re_nt_s51 ${WORKERS:+--set num_workers=$WORKERS}
echo "DONE. Evaluate it like the shipped nt_s51_ft with scripts/ablate.py (edit its MODELS list to re_nt_s51_ft)."
