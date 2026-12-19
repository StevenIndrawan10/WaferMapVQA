#!/usr/bin/env bash
# Rebuild the network of "generalist" (nt_s51_ft): same architecture, trained WITHOUT any WM-811K wafer that the
# test wafers were built from. Tags get the prefix re_. One GPU with >= 24 GB (peak 22.0 GB); ~17 h on an RTX 5090.
#   bash pipelines/train_generalist.sh
#   REBUILD_SPLIT=1 bash pipelines/train_generalist.sh   also rebuild the excluded-source list and split from the
#                                                         test certificates (identical to the shipped files)
# The excluded sources come from the certificates of certified_hybrid (scripts/source_audit.py): removing them can
# only make the task harder; no test answer is used.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
W=(); [ -n "${WORKERS:-}" ] && W=("num_workers=$WORKERS")
if [ -n "${REBUILD_SPLIT:-}" ]; then
  echo "=== split: sources of the certified test wafers -> runs/comp2/re_exclude_test.txt, re_split_notest.npz"
  "$PY" -W ignore -u scripts/source_audit.py --split test --cert runs/comp2/retrieval_test_all.npz \
      --unlab external/wm811k/unlab40.npz --out runs/comp2/re_audit_test.json
  "$PY" -W ignore -u scripts/make_split_notest.py --audit runs/comp2/re_audit_test.json \
      --out runs/comp2/re_exclude_test.txt --split_out runs/comp2/re_split_notest.npz
  cmp runs/comp2/re_exclude_test.txt runs/comp2/exclude_test.txt && echo "[check] excluded sources identical to the shipped list"
fi
echo "=== re_nt_s51: 150k steps on split_notest (aug 0.5, checkpoint chosen on held-out simulated wafers)"
"$PY" -W ignore -u scripts/comp2_run.py train --config configs/comp2_5090_notest40.yaml --tag re_nt_s51 \
    --set seed=51 ${W[@]+"${W[@]}"}
echo "=== answer fine-tuning, step count chosen by 4-fold cross-validation (ours chose 500)"
"$PY" -W ignore -u scripts/comp2_run.py finetune --config configs/comp2_5090_notest40.yaml --tag re_nt_s51 \
    --tags re_nt_s51 ${WORKERS:+--set num_workers=$WORKERS}
echo "DONE. Predict with:  PREFIX=re_ bash pipelines/predict.sh generalist"
