#!/usr/bin/env bash
# Rebuild N1 (fe_s141_ft, 23.25 M parameters), the first of the two networks of the final system ensemble_d4
# (the second: pipelines/train_large.sh). Tags get the prefix re_ so the shipped
# checkpoints are never overwritten. One GPU with >= 24 GB (we used an RTX 5090, 32 GB; peak 22.3 GB).
#   bash pipelines/train_exact.sh              stages B+C from the shipped base network runs/comp2/fz_s41 (~3 h)
#   FROM_SCRATCH=1 bash pipelines/train_exact.sh   also stage A, the base network (~17 h in total)
#   WORKERS=8 ...                                 fewer data-loader processes (each ~700 MB RAM; default 16)
# A  fz_s41   SetProgramNet, fields 40 (23.25 M params), 150k steps, aug 0.5, all WM-811K sources (split_all)
# B  fe_s141  continue A for 25k steps with the host's exact recipe (aug 0), keep the best 'seen' checkpoint
# C  fe_s141_ft  answer fine-tuning on the 520 labelled wafers, 4000 steps (chosen once by 4-fold CV, sp_s0)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
W=(); [ -n "${WORKERS:-}" ] && W=("num_workers=$WORKERS")
BASE=runs/comp2/fz_s41/best.pt
if [ -n "${FROM_SCRATCH:-}" ]; then
  echo "=== A: re_fz_s41 from scratch (150k steps)"
  "$PY" -W ignore -u scripts/comp2_run.py train --config configs/comp2_5090_fullxxl.yaml --tag re_fz_s41 \
      --set seed=41 ${W[@]+"${W[@]}"}
  BASE=runs/comp2/re_fz_s41/best.pt
fi
echo "=== B: re_fe_s141, 25k steps from $BASE"
"$PY" -W ignore -u scripts/comp2_run.py train --config configs/comp2_5090_exact.yaml --tag re_fe_s141 \
    --set init="$BASE" ${W[@]+"${W[@]}"}
echo "=== C: answer fine-tuning, 4000 steps -> runs/comp2/re_fe_s141_ft"
"$PY" -W ignore -u scripts/comp2_run.py finetune --config configs/comp2_5090_exact.yaml --tag re_fe_s141 \
    --tags re_fe_s141 --steps 4000 ${WORKERS:+--set num_workers=$WORKERS}
echo "DONE. With re_fw_s161_ft from pipelines/train_large.sh, predict with:  PREFIX=re_ bash pipelines/predict.sh"
