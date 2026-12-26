#!/usr/bin/env bash
# Train N1 (23.25 M). Default: stages B + C from the shipped stage-A network (~3 h on an RTX 5090).
# FROM_SCRATCH=1 also runs stage A (~17 h). WORKERS sets the number of data workers.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
W=${WORKERS:-16}
BASE=runs/comp2/fz_s41/best.pt
if [ -n "${FROM_SCRATCH:-}" ]; then
  echo "=== stage A"
  "$PY" -W ignore -u scripts/comp2_run.py train --config configs/comp2_5090_fullxxl.yaml --tag re_fz_s41 \
      --set seed=41 num_workers="$W"
  BASE=runs/comp2/re_fz_s41/best.pt
fi
echo "=== stage B"
"$PY" -W ignore -u scripts/comp2_run.py train --config configs/comp2_5090_exact.yaml --tag re_fe_s141 \
    --set init="$BASE" num_workers="$W"
echo "=== stage C"
"$PY" -W ignore -u scripts/comp2_run.py finetune --config configs/comp2_5090_exact.yaml --tag re_fe_s141 \
    --tags re_fe_s141 --steps 4000 --set num_workers="$W"
