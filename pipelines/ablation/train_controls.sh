#!/usr/bin/env bash
# Control runs behind Table V and Section VI.
#   style : fc_s141, stage B with varied instead of exact style (Table V, row 2), ~3 h
#   seed2 : fz_s42 -> fe_s142, a second N1 with another seed (three- and four-network averages), ~17 h
#   cv    : sp_s0 and its 4-fold cross-validation of the number of fine-tuning steps (0.862 -> 0.866), ~3 h
# bash pipelines/ablation/train_controls.sh style|seed2|cv
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-python}
W=${WORKERS:-8}
run() { "$PY" -W ignore -u scripts/comp2_run.py "$@"; }
case "${1:-}" in
  style)
    run train --config configs/comp2_5090_cont.yaml --tag re_fc_s141 --set num_workers="$W"
    run finetune --config configs/comp2_5090_cont.yaml --tag re_fc_s141 --steps 4000 --set num_workers="$W" ;;
  seed2)
    run train --config configs/comp2_5090_fullxxl.yaml --tag re_fz_s42 --set seed=42 num_workers="$W"
    run train --config configs/comp2_5090_exact.yaml --tag re_fe_s142 \
        --set seed=142 init=runs/comp2/re_fz_s42/best.pt num_workers="$W"
    run finetune --config configs/comp2_5090_exact.yaml --tag re_fe_s142 --steps 4000 --set num_workers="$W" ;;
  cv)
    run train --config configs/comp2_5090.yaml --tag re_sp_s0 --set num_workers="$W"
    run finetune --config configs/comp2_5090.yaml --tag re_sp_s0 --set num_workers="$W" ;;
  *) echo "usage: $0 style|seed2|cv"; exit 1 ;;
esac
