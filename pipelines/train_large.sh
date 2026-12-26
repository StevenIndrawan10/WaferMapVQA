#!/usr/bin/env bash
# Train N2 (32.10 M), stages A + B + C: ~20 h on an RTX 5090 (32 GB needed, peak 27.8 GB).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
W=${WORKERS:-8}
echo "=== stage A"
"$PY" -W ignore -u scripts/comp2_run.py train --config configs/comp2_5090_fullxxl.yaml --tag re_fw_s61 \
    --set seed=61 steps=100000 fields=48 num_workers="$W" shared_pool=true
echo "=== stage B"
"$PY" -W ignore -u scripts/comp2_run.py train --config configs/comp2_5090_exact.yaml --tag re_fw_s161 \
    --set seed=161 fields=48 num_workers="$W" shared_pool=true init=runs/comp2/re_fw_s61/best.pt
echo "=== stage C"
"$PY" -W ignore -u scripts/comp2_run.py finetune --config configs/comp2_5090_exact.yaml --tag re_fw_s161 \
    --tags re_fw_s161 --steps 4000 --set fields=48 num_workers="$W" shared_pool=true ft_split_backward=true
