#!/usr/bin/env bash
# Rebuild SetProgramNet-Exact-Large (fw_s161_ft), the second network of "ensemble_d4". Same recipe as
# pipelines/train_exact.sh with wider fields (48 instead of 40: 32.10 M parameters). Tags get the prefix re_ so the
# shipped checkpoints are never overwritten. One GPU with 32 GB (we used an RTX 5090; ~29.6 GB in stage A).
#   bash pipelines/train_large.sh      A + B + C (~14 h + ~3.5 h + ~1.5 h at 2.0 steps/s)
#   WORKERS=8 ...                      data-loader processes (default 8; the WM-811K pool is shared between them)
# A  fw_s61     SetProgramNet, fields 48, 100k steps, aug 0.5, all WM-811K sources (split_all)
# B  fw_s161    continue A for 25k steps with the host's exact recipe (aug 0), keep the best 'seen' checkpoint
# C  fw_s161_ft answer fine-tuning on the 520 labelled wafers, 4000 steps (the step count chosen for fe_s141_ft).
#               ft_split_backward=true: the simulated and the real half of each batch are backpropagated one after the
#               other (same gradient, less memory; without it the 32M network does not fit in 32 GB).
# shared_pool=true only saves RAM (the read-only WM-811K pool is built once and shared by the workers).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
W=${WORKERS:-8}
echo "=== A: re_fw_s61, fields 48, 100k steps"
"$PY" -W ignore -u scripts/comp2_run.py train --config configs/comp2_5090_fullxxl.yaml --tag re_fw_s61 \
    --set seed=61 steps=100000 fields=48 num_workers=$W shared_pool=true
echo "=== B: re_fw_s161, 25k steps from re_fw_s61"
"$PY" -W ignore -u scripts/comp2_run.py train --config configs/comp2_5090_exact.yaml --tag re_fw_s161 \
    --set seed=161 fields=48 num_workers=$W shared_pool=true init=runs/comp2/re_fw_s61/best.pt
echo "=== C: answer fine-tuning, 4000 steps -> runs/comp2/re_fw_s161_ft"
"$PY" -W ignore -u scripts/comp2_run.py finetune --config configs/comp2_5090_exact.yaml --tag re_fw_s161 \
    --tags re_fw_s161 --steps 4000 --set fields=48 num_workers=$W shared_pool=true ft_split_backward=true
echo "DONE. Predict with:  PREFIX=re_ bash pipelines/predict.sh ensemble_d4   (needs re_fe_s141_ft too)"
