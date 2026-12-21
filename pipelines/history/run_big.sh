#!/bin/bash
# Larger SetProgramNet: same recipe as the exact network (fz_s41 -> fe_s141 -> fe_s141_ft), wider fields.
# Rerun the same command after a crash: finished stages are skipped, an unfinished training run resumes.
cd ~/wafer_vqa_server3
export CUDA_VISIBLE_DEVICES=${GPU:-0}
B=${B:-fw_s61}; E=${E:-fw_s161}; F=${F:-48}; W=${W:-8}; SB=${B##*_s}; SE=${E##*_s}
[ -f runs/comp2/$B/train_info.json ] || python -W ignore -u scripts/comp2_run.py train --config configs/comp2_5090_fullxxl.yaml --tag $B --set seed=$SB steps=${STEPS:-150000} fields=$F num_workers=$W shared_pool=true || exit 1
[ -f runs/comp2/$E/train_info.json ] || python -W ignore -u scripts/comp2_run.py train --config configs/comp2_5090_exact.yaml --tag $E --set seed=$SE fields=$F num_workers=$W shared_pool=true init=runs/comp2/$B/best.pt || exit 1
[ -f runs/comp2/${E}_ft/finetuned.json ] || python -W ignore -u scripts/comp2_run.py finetune --config configs/comp2_5090_exact.yaml --tag $E --steps 4000 --set fields=$F num_workers=$W shared_pool=true ft_split_backward=true || exit 1
echo ALLDONE
