#!/bin/bash
# Network that has provably never seen the WM-811K pieces the test wafers were built from (scripts/source_audit.py,
# scripts/make_split_notest.py). Checkpoint chosen on held-out simulated wafers; then answer fine-tuning on the 520 wafers.
cd ~/wafer_vqa_server3
cfg=configs/comp2_5090_notest40.yaml; tag=nt_s51
CUDA_VISIBLE_DEVICES=0 python -W ignore -u scripts/comp2_run.py train --config $cfg --tag $tag --set seed=51 > runs/comp2/$tag.log 2>&1
CUDA_VISIBLE_DEVICES=0 python -W ignore -u scripts/comp2_run.py finetune --config $cfg --tag $tag --tags $tag >> runs/comp2/$tag.log 2>&1
