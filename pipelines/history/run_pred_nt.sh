#!/bin/bash
while pgrep -f "finetune --config configs/comp2_5090_notest40" >/dev/null; do sleep 60; done
CUDA_VISIBLE_DEVICES=0 python -W ignore -u scripts/comp2_run.py predict --config configs/comp2_5090_notest40.yaml --tags nt_s51_ft --out runs/comp2/notest_net
md5sum runs/comp2/notest_net/submission.csv; wc -l runs/comp2/notest_net/submission.csv; date
