#!/usr/bin/env bash
# Train the comparison models of Table II.
#   resnet18, vit_tiny : 150k steps on the held-out network's training stream
#   vlm                : Qwen2.5-VL-3B, SFT then GRPO (pip install transformers peft; outputs in ~/paperrepro)
# bash pipelines/ablation/train_baselines.sh resnet18|vit_tiny|vlm
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-python}
case "${1:-}" in
  resnet18|vit_tiny) ARCH=$1 "$PY" -u scripts/baseline_cnn_vit.py "runs/baseline/re_$1" 150000 ;;
  vlm)
    "$PY" scripts/vlm_baseline.py data
    for arm in real gen; do
      "$PY" scripts/vlm_baseline.py train --arm $arm
      for stage in sft grpo; do "$PY" scripts/vlm_baseline.py eval --arm $arm --stage $stage; done
    done ;;
  *) echo "usage: $0 resnet18|vit_tiny|vlm"; exit 1 ;;
esac
