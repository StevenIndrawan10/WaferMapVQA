#!/usr/bin/env bash
# Reproduce our WaferMapVQA submission (fx_s40_ft). See REPRODUCE.md.
#   bash reproduce.sh predict   inference only, from runs/comp2/fx_s40_ft/best.pt (rule-9 reproduction, minutes)
#   bash reproduce.sh all       full rebuild: data prep -> train fx_s40 (~8-10 h on an RTX 5090) -> fine-tune -> predict
# Options (environment variables):
#   WORKERS=4      data workers (default 4; each ~700 MB RAM)
#   BATCH=128      smaller training batch if the GPU runs out of memory (changes the training slightly)
#   STEPS=20       smoke test of the training path (writes runs/comp2/smoke_*, deletes nothing)
# Stopped or crashed? Run the same command again: finished parts are skipped, an unfinished training run resumes.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
MODE=${1:-predict}
WORKERS=${WORKERS:-4}
TAG=fx_s40; OUT=runs/comp2/final6_fx; FTSTEPS=4000
EXTRA=("num_workers=${WORKERS}")
if [ -n "${BATCH:-}" ]; then EXTRA+=("batch_size=${BATCH}"); fi
if [ -n "${STEPS:-}" ]; then
  EXTRA+=("steps=${STEPS}" "eval_every=${STEPS}"); TAG=smoke_fx_s40; OUT=runs/comp2/smoke_final; FTSTEPS=20
fi

if [ "$MODE" = "all" ]; then
  echo "=== data preparation (skipped where the file already exists)"
  [ -f external/wm811k/wm811k.npz ] || "$PY" -I scripts/convert_wm811k.py --pkl external/wm811k/LSWMD.pkl --out external/wm811k/wm811k
  [ -f runs/comp/reverse/bg_stats.json ] || "$PY" scripts/comp_reverse_engineer.py --data data --wm external/wm811k/wm811k.npz --out runs/comp/reverse
  [ -f runs/comp2/split.npz ] || "$PY" scripts/comp2_make_split.py
  [ -f runs/comp2/split_all.npz ] || "$PY" scripts/make_split_all.py
fi
echo "=== environment"
"$PY" scripts/check_env.py

if [ "$MODE" = "all" ]; then
  echo "=== symmetry check (differences must be about 1e-6)"
  "$PY" -W ignore scripts/comp2_test_equiv.py

  echo "=== pre-training $TAG (scores: runs/comp2/$TAG/val_log.csv)"
  if [ -f "runs/comp2/$TAG/train_info.json" ]; then echo "--- already finished"; else
    "$PY" -W ignore -u scripts/comp2_run.py train --config configs/comp2_5090_fullxl.yaml --tag "$TAG" \
        --set seed=40 "${EXTRA[@]}"
  fi
  "$PY" scripts/real_report.py "$TAG"

  echo "=== answer fine-tuning ($FTSTEPS steps, chosen by 4-fold CV in run 3: runs/comp2/sp_s0/ft_choice.json)"
  "$PY" -W ignore -u scripts/comp2_run.py finetune --config configs/comp2_5090_fullxl.yaml --tag "$TAG" --tags "$TAG" \
      --steps "$FTSTEPS" --set num_workers="$WORKERS"
elif [ "$MODE" != "predict" ]; then
  echo "usage: bash reproduce.sh [predict|all]"; exit 1
fi

[ -f "runs/comp2/${TAG}_ft/best.pt" ] || { echo "missing runs/comp2/${TAG}_ft/best.pt (download the checkpoint or run 'all')"; exit 1; }
echo "=== test prediction"
mkdir -p "$(dirname "$OUT")"
"$PY" -W ignore -u scripts/comp2_run.py predict --config configs/comp2_5090.yaml --out "$OUT" --tags "${TAG}_ft" | tee "$OUT.log"
echo
echo "DONE: $OUT/submission.csv   (peak inference GPU memory: see the [model] line above, rule limit 24 GB)"
