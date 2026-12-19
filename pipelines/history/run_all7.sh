#!/usr/bin/env bash
# Run 7, inside ~/wafer_vqa_server3 (needs run 6: fx_s40, fx_s40_ft, split_all.npz):
#   WORKERS=4 bash run_all7.sh   two wider networks (fz_s41, fz_s42: fields 40 instead of 32, ~23M parameters,
#                                150k steps, ~18 h each) -> answer fine-tuning -> compare with the 0.941 submission
#                                (fx_s40_ft) on simulated wafers built like the test -> one submission per candidate
#   NEW="fz_s41" bash run_all7.sh            only one network (~18 h)
#   NEW="fy_s41 fy_s42" bash run_all7.sh     same width as fx (fields 32), 150k steps (~12 h each)
#   XLBATCH=192 bash run_all7.sh             if a network runs out of GPU memory (32 GB card)
#   STEPS=20 bash run_all7.sh                quick test (runs/comp2/test7_*, deletes nothing)
# Stopped or crashed? Run the same command again: finished parts are skipped, an unfinished training run resumes.
# Same data and method as the 0.941 submission (full WM-811K pool, simulator, answer fine-tuning); no test images.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
NEW=${NEW:-"fz_s41 fz_s42"}
OUTR=${OUTR:-runs/comp2}
FTSTEPS=$("$PY" -c 'import json;print(json.load(open("runs/comp2/sp_s0/ft_choice.json"))["steps"])' 2>/dev/null || echo 4000)
EXTRA=(); PFX=""
if [ -n "${STEPS:-}" ]; then
  EXTRA+=("steps=${STEPS}" "eval_every=$(( STEPS < 2000 ? STEPS : 2000 ))"); PFX="test7_"; OUTR="runs/comp2/test7"; FTSTEPS=20
fi
if [ -n "${WORKERS:-}" ]; then EXTRA+=("num_workers=${WORKERS}"); fi
mkdir -p "$OUTR"

cfg_of() { case "$1" in fz_*) echo configs/comp2_5090_fullxxl.yaml;; fy_*) echo configs/comp2_5090_fullxl150.yaml;; fx_*) echo configs/comp2_5090_fullxl.yaml;; fb_*) echo configs/comp2_5090_fullbig.yaml;; *) echo configs/comp2_5090_full.yaml;; esac; }
seed_of() { echo "${1##*_s}"; }

echo "=== 1/5 checks"
if [ -z "${SKIP_CHECK:-}" ]; then "$PY" scripts/check_env.py; else "$PY" scripts/check_env.py || echo "(check failed, continuing)"; fi
[ -f runs/comp2/split_all.npz ] || "$PY" scripts/make_split_all.py
[ -n "${STEPS:-}" ] || [ -f runs/comp2/fx_s40_ft/finetuned.json ] || { echo "runs/comp2/fx_s40_ft is missing (run 6 first)"; exit 1; }

echo "=== 2/5 training on the full WM-811K pool: $NEW"
TAGS=()
for t in $NEW; do
  tag="${PFX}$t"; TAGS+=("$tag")
  if [ -f "runs/comp2/$tag/train_info.json" ]; then echo "--- $tag already finished, skipping"; continue; fi
  B=(); [ -n "${XLBATCH:-}" ] && B+=("batch_size=${XLBATCH}")
  echo "--- training $tag with $(cfg_of "$t")   (scores: runs/comp2/$tag/val_log.csv)"
  "$PY" -W ignore -u scripts/comp2_run.py train --config "$(cfg_of "$t")" --tag "$tag" --set seed="$(seed_of "$t")" \
      ${EXTRA[@]+"${EXTRA[@]}"} ${B[@]+"${B[@]}"}
done

echo "=== 3/5 answer fine-tuning ($FTSTEPS steps, as for the 0.941 submission)"
for tag in "${TAGS[@]}"; do
  "$PY" -W ignore -u scripts/comp2_run.py finetune --config "$(cfg_of "${tag#test7_}")" --tag "$tag" --tags "$tag" \
      --steps "$FTSTEPS" ${WORKERS:+--set num_workers=$WORKERS}
done

echo "=== 4/5 compare candidates on simulated wafers built from the full WM-811K pool (like the test)"
ft() { local o=""; for t in "$@"; do o="$o,${PFX}${t}_ft"; done; echo "${o#,}"; }
G=()
if [ -z "${STEPS:-}" ]; then
  G+=(--group "fx=$(ft fx_s40)")
  NN=($NEW)
  [ ${#NN[@]} -ge 2 ] && G+=(--group "new2=$(ft $NEW)")
  G+=(--group "fx_new=$(ft fx_s40 $NEW)")
else
  G+=(--group "new=$(ft $NEW)")
fi
"$PY" -W ignore -u scripts/compare_ensembles.py "${G[@]}" --out "$OUTR/compare7" | tee "$OUTR/compare7.log"
echo "--- real labelled wafers (report only; answers never used in pre-training), before fine-tuning:"
"$PY" scripts/real_report.py fx_s40 ${TAGS[@]+"${TAGS[@]}"} | tee -a "$OUTR/compare7.log"

echo "=== 5/5 test predictions (one per candidate; choose by the selection set, not by the leaderboard)"
"$PY" - "$OUTR/compare7/compare.json" > "$OUTR/compare7/groups.txt" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
for name, g in d["groups"].items():
    print(name, " ".join(g["tags"]))
PYEOF
while read -r name tags; do
  tags=$(printf "%s" "$tags" | tr -d '\015')
  [ "$name" = fx ] && { echo "--- fx = the 0.941 submission (runs/comp2/final6_fx), not predicted again"; continue; }
  [ -f "$OUTR/final7_$name/submission.csv" ] && { echo "--- final7_$name already predicted"; continue; }
  "$PY" -W ignore -u scripts/comp2_run.py predict --config configs/comp2_5090.yaml --out "$OUTR/final7_$name" \
      --tags $tags | tee "$OUTR/final7_$name.log" | grep -E "ENSEMBLE|predict\]"
done < "$OUTR/compare7/groups.txt"

echo
echo "DONE. Best on the selection set: $("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1]))["best"])' "$OUTR/compare7/compare.json")"
echo "Send back: tail -n 30 $OUTR/compare7.log"
ls "$OUTR"/final7_*/submission.csv 2>/dev/null || true
