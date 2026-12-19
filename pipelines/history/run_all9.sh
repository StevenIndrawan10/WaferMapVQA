#!/usr/bin/env bash
# Run 9, inside ~/wafer_vqa_server3 (needs run 8: runs/comp2/fe_s141_ft, and run 7: fz_s42/best.pt, fz_s42_ft)
#   step 1: test prediction from fe_s141_ft (the pilot-8 winner; selected by the pre-registered rule over new2)
#   step 2: a second exact-recipe network, fe_s142, continued from fz_s42 (25k steps, aug 0, 'seen' selection)
#   step 3: answer fine-tune fe_s142 (4000 steps)
#   step 4: compare + test prediction of the two-network exact ensemble
# Decision rule, fixed BEFORE the run (same as runs 7 and 8): take the best group on the SELECTION set;
# replace the current choice (fe_s141_ft) only if the REPORT set shows a gain of >= 0.005. Never by leaderboard.
#   WORKERS=4 bash run_all9.sh 2>&1 | tee -a run9.log
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
OUTR=runs/comp2
W=${WORKERS:+--set num_workers=$WORKERS}

for f in $OUTR/fe_s141_ft/best.pt $OUTR/fz_s42/best.pt $OUTR/fz_s42_ft/best.pt; do
  [ -f "$f" ] || { echo "$f is missing"; exit 1; }
done

echo "=== 1/4 test prediction from fe_s141_ft"
if [ -f "$OUTR/final8_exact/submission.csv" ]; then echo "--- final8_exact already predicted"
else
  "$PY" -W ignore -u scripts/comp2_run.py predict --config configs/comp2_5090.yaml --out "$OUTR/final8_exact" \
      --tags fe_s141_ft | tee "$OUTR/final8_exact.log" | grep -E "ENSEMBLE|predict\]"
fi
echo ">>> submission ready: $OUTR/final8_exact/submission.csv"

echo "=== 2/4 second exact-recipe network fe_s142, continued from fz_s42"
if [ -f "$OUTR/fe_s142/train_info.json" ]; then echo "--- fe_s142 already finished, skipping"
else
  "$PY" -W ignore -u scripts/comp2_run.py train --config configs/comp2_5090_exact.yaml --tag fe_s142 \
      --set seed=142 init=$OUTR/fz_s42/best.pt ${WORKERS:+num_workers=$WORKERS}
fi

echo "=== 3/4 answer fine-tuning (4000 steps)"
[ -f "$OUTR/fe_s142_ft/best.pt" ] && echo "--- fe_s142_ft already done" || \
  "$PY" -W ignore -u scripts/comp2_run.py finetune --config configs/comp2_5090_exact.yaml --tag fe_s142 --tags fe_s142 \
      --steps 4000 $W

echo "=== 4/4 compare (selection set picks, report set confirms), then test prediction of exact2"
"$PY" -W ignore -u scripts/compare_ensembles.py \
    --group "exact1=fe_s141_ft" --group "fe142=fe_s142_ft" --group "exact2=fe_s141_ft,fe_s142_ft" \
    --group "new2=fz_s41_ft,fz_s42_ft" --out "$OUTR/compare9" | tee "$OUTR/compare9.log"
[ -f "$OUTR/final9_exact2/submission.csv" ] || \
  "$PY" -W ignore -u scripts/comp2_run.py predict --config configs/comp2_5090.yaml --out "$OUTR/final9_exact2" \
      --tags fe_s141_ft fe_s142_ft | tee "$OUTR/final9_exact2.log" | grep -E "ENSEMBLE|predict\]"
echo ">>> exact2 submission: $OUTR/final9_exact2/submission.csv  (use it only if the rule above says so)"
