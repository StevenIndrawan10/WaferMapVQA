#!/usr/bin/env bash
# Test predictions from the shipped checkpoints (or retrained ones: PREFIX=re_). Every answer is predicted by the
# network from the test image itself.
#   bash pipelines/predict.sh exact_d4 | exact | generalist | all
#     exact_d4    SetProgramNet-Exact, averaged over the 8 rotations/flips of each wafer in a canonical order:
#                 answers are exactly invariant to rotating or flipping the test image (our final submission)
#     exact       SetProgramNet-Exact, one pass per wafer (Kaggle public 0.954)
#     generalist  SetProgramNet-Generalist, one pass per wafer (Kaggle public 0.804)
# Output: runs/comp2/out_<system>/submission.csv, compared with reference/<system>_submission.csv.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
P=${PREFIX:-}
run() {   # run <system> <config> <tag> <views>
  local sys=$1 cfg=$2 tag=$3 views=$4
  echo "=== $sys  (network ${P}${tag}, views $views)"
  "$PY" -W ignore -u scripts/comp2_run.py predict --config "$cfg" --tags "${P}${tag}" --views "$views" \
      --out "runs/comp2/out_${P}${sys}" | grep -E "predict\]|ENSEMBLE" || true
  "$PY" - "runs/comp2/out_${P}${sys}/submission.csv" "reference/${sys}_submission.csv" <<'PY'
import csv, sys
a = {r["row_id"]: r["answer"] for r in csv.DictReader(open(sys.argv[1]))}
b = {r["row_id"]: r["answer"] for r in csv.DictReader(open(sys.argv[2]))}
same = sum(a.get(k) == v for k, v in b.items())
print(f"[check] {sys.argv[1]}: {len(a)} rows, {same}/{len(b)} answers equal to {sys.argv[2]} ({same / len(b):.2%})")
PY
}
case "${1:-all}" in
  exact_d4)    run exact_d4 configs/comp2_5090.yaml fe_s141_ft canon8 ;;
  exact)       run exact configs/comp2_5090.yaml fe_s141_ft single ;;
  generalist)  run generalist configs/comp2_5090_notest40.yaml nt_s51_ft single ;;
  all)         bash "$0" exact_d4; bash "$0" exact; bash "$0" generalist ;;
  *) echo "usage: $0 exact_d4|exact|generalist|all"; exit 1 ;;
esac
