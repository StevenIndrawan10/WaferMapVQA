#!/usr/bin/env bash
# Test predictions of the three systems from the shipped checkpoints (or retrained ones: PREFIX=re_).
#   bash pipelines/predict.sh generalist | exact | certified_hybrid | all
# Output: runs/comp2/out_<system>/submission.csv, compared with reference/<system>_submission.csv.
# certified_hybrid uses the certificates in runs/comp2/retrieval_test_all.npz (RETRIEVAL=... to use your own,
# e.g. runs/comp2/re_retrieval_all.npz from pipelines/retrieve_test.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
P=${PREFIX:-}
RETR=${RETRIEVAL:-runs/comp2/retrieval_test_all.npz}
run() {   # run <system> <config> <tag> [extra args]
  local sys=$1 cfg=$2 tag=$3; shift 3
  echo "=== $sys  (network ${P}${tag})"
  "$PY" -W ignore -u scripts/comp2_run.py predict --config "$cfg" --tags "${P}${tag}" --out "runs/comp2/out_${P}${sys}" "$@" \
      | grep -E "predict\]|ENSEMBLE" || true
  "$PY" - "runs/comp2/out_${P}${sys}/submission.csv" "reference/${sys}_submission.csv" <<'PY'
import csv, sys
a = {r["row_id"]: r["answer"] for r in csv.DictReader(open(sys.argv[1]))}
b = {r["row_id"]: r["answer"] for r in csv.DictReader(open(sys.argv[2]))}
same = sum(a.get(k) == v for k, v in b.items())
print(f"[check] {sys.argv[1]}: {len(a)} rows, {same}/{len(b)} answers equal to {sys.argv[2]} ({same / len(b):.2%})")
PY
}
case "${1:-all}" in
  generalist)        run generalist configs/comp2_5090_notest40.yaml nt_s51_ft ;;
  exact)             run exact configs/comp2_5090.yaml fe_s141_ft ;;
  certified_hybrid)  run certified_hybrid configs/comp2_5090.yaml fe_s141_ft --retrieval "$RETR" ;;
  all)               bash "$0" generalist; bash "$0" exact; bash "$0" certified_hybrid ;;
  *) echo "usage: $0 generalist|exact|certified_hybrid|all"; exit 1 ;;
esac
