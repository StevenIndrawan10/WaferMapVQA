#!/usr/bin/env bash
# Test predictions from the shipped checkpoints (or retrained ones: PREFIX=re_). Every answer is predicted by the
# network from the test image itself.
#   bash pipelines/predict.sh ensemble_d4 | exact_d4 | exact | generalist | all
#     ensemble_d4 mean posterior of SetProgramNet-Exact (fe_s141_ft) and SetProgramNet-Exact-Large (fw_s161_ft),
#                 each averaged over the 8 rotations/flips of each wafer in a canonical order (our final submission,
#                 Kaggle public 0.963)
#     exact_d4    SetProgramNet-Exact alone, averaged over the 8 rotations/flips: answers are exactly invariant to
#                 rotating or flipping the test image (Kaggle public 0.953)
#     exact       SetProgramNet-Exact, one pass per wafer (Kaggle public 0.954)
#     generalist  SetProgramNet-Generalist, one pass per wafer (Kaggle public 0.804)
# Output: runs/comp2/out_<system>/submission.csv, compared with reference/<system>_submission.csv.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
P=${PREFIX:-}
# fw_s161_ft is stored as two parts (GitHub's 100 MB file limit): join them once
J=runs/comp2/${P}fw_s161_ft/best.pt
[ -f "$J" ] || [ ! -f "$J.part0" ] || cat "$J.part0" "$J.part1" > "$J"
run() {   # run <system> <config> <views> <tag> [<tag> ...]
  local sys=$1 cfg=$2 views=$3; shift 3
  local tags=(); for t in "$@"; do tags+=("${P}${t}"); done
  echo "=== $sys  (network(s) ${tags[*]}, views $views)"
  "$PY" -W ignore -u scripts/comp2_run.py predict --config "$cfg" --tags "${tags[@]}" --views "$views" \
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
  ensemble_d4) run ensemble_d4 configs/comp2_5090.yaml canon8 fe_s141_ft fw_s161_ft ;;
  exact_d4)    run exact_d4 configs/comp2_5090.yaml canon8 fe_s141_ft ;;
  exact)       run exact configs/comp2_5090.yaml single fe_s141_ft ;;
  generalist)  run generalist configs/comp2_5090_notest40.yaml single nt_s51_ft ;;
  all)         for s in ensemble_d4 exact_d4 exact generalist; do bash "$0" $s; done ;;
  *) echo "usage: $0 ensemble_d4|exact_d4|exact|generalist|all"; exit 1 ;;
esac
