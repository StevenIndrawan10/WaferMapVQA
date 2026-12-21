#!/usr/bin/env bash
# Test predictions of the final system from the shipped checkpoints (or from retrained ones: PREFIX=re_).
#   bash pipelines/predict.sh
# The final system (ensemble_d4, Kaggle public 0.963): the mean posterior of two SetProgramNets, fe_s141_ft
# (23.25 M parameters) and fw_s161_ft (32.10 M), each averaged over the 8 rotations/flips of each wafer in a canonical
# order, so rotating or flipping a test image changes no answer. Every answer is predicted from the test image itself.
# Output: runs/comp2/out_ensemble_d4/submission.csv, compared with reference/ensemble_d4_submission.csv.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
P=${PREFIX:-}
# fw_s161_ft is stored as two parts (GitHub's 100 MB file limit): join them once
J=runs/comp2/${P}fw_s161_ft/best.pt
[ -f "$J" ] || [ ! -f "$J.part0" ] || cat "$J.part0" "$J.part1" > "$J"
OUT=runs/comp2/out_${P}ensemble_d4
echo "=== ensemble_d4  (networks ${P}fe_s141_ft ${P}fw_s161_ft, 8 views each)"
"$PY" -W ignore -u scripts/comp2_run.py predict --config configs/comp2_5090.yaml \
    --tags "${P}fe_s141_ft" "${P}fw_s161_ft" --views canon8 --out "$OUT" | grep -E "predict\]|ENSEMBLE" || true
"$PY" - "$OUT/submission.csv" reference/ensemble_d4_submission.csv <<'PY'
import csv, sys
a = {r["row_id"]: r["answer"] for r in csv.DictReader(open(sys.argv[1]))}
b = {r["row_id"]: r["answer"] for r in csv.DictReader(open(sys.argv[2]))}
same = sum(a.get(k) == v for k, v in b.items())
print(f"[check] {sys.argv[1]}: {len(a)} rows, {same}/{len(b)} answers equal to {sys.argv[2]} ({same / len(b):.2%})")
PY
