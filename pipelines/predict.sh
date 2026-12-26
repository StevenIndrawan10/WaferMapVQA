#!/usr/bin/env bash
# Predict the test set with N1 + N2 (8 fixed views) and compare with the submitted file.
# PREFIX=re_ uses networks retrained with train_exact.sh and train_large.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
P=${PREFIX:-}
J=runs/comp2/${P}fw_s161_ft/best.pt
[ -f "$J" ] || [ ! -f "$J.part0" ] || cat "$J.part0" "$J.part1" > "$J"
OUT=runs/comp2/out_${P}ensemble_d4
"$PY" -W ignore -u scripts/comp2_run.py predict --config configs/comp2_5090.yaml \
    --tags "${P}fe_s141_ft" "${P}fw_s161_ft" --views canon8 --out "$OUT"
"$PY" - "$OUT/submission.csv" reference/ensemble_d4_submission.csv <<'PY'
import csv, sys
a = {r["row_id"]: r["answer"] for r in csv.DictReader(open(sys.argv[1]))}
b = {r["row_id"]: r["answer"] for r in csv.DictReader(open(sys.argv[2]))}
same = sum(a.get(k) == v for k, v in b.items())
print(f"[check] {sys.argv[1]}: {len(a)} rows, {same}/{len(b)} answers equal to {sys.argv[2]} ({same / len(b):.2%})")
PY
