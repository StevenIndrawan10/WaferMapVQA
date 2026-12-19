#!/usr/bin/env bash
# Certified analysis-by-synthesis decoding of the 1,000 test wafers (part of certified_hybrid).
# Writes runs/comp2/retrieval_test_all.npz; the shipped copy is the one our submission used.
#   OUT=runs/comp2/re_retrieval bash pipelines/retrieve_test.sh     (default output prefix, does not touch the shipped files)
# Time: ~12 min on an RTX 5090 server, ~40 min on an RTX 4060 laptop. RAM: <= 7 GB.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
OUT=${OUT:-runs/comp2/re_retrieval}
echo "=== passes 1+2: labelled WM-811K library; pass 1 on all wafers (1,500 candidates), pass 2 on unexplained ones (20,000)"
"$PY" -W ignore -u scripts/retrieve.py --split test --retry_top 20000 --out "${OUT}_p12.npz"
echo "=== pass 3: still-uncertified wafers, all candidates, unlabelled WM-811K backgrounds, 10^6 search nodes"
"$PY" -W ignore -u scripts/retrieve.py --split test --unlab external/wm811k/unlab40.npz --only "${OUT}_p12.npz" \
    --top 200000 --tol 0 --max_nodes 1000000 --out "${OUT}_p3.npz"
"$PY" scripts/merge_retrieval.py "${OUT}_p12.npz" "${OUT}_p3.npz" --out "${OUT}_all.npz"
"$PY" - "${OUT}_all.npz" runs/comp2/retrieval_test_all.npz <<'PY'
import sys, numpy as np
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
same = a.files == b.files and all(np.array_equal(a[k], b[k]) for k in a.files)
print(f"[check] {len(a['ids'])} certified wafers; identical to the shipped certificates: {same}")
PY
