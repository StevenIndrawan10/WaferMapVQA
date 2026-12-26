#!/usr/bin/env bash
# Download the checkpoints that only the comparisons and ablations use (branch extra-weights, ~410 MB).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
URL=https://github.com/StevenIndrawan10/WaferMapVQA/raw/extra-weights
get() { mkdir -p "$(dirname "$2")"; [ -f "$2" ] || curl -sSL --fail --retry 5 -o "$2" "$URL/$1"; }
for t in fc_s141_ft fe_s142_ft sp_s0; do get $t/best.pt runs/comp2/$t/best.pt; done
if [ ! -f runs/comp2/fw_s161/best.pt ]; then
  for i in 0 1; do get fw_s161/best.pt.part$i runs/comp2/fw_s161/best.pt.part$i; done
  cat runs/comp2/fw_s161/best.pt.part0 runs/comp2/fw_s161/best.pt.part1 > runs/comp2/fw_s161/best.pt
  rm runs/comp2/fw_s161/best.pt.part*
fi
for t in resnet18 vit_tiny; do get $t/best.pt runs/baseline/$t/best.pt; done
get SHA256SUMS runs/extra_weights.sha256
"$PY" - <<'PY'
import hashlib, os
for line in open("runs/extra_weights.sha256"):
    sha, f = line.split()
    p = next(q for q in (f"runs/comp2/{f}", f"runs/baseline/{f}") if os.path.exists(q))
    assert hashlib.sha256(open(p, "rb").read()).hexdigest() == sha, p
    print("[weights] OK", p)
PY
