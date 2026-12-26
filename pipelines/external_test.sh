#!/usr/bin/env bash
# External test on MixedWM38 (Table VI). Needs external/mixedwm38/Wafer_Map_Datasets.npz
# (link in github.com/Junliangwangdhu/WaferMap). About 10 minutes on an RTX 5090.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
J=runs/comp2/fw_s161_ft/best.pt
[ -f "$J" ] || cat "$J.part0" "$J.part1" > "$J"
mkdir -p runs/ext
"$PY" scripts/external_mixedwm38.py convert
for tags in "fe_s141_ft" "fw_s161_ft" "fe_s141_ft fw_s161_ft" "nt_s51_ft"; do
  out=runs/ext/mixed_${tags// /+}
  "$PY" scripts/external_mixedwm38.py net --config configs/comp2_5090.yaml --tags $tags \
      --priors runs/ext/priors.json --out "$out.npz"
  "$PY" scripts/external_mixedwm38.py score --net "$out.npz" --json "$out.json"
done
