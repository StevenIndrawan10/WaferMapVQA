#!/usr/bin/env bash
# Step 0: put the data in place. Needs internet once. Run from the repository root:  bash pipelines/prepare_data.sh
#   1. competition data  -> data/        (Kaggle "wafer-map-vqa"; not redistributed here, see README)
#   2. WM-811K           -> external/wm811k/wm811k.npz   (172,950 labelled wafers)
#                           external/wm811k/unlab40.npz  (437,704 unlabelled wafers, only for certified_hybrid)
# WM-811K is downloaded from its official release (MIR Lab, Wu, Jang & Chen, IEEE TSM 2015). The Kaggle copy
# (LSWMD.pkl) gives byte-identical .npz files; to use it instead: WM811K_PKL=path/to/LSWMD.pkl bash pipelines/prepare_data.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}

echo "=== 1/2 competition data (data/)"
need=(data/train.csv data/test.csv data/examples.csv data/cause_reference_sheet.csv data/images)
missing=0; for f in "${need[@]}"; do [ -e "$f" ] || missing=1; done
if [ $missing = 1 ]; then
  if command -v kaggle >/dev/null; then
    mkdir -p data && kaggle competitions download -c wafer-map-vqa -p data && (cd data && unzip -oq wafer-map-vqa.zip)
  else
    echo "Put the Kaggle competition files in data/ (train.csv, test.csv, examples.csv, cause_reference_sheet.csv,"
    echo "sample_submission.csv, images/*.png), or install the kaggle CLI and run this again."; exit 1
  fi
fi
echo "data/: $(ls data/images | wc -l) images"

echo "=== 2/2 WM-811K (external/wm811k/)"
mkdir -p external/wm811k
if [ ! -f external/wm811k/wm811k.npz ] || [ ! -f external/wm811k/unlab40.npz ]; then
  PKL=${WM811K_PKL:-}
  if [ -z "$PKL" ]; then
    PKL=external/wm811k/WM811K.pkl
    if [ ! -f "$PKL" ]; then
      for i in 1 2 3 4 5 6; do   # the MIR Lab host can stall: resume and retry
        curl -L --fail -C - --speed-limit 50000 --speed-time 60 -o external/wm811k/MIR-WM811K.zip \
          http://mirlab.org/dataSet/public/MIR-WM811K.zip && break
        echo "download attempt $i failed, retrying"; sleep 10
      done
      unzip -p external/wm811k/MIR-WM811K.zip MIR-WM811K/Python/WM811K.pkl > "$PKL"
      rm -f external/wm811k/MIR-WM811K.zip
    fi
  fi
  "$PY" -I scripts/convert_wm811k.py --pkl "$PKL" --out external/wm811k/wm811k
  "$PY" -I scripts/extract_unlabelled.py --pkl "$PKL" --out external/wm811k/unlab40.npz
fi
"$PY" - <<'PY'
import hashlib
for f, ref in [("external/wm811k/wm811k.npz", None), ("external/wm811k/unlab40.npz", None)]:
    print(f, hashlib.md5(open(f, "rb").read()).hexdigest())
import numpy as np
z = np.load("external/wm811k/wm811k.npz", allow_pickle=True)
print("labelled WM-811K wafers:", len(z["label"]), "(expected 172950)")
print("unlabelled WM-811K wafers:", len(np.load("external/wm811k/unlab40.npz")["grids"]), "(expected 437704)")
PY
echo "READY. Shipped in runs/ (no need to rebuild): splits, background statistics, test certificates."
