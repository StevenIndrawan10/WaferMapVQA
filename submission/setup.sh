#!/usr/bin/env bash
# Runs once before inference (network access allowed, not timed):
#   1. downloads the network weights named in method.json from its public link and checks the SHA-256;
#   2. hybrid only: downloads the official WM-811K release from MIR Lab (http://mirlab.org/dataSet/public/) and
#      converts it into the retrieval library (assets/wm811k.npz, assets/unlab40.npz).
# WAFER_LOCAL_ASSETS=<folder> copies the same files from a local folder instead (offline self-test only).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p assets
get() { python -c "import json; print(json.load(open('method.json'))['$1'])"; }
METHOD=$(get method); WEIGHTS=$(get weights); URL=$(get weights_url); SHA=$(get weights_sha256)

fetch() {   # fetch <url> <file name> <destination>
  if [ -n "${WAFER_LOCAL_ASSETS:-}" ] && [ -f "$WAFER_LOCAL_ASSETS/$2" ]; then
    cp "$WAFER_LOCAL_ASSETS/$2" "$3"
  else
    # resume and retry if the host stalls (abort a transfer slower than 50 kB/s for 60 s)
    for i in 1 2 3 4 5 6; do
      curl -L --fail -C - --speed-limit 50000 --speed-time 60 -o "$3" "$1" && return 0
      echo "[setup] download attempt $i failed, retrying" >&2; sleep 10
    done
    return 1
  fi
}

if [ ! -f "assets/$WEIGHTS" ]; then fetch "$URL" "$WEIGHTS" "assets/$WEIGHTS"; fi
python - "$SHA" "assets/$WEIGHTS" <<'PY'
import hashlib, sys
h = hashlib.sha256(open(sys.argv[2], "rb").read()).hexdigest()
assert h == sys.argv[1], f"weights checksum {h} != {sys.argv[1]}"
print("[setup] weights OK", sys.argv[2])
PY

if [ "$METHOD" = "hybrid" ] && [ ! -f assets/unlab40.npz ]; then
  fetch "http://mirlab.org/dataSet/public/MIR-WM811K.zip" "MIR-WM811K.zip" assets/MIR-WM811K.zip
  python - <<'PY'
import zipfile
with zipfile.ZipFile("assets/MIR-WM811K.zip") as z:
    with z.open("MIR-WM811K/Python/WM811K.pkl") as src, open("assets/WM811K.pkl", "wb") as dst:
        while True:
            b = src.read(1 << 24)
            if not b:
                break
            dst.write(b)
print("[setup] extracted WM811K.pkl")
PY
  rm -f assets/MIR-WM811K.zip
  python -I scripts/convert_wm811k.py --pkl assets/WM811K.pkl --out assets/wm811k
  python -I scripts/extract_unlabelled.py --pkl assets/WM811K.pkl --out assets/unlab40.npz
  rm -f assets/WM811K.pkl
fi
echo "[setup] done ($METHOD)"
