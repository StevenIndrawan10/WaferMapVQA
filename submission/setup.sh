#!/usr/bin/env bash
# Runs once before inference (network access allowed, not timed): downloads the network weights named in method.json
# from the project repository and checks their SHA-256. Nothing else is downloaded.
# WAFER_LOCAL_ASSETS=<folder> copies the weights from a local folder instead (offline self-test only).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p assets
get() { python -c "import json; print(json.load(open('method.json'))['$1'])"; }
WEIGHTS=$(get weights); URL=$(get weights_url); SHA=$(get weights_sha256)

if [ ! -f "assets/$WEIGHTS" ]; then
  if [ -n "${WAFER_LOCAL_ASSETS:-}" ] && [ -f "$WAFER_LOCAL_ASSETS/$WEIGHTS" ]; then
    cp "$WAFER_LOCAL_ASSETS/$WEIGHTS" "assets/$WEIGHTS"
  else
    ok=0
    for i in 1 2 3 4 5 6; do   # resume and retry if the host stalls
      curl -L --fail -C - --speed-limit 50000 --speed-time 60 -o "assets/$WEIGHTS" "$URL" && { ok=1; break; }
      echo "[setup] download attempt $i failed, retrying" >&2; sleep 10
    done
    [ $ok = 1 ] || { echo "[setup] could not download $URL" >&2; exit 1; }
  fi
fi
python - "$SHA" "assets/$WEIGHTS" <<'PY'
import hashlib, sys
h = hashlib.sha256(open(sys.argv[2], "rb").read()).hexdigest()
assert h == sys.argv[1], f"weights checksum {h} != {sys.argv[1]}"
print("[setup] weights OK", sys.argv[2])
PY
echo "[setup] done"
