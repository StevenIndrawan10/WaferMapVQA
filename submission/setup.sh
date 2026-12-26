#!/usr/bin/env bash
# Downloads the network weights listed in method.json and checks their SHA-256.
# A weights_url list holds the parts of one file (GitHub limits files to 100 MB).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p assets

fetch() {
  for i in 1 2 3 4 5 6; do
    curl -L --fail -C - --speed-limit 50000 --speed-time 60 -o "$2" "$1" && return 0
    echo "[setup] download attempt $i failed, retrying" >&2; sleep 10
  done
  echo "[setup] could not download $1" >&2; exit 1
}

python - > assets/.networks <<'PY'
import json
cfg = json.load(open("method.json"))
for n in cfg.get("networks", [cfg]):
    urls = n["weights_url"] if isinstance(n["weights_url"], list) else [n["weights_url"]]
    print(n["weights"], n["weights_sha256"], *urls)
PY

while read -r WEIGHTS SHA URLS; do
  if [ ! -f "assets/$WEIGHTS" ]; then
    if [ -n "${WAFER_LOCAL_ASSETS:-}" ] && [ -f "$WAFER_LOCAL_ASSETS/$WEIGHTS" ]; then
      cp "$WAFER_LOCAL_ASSETS/$WEIGHTS" "assets/$WEIGHTS"
    else
      set -- $URLS
      if [ $# = 1 ]; then
        fetch "$1" "assets/$WEIGHTS"
      else
        k=0
        for u in "$@"; do fetch "$u" "assets/$WEIGHTS.part$k"; k=$((k + 1)); done
        cat $(for j in $(seq 0 $((k - 1))); do echo "assets/$WEIGHTS.part$j"; done) > "assets/$WEIGHTS"
        rm -f assets/"$WEIGHTS".part*
      fi
    fi
  fi
  python - "$SHA" "assets/$WEIGHTS" <<'PY'
import hashlib, sys
h = hashlib.sha256(open(sys.argv[2], "rb").read()).hexdigest()
assert h == sys.argv[1], f"weights checksum {h} != {sys.argv[1]}"
print("[setup] weights OK", sys.argv[2])
PY
done < assets/.networks
rm -f assets/.networks
echo "[setup] done"
