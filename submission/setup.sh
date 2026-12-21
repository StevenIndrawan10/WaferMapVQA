#!/usr/bin/env bash
# Runs once before inference (network access allowed, not timed): downloads the network weights named in method.json
# from the project repository and checks their SHA-256. Nothing else is downloaded.
# A file over GitHub's 100 MB limit is stored as parts (weights_url is then a list); they are joined here, and the
# SHA-256 of the joined file must match.
# WAFER_LOCAL_ASSETS=<folder> copies the weights from a local folder instead (offline self-test only).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p assets

fetch() {   # fetch <url> <file>
  for i in 1 2 3 4 5 6; do   # resume and retry if the host stalls
    curl -L --fail -C - --speed-limit 50000 --speed-time 60 -o "$2" "$1" && return 0
    echo "[setup] download attempt $i failed, retrying" >&2; sleep 10
  done
  echo "[setup] could not download $1" >&2; exit 1
}

# one line per network: <file> <sha256> <url> [<url of part 2> ...]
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
