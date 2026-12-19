#!/usr/bin/env bash
# Run 8 PILOT, inside ~/wafer_vqa_server3 (needs run 7: runs/comp2/fz_s41/best.pt and fz_s41_ft):
#   WORKERS=4 bash run_pilot8.sh
# Question: does training with the host's EXACT wafer recipe (no extra any-angle rotation / rescaling / die loss,
# aug: 0) beat the run-7 recipe (aug: 0.5)?  Both continue fz_s41 for 25k steps from the same weights, with the same
# seed, learning rate and checkpoint rule; the only difference is aug.  ~2 h each on the RTX 5090, then answer
# fine-tuning (4000 steps, as before) and the comparison on simulated wafers built from the full WM-811K pool.
#   fe_s141 = exact recipe (configs/comp2_5090_exact.yaml)   fc_s141 = control (configs/comp2_5090_cont.yaml)
# Decision rule, fixed BEFORE the run: GO if fe_s141_ft beats fc_s141_ft by >= 0.005 on the REPORT set
# (and also on the selection set). Otherwise the extra augmentation stays.  No test images, no submission here.
# Stopped or crashed? Run the same command again: finished parts are skipped, an unfinished run resumes.
#   STEPS=20 INIT=<best.pt> SETX="fields=32 batch_size=16" bash run_pilot8.sh    quick test (runs/comp2/test8_*)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
FTSTEPS=4000
EXTRA=(); PFX=""
if [ -n "${STEPS:-}" ]; then
  EXTRA+=("steps=${STEPS}" "eval_every=${STEPS}"); PFX="test8_"; FTSTEPS=20
fi
[ -n "${WORKERS:-}" ] && EXTRA+=("num_workers=${WORKERS}")
[ -n "${INIT:-}" ] && EXTRA+=("init=${INIT}")
for s in ${SETX:-}; do EXTRA+=("$s"); done
INITF=${INIT:-runs/comp2/fz_s41/best.pt}
[ -f "$INITF" ] || { echo "$INITF is missing (run 7 first)"; exit 1; }

echo "=== 1/4 checks"
"$PY" scripts/check_env.py || echo "(check failed, continuing)"

echo "=== 2/4 continue training from $INITF (25k steps): exact recipe vs control"
for pair in "fe_s141 configs/comp2_5090_exact.yaml" "fc_s141 configs/comp2_5090_cont.yaml"; do
  set -- $pair; tag="${PFX}$1"
  if [ -f "runs/comp2/$tag/train_info.json" ]; then echo "--- $tag already finished, skipping"; continue; fi
  echo "--- training $tag with $2   (scores: runs/comp2/$tag/val_log.csv)"
  "$PY" -W ignore -u scripts/comp2_run.py train --config "$2" --tag "$tag" --set ${EXTRA[@]+"${EXTRA[@]}"}
done

echo "=== 3/4 answer fine-tuning ($FTSTEPS steps, as for every submission so far)"
for pair in "fe_s141 configs/comp2_5090_exact.yaml" "fc_s141 configs/comp2_5090_cont.yaml"; do
  set -- $pair; tag="${PFX}$1"
  "$PY" -W ignore -u scripts/comp2_run.py finetune --config "$2" --tag "$tag" --tags "$tag" \
      --steps "$FTSTEPS" ${WORKERS:+--set num_workers=$WORKERS}
done

echo "=== 4/4 compare on simulated wafers built from the full WM-811K pool (like the test)"
G=(--group "exact=${PFX}fe_s141_ft" --group "control=${PFX}fc_s141_ft")
if [ -z "${STEPS:-}" ]; then
  G+=(--group "fz41=fz_s41_ft" --group "new2=fz_s41_ft,fz_s42_ft" --group "exact_fz42=fe_s141_ft,fz_s42_ft")
fi
"$PY" -W ignore -u scripts/compare_ensembles.py "${G[@]}" --out "runs/comp2/${PFX}compare8" | tee "runs/comp2/${PFX}compare8.log"
echo "--- held-out sources ('sim') vs training-pool sources ('seen') at the kept checkpoint, before fine-tuning:" \
  | tee -a "runs/comp2/${PFX}compare8.log"
"$PY" - "${PFX}fe_s141" "${PFX}fc_s141" <<'PYEOF' | tee -a "runs/comp2/${PFX}compare8.log"
import csv, sys
for t in sys.argv[1:]:
    rows = list(csv.DictReader(open(f"runs/comp2/{t}/val_log.csv")))
    b = max(rows, key=lambda r: float(r["seen"]))
    print(f"  {t:14s} step {int(b['step']):6d}  held-out sim {float(b['sim']):.4f}  seen {float(b['seen']):.4f}  "
          f"real {float(b['real']):.4f}  (real = 520 labelled wafers, before fine-tuning, report only)")
PYEOF
"$PY" - "runs/comp2/${PFX}compare8/compare.json" <<'PYEOF' | tee -a "runs/comp2/${PFX}compare8.log"
import json, sys
g = json.load(open(sys.argv[1]))["groups"]
e, c = g["exact"], g["control"]
dr = e["report"]["sim"] - c["report"]["sim"]
ds = e["selection"]["sim"] - c["selection"]["sim"]
go = dr >= 0.005 and ds > 0
print(f"[decision] exact - control: selection {ds:+.4f}, report {dr:+.4f} -> {'GO: use the exact recipe' if go else 'NO-GO: keep aug 0.5'}")
PYEOF
echo
echo "DONE. Send back: tail -n 25 runs/comp2/${PFX}compare8.log"
