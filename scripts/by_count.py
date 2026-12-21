"""Score and accuracy by number of defect types on set A (4,096 simulated wafers from the 'simval' sources of
split.npz, seed 777), for shipped SetProgramNet checkpoints.

Run from the repository root:  python scripts/by_count.py runs/ablation/by_count.json [entry ...]
An entry is a network tag under runs/comp2 or an ensemble "a+b", with '|single' or '|canon8'.
Only nt_s51 / nt_s51_ft never saw the set-A sources; the final networks were trained on all of WM-811K, so for them
set A is built from seen sources (a memorisation-inclusive number, not a held-out one)."""
import json
import os
import sys

sys.path.insert(0, ".")
import yaml  # noqa: E402

from prism.comp2 import engine as E  # noqa: E402
from prism.comp2.evalsim import report  # noqa: E402

OUT = sys.argv[1]
entries = sys.argv[2:] or ["nt_s51_ft|canon8", "fe_s141_ft+fw_s161_ft|canon8"]
cfg = {**yaml.safe_load(open("configs/comp2_5090.yaml")), "split": "runs/comp2/split.npz"}
sv = E.SimVal(cfg, 4096, 777, "simval")
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
for e in entries:
    tags, view = e.split("|")
    models = [E.load(f"runs/comp2/{t}/best.pt")[0] for t in tags.split("+")]
    res[e] = report(E.posterior(models, sv.grids, bs=8 if view == "canon8" else 32, views=view), sv)
    print(e, round(res[e]["score"], 4), {c: round(v["mean5"], 3) for c, v in res[e]["by_count"].items()}, flush=True)
    json.dump(res, open(OUT, "w"), indent=1, default=float)
