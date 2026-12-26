"""Set-A score and accuracy by number of defect types (report Table III, Figure 3).

python scripts/by_count.py runs/ablation/by_count_setA.json ["nt_s51_ft|canon8" ...]
"""
import json
import os
import sys

sys.path.insert(0, ".")
import yaml

from prism.comp2 import engine as E
from prism.comp2.evalsim import report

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
