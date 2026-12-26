"""Share of set-A wafers whose five answers fit no admissible defect set (report Section V-D).

python scripts/consistency.py runs/ablation/consistency.json
"""
import json
import sys

import _bootstrap  # noqa: F401
import numpy as np
import yaml

from predict_set_a import baseline
from prism.comp2 import engine as E
from prism.comp2.evalsim import S, answers


def fits(count, edge, largest, q2, listed):
    for s in S:
        if s.sum() != count or edge > count:
            continue
        if (count == 0) != (largest == 8) or (count > 0 and not s[largest]):
            continue
        hit = s[listed]
        if (q2 == 3 and not hit.any()) or (q2 < 3 and hit[q2] and hit.sum() == 1):
            return True
    return False


def main():
    cfg = {**yaml.safe_load(open("configs/comp2_5090.yaml")), "split": "runs/comp2/split.npz"}
    sv = E.SimVal(cfg, 4096, 777, "simval")
    res = {}
    for name in ("fe_s141_ft+fw_s161_ft", "nt_s51", "nt_s51_ft", "vit_tiny"):
        if name == "vit_tiny":
            P = baseline(name, sv.grids)
        else:
            nets = [E.load(f"runs/comp2/{t}/best.pt")[0] for t in name.split("+")]
            P = E.posterior(nets, sv.grids, bs=32, views="single")
        a = answers(P, sv)
        bad = [not fits(a["count"][i], a["edge"][i], a["largest"][i], a["q2"][i], sv.q2[i][0])
               for i in range(len(sv.grids))]
        res[name] = float(np.mean(bad))
        print(f"{name}: {res[name]:.2%} of the wafers get contradicting answers", flush=True)
    with open(sys.argv[1], "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
