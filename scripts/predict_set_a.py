"""Answers of every vision network on set A (4,096 generated wafers), one file per network, 8-view average.

python scripts/predict_set_a.py [--out runs/predictions/set_a] [--only nt_s51 resnet18 ...] [--check]
--check compares with the shipped files instead of writing.
"""
import argparse
import os

import _bootstrap  # noqa: F401
import numpy as np
import torch
import yaml

from prism.comp2 import engine as E
from prism.comp2.evalsim import answers

NETS = ["nt_s51", "nt_s51_ft", "fz_s41", "fe_s141", "fe_s141_ft", "fw_s161_ft"]
BASELINES = ["resnet18", "vit_tiny"]
KEYS = {"Q1": "count", "Q2": "q2", "Q3": "edge", "Q4": "share", "Q5": "largest"}


def baseline(arch, grids):
    import baseline_cnn_vit as B
    ck = torch.load(f"runs/baseline/{arch}/best.pt", map_location="cuda", weights_only=True)
    m = B.FiveHeads(arch).cuda()
    m.load_state_dict(ck["state_dict"])
    return B.posterior(m, grids, "d4")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/predictions/set_a")
    ap.add_argument("--only", nargs="*", default=NETS + ["final"] + BASELINES)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    cfg = {**yaml.safe_load(open("configs/comp2_5090.yaml")), "split": "runs/comp2/split.npz"}
    sv = E.SimVal(cfg, 4096, 777, "simval")
    post = {}

    def save(name, pred):
        pred = {q: np.asarray(v).astype(np.int8) for q, v in pred.items()}
        path = os.path.join(a.out, name + ".npz")
        if a.check:
            z = np.load(path)
            print(f"[check] {name}: {sum(int((z[q] != pred[q]).sum()) for q in KEYS)} of {5 * len(sv.grids)} "
                  "values differ from the shipped file", flush=True)
        else:
            os.makedirs(a.out, exist_ok=True)
            np.savez_compressed(path, **pred)
            print(f"[save] {path}", flush=True)

    def run(name):
        if name in BASELINES:
            return baseline(name, sv.grids)
        if name == "final":
            for t in ("fe_s141_ft", "fw_s161_ft"):
                post[t] = post[t] if t in post else run(t)
            return {k: (post["fe_s141_ft"][k] + post["fw_s161_ft"][k]) / 2 for k in post["fe_s141_ft"]}
        post[name] = E.posterior([E.load(f"runs/comp2/{name}/best.pt")[0]], sv.grids, views="canon8")
        return post[name]

    save("truth", {"Q1": sv.y["count"], "Q2": [x for _, x in sv.q2], "Q3": sv.y["edge"], "Q4": sv.y["share"],
                   "Q5": sv.largest})
    for name in a.only:
        p = answers(run(name), sv)
        save(name, {q: p[k] for q, k in KEYS.items()})


if __name__ == "__main__":
    main()
