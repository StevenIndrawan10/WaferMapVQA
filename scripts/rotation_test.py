"""Answers that change when all test images are rotated or flipped (report Section V-E and Section VI).

python scripts/rotation_test.py runs/ablation/rotation.json [--final]
Without --final: N1 with one view, 2 minutes. --final: the submitted system, 8 orientations of about 4 minutes each. Also reports how far the group-normalization weights drift apart between the 8 orientation copies.
"""
import argparse
import hashlib
import json
import os

import _bootstrap  # noqa: F401
import numpy as np
import torch

from prism.comp.data import load_split
from prism.comp.rules import load_cause_sheet
from prism.comp2 import engine as E
from prism.geometry import D4, apply_grid

NAMES = ["identity", "rot90", "rot180", "rot270", "flip_h", "anti_transpose", "flip_v", "transpose"]


def single(model, grids, fp16):
    out = []
    with torch.no_grad():
        for s in range(0, len(grids), 32):
            g = torch.from_numpy(grids[s:s + 32].astype(np.int64)).to(E.device())
            with torch.autocast("cuda", enabled=fp16):
                o = model(g)
            out.append({k: v.cpu().numpy() for k, v in model.marginals({k: v.float() for k, v in o.items()}).items()})
    return {k: np.concatenate([p[k] for p in out]) for k in out[0]}


def drift(model):
    """Range of each group-normalization scale / shift over its 8 orientation copies, divided by the mean absolute value."""
    r = {"scale": [], "shift": []}
    for m in model.modules():
        if isinstance(m, torch.nn.GroupNorm):
            for k, p in (("scale", m.weight), ("shift", m.bias)):
                p = p.detach().reshape(-1, 8)
                r[k].append(float((p.amax(1) - p.amin(1)).mean() / p.abs().mean()))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    test = load_split("data", "test")
    priors = {**json.load(open("submission/priors.json")), "sheet": load_cause_sheet("data/cause_reference_sheet.csv")}

    def letters(P):
        rows = []
        for i, w in enumerate(test):
            d = E.decide(w.qs, {k: v[i] for k, v in P.items()}, priors)
            rows += [(Q.row_id, d[q]) for q, Q in w.qs.items()]
        return sorted(rows)

    n1 = E.load("runs/comp2/fe_s141_ft/best.pt")[0]
    modes = {} if a.final else {"N1, one view, fp16": lambda g: single(n1, g, True), "N1, one view, fp32": lambda g: single(n1, g, False)}
    if a.final:
        nets = [n1, E.load("runs/comp2/fw_s161_ft/best.pt")[0]]
        modes["final, 8 fixed views"] = lambda g: E.posterior(nets, g, views="canon8")
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    res["group_norm_drift_N1 (one value per layer)"] = drift(n1)
    for name, f in modes.items():
        ref, res[name] = None, {}
        for t, label in zip(D4, NAMES):
            ans = letters(f(np.stack([apply_grid(w.grid, t) for w in test])))
            ref = ref or ans
            md5 = hashlib.md5(("row_id,answer\n" + "".join(f"{r},{x}\n" for r, x in ans)).encode()).hexdigest()
            res[name][label] = {"changed": sum(x != y for x, y in zip(ans, ref)), "md5": md5}
            print(name, label, res[name][label], flush=True)
            with open(a.out, "w") as f_:
                json.dump(res, f_, indent=1)


if __name__ == "__main__":
    main()
