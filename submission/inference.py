"""Answer all questions of test.csv from the wafer images with two SetProgramNets (8 fixed views each).

uv run python inference.py --data_dir <data folder> --output <submission.csv>
"""
import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]

import numpy as np
import torch

from prism.comp.data import load_split
from prism.comp.rules import load_cause_sheet
from prism.comp2 import engine as E


def seed_all(s=0):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    t_start = time.time()
    seed_all(0)
    with open(os.path.join(HERE, "method.json")) as f:
        cfg = json.load(f)
    views = cfg.get("views", "single")
    test = load_split(a.data_dir, "test")
    sheet = load_cause_sheet(os.path.join(a.data_dir, "cause_reference_sheet.csv"))
    with open(os.path.join(HERE, cfg["priors"])) as f:
        priors = {k: np.asarray(v) for k, v in json.load(f).items()}
    priors["sheet"] = sheet
    nets = [n["weights"] for n in cfg.get("networks", [cfg])]
    print(f"[data] {len(test)} test wafers; network(s) {', '.join(nets)}; views {views}", flush=True)

    models = []
    for n in nets:
        model, ck = E.load(os.path.join(HERE, "assets", n))
        models.append(model)
        print(f"[network] {n}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters, "
              f"step {ck.get('step')}", flush=True)
    P = E.posterior(models, [w.grid for w in test], bs=16, views=views)
    print(f"[network] posterior done ({len(models)} network(s))", flush=True)

    out = []
    for i, w in enumerate(test):
        d = E.decide(w.qs, {k: v[i] for k, v in P.items()}, priors)
        out += [(Q.row_id, d[q]) for q, Q in w.qs.items()]
    out.sort()
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    with open(a.output, "w", newline="") as f:
        f.write("row_id,answer\n" + "".join(f"{r},{x}\n" for r, x in out))
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    print(f"[done] {len(out)} rows -> {a.output} in {time.time() - t_start:.0f}s; "
          f"peak GPU memory (torch) {peak:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
