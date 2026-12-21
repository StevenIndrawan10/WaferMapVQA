"""WaferMapVQA inference (CS6550 final project): writes submission.csv for the competition's test.csv.

    uv run python inference.py --data_dir <folder with test.csv, images/, cause_reference_sheet.csv> --output submission.csv

Visual method only: every answer is predicted by SetProgramNet from the test image itself. The image is decoded into
its 40x40 die grid, the network outputs one posterior over the 44 admissible defect sets (with edge, largest-pattern
and share heads), and each question's letter is chosen by a balanced-accuracy rule from that posterior.
Nothing is looked up: no test image is compared, hashed or matched against WM-811K or any other data.

method.json "networks" (or a single "weights"): one network, or several whose posteriors are averaged (an ensemble of
independently trained networks). method.json "views":
  "canon8": the network sees the 8 rotations/flips of each wafer in a canonical order and averages its posteriors,
            so rotating or flipping a test image changes no answer (bit-identical output).
  "single": one forward pass per wafer.
No test labels, no training on test images, no remote API: everything runs offline on the given data.
"""
import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]

import numpy as np  # noqa: E402
import torch  # noqa: E402

from prism.comp.data import load_split  # noqa: E402
from prism.comp.rules import load_cause_sheet  # noqa: E402
from prism.comp2 import engine as E  # noqa: E402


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
    # mean posterior of the networks. canon8: 1 wafer x 8 views per batch, about 1 GB GPU (larger batches make cuDNN
    # in torch 2.7 pick convolution algorithms with a large workspace: 10 GB for the 32 M network at 2 wafers x 8
    # views). single: 16 wafers per batch, the batch size the submitted files were made with (mixed precision).
    P = E.posterior(models, [w.grid for w in test], bs=8 if views == "canon8" else 16, views=views)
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
