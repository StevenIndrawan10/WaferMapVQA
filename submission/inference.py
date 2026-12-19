"""WaferMapVQA inference (CS6550 final project): writes submission.csv for the competition's test.csv.

    uv run python inference.py --data_dir <folder with test.csv, images/, cause_reference_sheet.csv> --output submission.csv

method.json selects the method of this package:
  "network": SetProgramNet answers every question (exact posterior over the 44 defect sets, balanced-accuracy rule).
  "hybrid":  certify-or-generalise. Each test wafer is explained die for die as one public WM-811K normal wafer plus
             up to three public WM-811K defect patterns (the host's documented construction); a wafer is answered from
             the explanation only if every exact explanation found gives the same answers, otherwise the network
             answers. Three passes of growing search width, exactly as the selected Kaggle submission.
The WM-811K library is built by setup.sh from the official MIR-Lab release. No test labels, no training on test
images, no remote API: everything below runs offline on the given data.
"""
import argparse
import gc
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "scripts")]

import numpy as np  # noqa: E402
import torch  # noqa: E402

from prism.comp.data import load_split  # noqa: E402
from prism.comp.rules import load_cause_sheet  # noqa: E402
from prism.comp2 import engine as E  # noqa: E402

# the three passes of the selected submission (README: retrieve.py first pass, --retry_top 20000, then pass 3)
PASSES = [
    dict(lib="labelled", top=1500, tol=0.5, max_nodes=20000, on="all"),
    dict(lib="labelled", top=20000, tol=0.3, max_nodes=100000, on="unexplained"),
    dict(lib="labelled+unlabelled", top=200000, tol=0.0, max_nodes=1000000, on="uncertified"),
]


def seed_all(s=0):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def retrieve_all(test, assets):
    from prism.comp2.gen import MAX_DIM
    from retrieve import KEYS, Library, explain, facts
    res, nsol, lib, L = {}, {w.image_id: 0 for w in test}, None, None
    for n, p in enumerate(PASSES, 1):
        if p["lib"] != lib:
            L = None
            gc.collect()
            torch.cuda.empty_cache()
            unlab = os.path.join(assets, "unlab40.npz") if p["lib"] == "labelled+unlabelled" else None
            L, lib = Library(os.path.join(assets, "wm811k.npz"), MAX_DIM, unlab), p["lib"]
        if p["on"] == "all":
            todo = test
        elif p["on"] == "unexplained":
            todo = [w for w in test if nsol[w.image_id] == 0]
        else:
            todo = [w for w in test if w.image_id not in res]
        t0 = time.time()
        for w in todo:
            S = explain(L, w.grid, top=p["top"], tol=p["tol"], max_nodes=p["max_nodes"])
            F = [facts(w.grid, m) for m in S]
            nsol[w.image_id] = len(S)
            if F and all(all(f[k] == F[0][k] for k in KEYS) for f in F):
                res[w.image_id] = F[0]
        print(f"[retrieve] pass {n}: {len(todo)} wafers searched, certified {len(res)}/{len(test)} "
              f"({time.time() - t0:.0f}s)", flush=True)
    del L
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    t_start = time.time()
    seed_all(0)
    with open(os.path.join(HERE, "method.json")) as f:
        cfg = json.load(f)
    assets = os.path.join(HERE, "assets")
    test = load_split(a.data_dir, "test")
    sheet = load_cause_sheet(os.path.join(a.data_dir, "cause_reference_sheet.csv"))
    with open(os.path.join(HERE, cfg["priors"])) as f:
        priors = {k: np.asarray(v) for k, v in json.load(f).items()}
    priors["sheet"] = sheet
    print(f"[data] {len(test)} test wafers; method {cfg['method']}; network {cfg['weights']}", flush=True)

    model, ck = E.load(os.path.join(assets, cfg["weights"]))
    npar = sum(p.numel() for p in model.parameters()) / 1e6
    P = E.posterior([model], [w.grid for w in test])
    print(f"[network] {npar:.2f} M parameters, step {ck.get('step')}, posterior done", flush=True)
    del model
    torch.cuda.empty_cache()

    if cfg["method"] == "hybrid":
        from retrieve import onehot
        R = retrieve_all(test, assets)
        for i, w in enumerate(test):
            if w.image_id in R:
                for k, v in onehot(R[w.image_id]).items():
                    if k in P:
                        P[k][i] = v
        print(f"[hybrid] certified answers on {len(R)}/{len(test)} wafers; the network answers the rest", flush=True)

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
