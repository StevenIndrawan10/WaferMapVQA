"""Compare a few candidate ensembles (plain averaging) on simulated wafers built like the test:
the host synthesised the test from WM-811K, so the wafers here are generated from the FULL WM-811K pool
(runs/comp2/split_all.npz), with the test-like defect-count mix. No labelled or test wafer is used.

The winner is chosen on one simulated set (seed 4242) and reported on an independent one (seed 999).

python scripts/compare_ensembles.py --group run3=sp_s0_ft,sp_s1_ft,sp_s2_ft --group full=fp_s20_ft,fb_s30_ft \
       [--split runs/comp2/split_all.npz] [--n 4096] [--out runs/comp2/compare5]
Writes <out>/compare.json ("best": name and tags).
"""
import argparse
import json
import os
import time

import _bootstrap  # noqa: F401
import numpy as np

from prism.comp2 import engine as E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", action="append", required=True, help="name=tag1,tag2,...")
    ap.add_argument("--work", default="runs/comp2")
    ap.add_argument("--split", default="runs/comp2/split_all.npz")
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--out", default="runs/comp2/compare5")
    a = ap.parse_args()
    t0 = time.time()
    groups = {}
    for g in a.group:
        name, tags = g.split("=", 1)
        tags = [t for t in tags.split(",") if t]
        miss = [t for t in tags if not os.path.exists(os.path.join(a.work, t, "best.pt"))]
        if miss:
            print(f"[compare] skipping group {name}: missing {miss}")
            continue
        groups[name] = tags
    tags = sorted({t for v in groups.values() for t in v})
    L = {t: E.load(os.path.join(a.work, t, "best.pt"))[0] for t in tags}
    cfg = {**E.load(os.path.join(a.work, tags[0], "best.pt"))[1]["cfg"], "split": a.split}
    sets = {"selection": E.SimVal(cfg, a.n, 4242, "train"), "report": E.SimVal(cfg, a.n, 999, "train")}
    P = {k: {t: E.posterior([L[t]], sv.grids) for t in tags} for k, sv in sets.items()}
    print(f"[compare] {len(tags)} networks, {len(groups)} groups, full-pool simulated wafers ({time.time() - t0:.0f}s)")

    def score(which, members):
        Pm = {k: np.mean([P[which][t][k] for t in members], 0) for k in P[which][members[0]]}
        orig = E.posterior
        E.posterior = lambda models, grids, bs=256: Pm
        try:
            return sets[which].score([None])
        finally:
            E.posterior = orig

    rows = {}
    for t in tags:
        print(f"  single {t:14s} selection {score('selection', [t])['sim']:.4f}  report {score('report', [t])['sim']:.4f}")
    for name, members in groups.items():
        s, r = score("selection", members), score("report", members)
        rows[name] = {"tags": members, "selection": s, "report": r}
        print(f"[compare] {name:12s} ({len(members)} nets) selection {s['sim']:.4f}  report {r['sim']:.4f}  | report: "
              + " ".join(f"{k}={r[k]:.3f}" for k in ("count", "edge", "share", "q2", "largest")))
    best = max(rows, key=lambda k: rows[k]["selection"]["sim"])
    print(f"[compare] best on the selection set: {best} -> independent report-set score {rows[best]['report']['sim']:.4f}")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "compare.json"), "w") as f:
        json.dump({"groups": rows, "best": best, "best_tags": rows[best]["tags"]}, f, indent=1)


if __name__ == "__main__":
    main()
