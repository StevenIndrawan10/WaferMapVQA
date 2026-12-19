"""Choose the ensemble members fairly: greedy forward selection on held-out simulated wafers.

Selection uses a simulated set of its own (seed 4242, sources never used in training, test-like mix) that is not
the set used for checkpoint selection (seed 777); the chosen ensemble is then scored on a third set (seed 999), so
the reported number is not the one that was optimised. No labelled or test wafer is used.

python scripts/select_ensemble.py --tags sp_s0_ft sp_s1_ft ... [--n 4096] [--max 8] [--out runs/comp2/select4]
Writes <out>/selection.json with the chosen tags (in the order they were added).
"""
import argparse
import json
import os
import time

import _bootstrap  # noqa: F401
import numpy as np

from prism.comp2 import engine as E


class Cached:
    """Scores ensembles from per-network posteriors computed once (an ensemble = mean of the members' posteriors)."""

    def __init__(self, sv, models):
        self.sv = sv
        self.P = [E.posterior([m], sv.grids) for m in models]

    def score(self, idx):
        P = {k: np.mean([self.P[i][k] for i in idx], 0) for k in self.P[idx[0]]}
        orig = E.posterior
        E.posterior = lambda models, grids, bs=256: P  # reuse SimVal.score with the cached ensemble posterior
        try:
            return self.sv.score([None])
        finally:
            E.posterior = orig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--work", default="runs/comp2")
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--max", type=int, default=8)
    ap.add_argument("--min_gain", type=float, default=0.0005)
    ap.add_argument("--out", default="runs/comp2/select4")
    a = ap.parse_args()
    t0 = time.time()
    tags = [t for t in a.tags if os.path.exists(os.path.join(a.work, t, "best.pt"))]
    L = [E.load(os.path.join(a.work, t, "best.pt")) for t in tags]
    cfg = L[0][1]["cfg"]
    sel_set, rep_set = E.SimVal(cfg, a.n, 4242), E.SimVal(cfg, a.n, 999)
    S, R = Cached(sel_set, [m for m, _ in L]), Cached(rep_set, [m for m, _ in L])
    single = [(t, S.score([i])["sim"], R.score([i])["sim"]) for i, t in enumerate(tags)]
    print(f"[select] {len(tags)} candidates ({time.time() - t0:.0f}s)")
    for t, s, r in single:
        print(f"  {t:14s} selection-set sim {s:.4f}   report-set sim {r:.4f}")
    chosen, best, path = [], -1.0, []
    while len(chosen) < a.max:
        cand = [(S.score(chosen + [i])["sim"], i) for i in range(len(tags))]  # with replacement (weights)
        s, i = max(cand)
        if s < best + a.min_gain:
            break
        chosen.append(i); best = s
        path.append({"add": tags[i], "selection_sim": s})
        print(f"[select] + {tags[i]:14s} -> selection-set sim {s:.4f}")
    rep = R.score(chosen)
    allr = R.score(list(range(len(tags))))
    print(f"[select] chosen ({len(chosen)} slots, {len(set(chosen))} networks): {[tags[i] for i in chosen]}")
    print(f"[select] report-set sim (independent): chosen {rep['sim']:.4f} | all {len(tags)} averaged {allr['sim']:.4f}")
    os.makedirs(a.out, exist_ok=True)
    out = {"chosen": [tags[i] for i in chosen], "path": path, "report_sim_chosen": rep, "report_sim_all": allr,
           "single": [{"tag": t, "selection_sim": s, "report_sim": r} for t, s, r in single]}
    with open(os.path.join(a.out, "selection.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
