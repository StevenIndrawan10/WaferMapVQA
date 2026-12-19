"""Does source retrieval generalise? A controlled test with no competition data.

Wafers are generated with the host's exact recipe (prism/comp2/gen.py) from the 6,849 WM-811K wafers held out of
our training pool (split 'simval'). Retrieval is then run twice:
  in-library   : the library contains every WM-811K wafer (the sources are in it, as for the Kaggle test)
  out-of-library: the library contains only the training part (the sources are NOT in it, like any real new wafer)
The network numbers for the same held-out wafers are the 'sim' scores in the training logs.

python scripts/retrieval_generalization.py --n 300
"""
import argparse
import time

import _bootstrap  # noqa: F401
import numpy as np

from prism.comp2.gen import Generator, Pool
from retrieve import KEYS, Library, explain, facts


def run(L, W, name):
    t0, solved, right = time.time(), 0, 0
    for g, lab in W:
        S = explain(L, g) or explain(L, g, top=20000, tol=0.3, max_nodes=100000)   # same two passes as retrieve.py
        F = [facts(g, m) for m in S]
        if F and all(all(f[k] == F[0][k] for k in KEYS) for f in F):
            solved += 1
            right += all(F[0][k] == lab[k] for k in KEYS)
    print(f"[{name}] certified {solved}/{len(W)} ({solved / len(W):.1%}); all facts correct on {right}/{max(solved, 1)}"
          f" certified ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", default="external/wm811k/wm811k.npz")
    ap.add_argument("--split", default="runs/comp2/split.npz")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--only_out", action="store_true", help="run only the out-of-library arm")
    a = ap.parse_args()
    pool = Pool(a.wm, a.split, "simval", max_normals=10**6)
    G = Generator(pool, seed=12345)
    W = [(g, lab) for g, _, lab in (G.sample() for _ in range(a.n))]
    if not a.only_out:
        run(Library(a.wm, 52), W, "in-library")
    run(Library(a.wm, 52, keep=np.load(a.split)["train"]), W, "out-of-library")


if __name__ == "__main__":
    main()
