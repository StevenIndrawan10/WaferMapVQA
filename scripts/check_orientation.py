"""Verify the compass convention (image top = North) before relying on direction equivariance.

For WM38 maps whose Q4 answer names the direction of the largest cluster, we measure the cluster
direction under each of the 8 dihedral views and report which view agrees best with the labels.
Expected: view (0, 0) wins by a wide margin.
"""
import argparse

import _bootstrap  # noqa: F401
import numpy as np

from prism.data.decode import decode_cached
from prism.data.loader import load_samples
from prism.data.targets import targets
from prism.geometry import D4, map_dir
from prism.measure.tools import ToolParams, compute_facts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--max", type=int, default=1500)
    args = ap.parse_args()
    samples = [s for s in load_samples(args.root, "wm38") if s.split == "train"][: args.max]
    hits = {t: 0 for t in D4}
    n = 0
    for s in samples:
        t = targets(s)
        if not t.get("q4_fields") or not (t["q4_fields"].get("c1_where") or "").endswith("side"):
            continue
        f = compute_facts(np.array(decode_cached(s.image, "wm38")), ToolParams())
        if not f["c1_where"] or not f["c1_where"].endswith("side"):
            continue
        meas = f["c1_where"].split()[0]
        gt = t["q4_fields"]["c1_where"].split()[0]
        n += 1
        for v in D4:
            hits[v] += map_dir(meas, v) == gt
    for v in D4:
        print(f"view {v}: agreement {hits[v] / max(n, 1):.3f}")
    print(f"({n} maps). If (0, 0) is not the best, set the convention in prism/geometry.py accordingly.")


if __name__ == "__main__":
    main()
