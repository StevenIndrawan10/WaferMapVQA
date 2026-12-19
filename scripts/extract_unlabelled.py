"""Unlabelled WM-811K wafers (failureType empty) as extra background candidates for retrieval.
Uses only the public pickle; no competition image is read. Keeps wafers with max side <= MAX_DIM, stored at 40x40.

python -I scripts/extract_unlabelled.py --pkl external/wm811k/LSWMD.pkl --out external/wm811k/unlab40.npz
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from convert_wm811k import SafeUnpickler, _label  # noqa: E402
from prism.comp.rules import resize40  # noqa: E402
from prism.comp2.gen import MAX_DIM  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.pkl, "rb") as f:
        df = SafeUnpickler(f, encoding="latin1").load()
    G, idx = [], []
    for n, (wm, ft) in enumerate(zip(df["waferMap"].values, df["failureType"].values)):
        if _label(ft) != "":
            continue
        g = np.asarray(wm, dtype=np.uint8)
        if max(g.shape) <= MAX_DIM:
            G.append(resize40(g)); idx.append(n)
    np.savez_compressed(a.out, grids=np.stack(G).astype(np.uint8), row=np.array(idx))
    print("kept", len(G), "unlabelled wafers ->", a.out)


if __name__ == "__main__":
    main()
