"""Merge certificate files from scripts/retrieve.py passes (each pass covers different wafers).

python scripts/merge_retrieval.py runs/comp2/retrieval_test.npz runs/comp2/retrieval_test_p3.npz --out runs/comp2/retrieval_test_all.npz
"""
import argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("inputs", nargs="+")
ap.add_argument("--out", required=True)
a = ap.parse_args()
Z = [np.load(p) for p in a.inputs]
z = {k: np.concatenate([zi[k] for zi in Z]) for k in Z[0].files}
assert len(set(z["ids"])) == len(z["ids"]), "a wafer is certified in two passes"
o = np.argsort(z["ids"])
np.savez(a.out, **{k: v[o] for k, v in z.items()})
print(f"[merge] {len(o)} certified wafers -> {a.out}")
