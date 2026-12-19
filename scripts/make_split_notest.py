"""Training split with every WM-811K source of the certified test wafers removed (source_audit.py output), so a network
trained on it has provably never seen the pieces the test wafers were built from. Removing data can only make the task
harder; test answers are never used. Also removes WM-811K wafers whose rendered pattern is identical to an excluded one.

  python scripts/make_split_notest.py --audit runs/comp2/audit_test.json --out runs/comp2/exclude_test.txt
  python scripts/make_split_notest.py --audit runs/comp2/audit_test.json --out runs/comp2/exclude_test.txt \
      --split_out runs/comp2/split_notest.npz      # also writes split.npz with the listed indices removed from train
"""
import argparse
import json

import _bootstrap  # noqa: F401
import numpy as np

from prism.comp2.gen import MAX_DIM
from retrieve import Library

ap = argparse.ArgumentParser()
ap.add_argument("--wm", default="external/wm811k/wm811k.npz")
ap.add_argument("--audit", required=True)
ap.add_argument("--pool", default="runs/comp2/split.npz")
ap.add_argument("--out", required=True)
ap.add_argument("--split_out", default=None, help="also write the pool split with the excluded wafers removed from train")
a = ap.parse_args()
A = json.load(open(a.audit))
pat = {i for r in A["rows"] for i in r["src"]}
bg = {i for r in A["rows"] for i in r["bg"]}
L = Library(a.wm, MAX_DIM)
h = np.array([hash(p.tobytes()) for p in L.P])
bad = set(h[np.isin(L.PI, list(pat))].tolist())
dup = set(L.PI[np.isin(h, list(bad))].tolist())               # every source with a view identical to an excluded one
ex = sorted(pat | dup | bg)
train = np.load(a.pool)["train"]
print(f"[notest] pattern sources {len(pat)} (+{len(dup - pat)} identical renders), backgrounds {len(bg)}; "
      f"excluded {len(ex)}, of which {int(np.isin(train, ex).sum())} in the clean training split ({len(train)})")
np.savetxt(a.out, np.array(ex, dtype=np.int64), fmt="%d")
if a.split_out:
    z = np.load(a.pool)
    keep = z["train"][~np.isin(z["train"], np.array(ex, dtype=np.int64))]
    np.savez(a.split_out, train=keep, simval=z["simval"])
    print(f"[notest] {a.split_out}: {len(keep)} training sources (simval unchanged, {len(z['simval'])})")
