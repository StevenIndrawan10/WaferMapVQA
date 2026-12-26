"""Write runs/comp2/split_all.npz: all labelled WM-811K wafers as training sources."""
import os
import sys

import numpy as np

src = sys.argv[1] if len(sys.argv) > 1 else "runs/comp2/split.npz"
dst = sys.argv[2] if len(sys.argv) > 2 else "runs/comp2/split_all.npz"
z = np.load(src)
train = np.unique(np.concatenate([z["train"], z["simval"]]))
if os.path.exists(dst):
    print(f"[split-all] {dst} exists ({len(np.load(dst)['train'])} training sources)")
else:
    np.savez(dst, train=train, simval=z["simval"])
    print(f"[split-all] {len(z['train'])} + {len(z['simval'])} -> {len(train)} training wafers in {dst}")
