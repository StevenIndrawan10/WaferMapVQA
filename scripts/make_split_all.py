"""Full-pool split for run 5: every WM-811K wafer becomes a training source (rule 5 allows the original WM-811K).

runs/comp2/split_all.npz:  train  = old train + old simval (all sources, incl. those of the 520 labelled wafers)
                           simval = old simval (kept only so the training loop has a monitor set; now in-pool)
The test images are never read. Clean (held-out) numbers from runs 3-4 stay the honest generalisation estimate.
"""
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
