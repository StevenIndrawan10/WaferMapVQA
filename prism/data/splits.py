"""Leak-free development splits.

* Only the official TRAIN maps are split (train / val / heldout-combo). The official test set is
  touched exactly once, by scripts/predict.py.
* Identical die grids are grouped (hash of the decoded grid) and always land in the same split, so a
  duplicated map can never be in train and val at once (MixedWM38 contains exact duplicates).
* Stratified by class combination (WM38) or class (WM811).
* Compositional generalisation protocol (WM38): some multi-defect combinations are removed from
  training entirely ("heldout") and only appear at evaluation.
"""
import hashlib
import json
import random
from collections import defaultdict
from typing import Dict, List

from .decode import decode_cached
from .targets import strat_key, targets

# default held-out combinations: one 2-type, two 3-type, one 4-type (all built from pairs that still
# occur in other training combinations, so the test is "new combination of known parts")
DEFAULT_HELDOUT = ["Center+Loc+Scratch", "Donut+Edge-Loc+Scratch", "Edge-Ring+Loc", "Center+Edge-Loc+Loc+Scratch"]


def grid_hash(path, dataset):
    g = decode_cached(path, dataset)
    return hashlib.sha1(g.tobytes() + bytes(str(g.shape), "ascii")).hexdigest()[:16]


def make_splits(samples, val_frac=0.15, seed=0, heldout_combos=None, verbose=True) -> Dict[str, str]:
    rnd = random.Random(seed)
    train = [s for s in samples if s.split == "train"]
    groups = defaultdict(list)
    keys = {}
    for s in train:
        h = grid_hash(s.image, s.dataset)
        groups[h].append(s)
        keys[h] = strat_key(s, targets(s))
    heldout = set(heldout_combos or [])
    by_key = defaultdict(list)
    for h, k in keys.items():
        by_key[k].append(h)
    assign = {}
    n_dup = sum(len(v) - 1 for v in groups.values())
    for k, hs in sorted(by_key.items()):
        if k in heldout:
            for h in hs:
                assign[h] = "heldout"
            continue
        rnd.shuffle(hs)
        n_val = max(1, int(round(len(hs) * val_frac))) if len(hs) >= 4 else 0
        for i, h in enumerate(hs):
            assign[h] = "val" if i < n_val else "train"
    out = {}
    for h, ss in groups.items():
        for s in ss:
            out[s.uid] = assign[h]
    for s in samples:
        if s.split != "train":
            out[s.uid] = s.split  # official val/test untouched
    if verbose:
        cnt = defaultdict(int)
        for v in out.values():
            cnt[v] += 1
        print(f"[splits] {dict(cnt)}  (exact-duplicate maps grouped: {n_dup}, held-out combos: {sorted(heldout)})")
    return out


def save_splits(splits, path):
    with open(path, "w") as f:
        json.dump(splits, f)


def load_splits(path):
    with open(path) as f:
        return json.load(f)


def apply_splits(samples, splits):
    for s in samples:
        if s.uid in splits:
            s.split = splits[s.uid]
    return samples


def leakage_report(samples) -> Dict:
    """Count exact-duplicate grids shared between official train and official test (reported, never used)."""
    tr = {grid_hash(s.image, s.dataset) for s in samples if s.split in ("train", "val", "heldout")}
    te = [s for s in samples if s.split == "test"]
    shared = sum(grid_hash(s.image, s.dataset) in tr for s in te)
    return {"test_maps": len(te), "test_maps_with_identical_train_grid": shared}
