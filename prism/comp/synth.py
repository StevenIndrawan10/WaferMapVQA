"""Generator that rebuilds competition-style wafers from public WM-811K wafers, with exact labels.

wafer = random normal WM-811K wafer (resized 40x40, random D4)
        OR  k defect patterns, each from a random WM-811K defect wafer of a distinct class
            (resized 40x40, random D4, denoised with rules.extract_pattern), clipped to the wafer.
Labels for all five questions follow from the per-type masks (rules.answers_from_latent).
Background sampling is re-weighted so that wafer shapes and background failure rates match the
competition backgrounds recovered from the training set.
"""
import random
from typing import Dict, List, Optional

import numpy as np

from ..constants import TYPES
from ..geometry import D4, apply_grid
from .rules import answers_from_latent, extract_pattern, resize40


class WM811KPool:
    def __init__(self, npz_path: str, max_normals: int = 60000, seed: int = 0, bg_stats: Optional[Dict] = None,
                 exclude_lots=()):
        d = np.load(npz_path, allow_pickle=True)
        grids, labels, lots = d["grids"], d["label"], d["lot"]
        rng = np.random.default_rng(seed)
        excl = set(exclude_lots)
        idx_n = [i for i in np.nonzero(labels == "none")[0] if lots[i] not in excl]
        if len(idx_n) > max_normals:
            idx_n = rng.choice(idx_n, max_normals, replace=False)
        self.normals = np.stack([resize40(grids[i]) for i in idx_n]).astype(np.int8)
        self.normal_shape = [grids[i].shape for i in idx_n]
        self.defects = {}
        for t in TYPES:
            ii = [i for i in np.nonzero(labels == t)[0] if lots[i] not in excl]
            self.defects[t] = np.stack([resize40(grids[i]) for i in ii]).astype(np.int8)
        self.bg_weights = None
        if bg_stats is not None:
            self.set_bg_weights(bg_stats)

    def set_bg_weights(self, bg_stats):
        """Importance weights so that (on-die count, background fail-rate bin) match the competition."""
        on = (self.normals > 0).sum((1, 2))
        ff = (self.normals == 2).sum((1, 2)) / np.maximum(on, 1)
        fbin = np.digitize(ff, bg_stats["ff_edges"])
        p_on = bg_stats["on_hist"]  # dict on_count -> prob
        p_ff = bg_stats["ff_hist"]  # array over bins
        cnt_on = {}
        for v in on:
            cnt_on[int(v)] = cnt_on.get(int(v), 0) + 1
        cnt_ff = np.bincount(fbin, minlength=len(p_ff))
        w = np.array([(p_on.get(int(o), 0.0) + 1e-4) / cnt_on[int(o)] * (p_ff[b] + 1e-3) / max(cnt_ff[b], 1)
                      for o, b in zip(on, fbin)])
        self.bg_weights = w / w.sum()


SOLO_ONLY = ("Near-full", "Random")              # observed only as single defects in train
EXCLUSIVE = (("Center", "Donut"), ("Edge-Loc", "Edge-Ring"))  # MixedWM38-style exclusivity


def valid_combos(k, exclusive=True):
    import itertools
    pool = [t for t in TYPES if t not in SOLO_ONLY] if k > 1 else TYPES
    out = []
    for c in itertools.combinations(pool, k):
        if exclusive and any(a in c and b in c for a, b in EXCLUSIVE):
            continue
        out.append(list(c))
    return out


class Generator:
    def __init__(self, pool: WM811KPool, count_probs=(0.08, 0.22, 0.22, 0.48), seed=0, exclusive=True,
                 combo_weights=None):
        self.pool = pool
        self.count_probs = np.asarray(count_probs) / np.sum(count_probs)
        self.combos = {k: valid_combos(k, exclusive) for k in (1, 2, 3)}
        self.combo_weights = combo_weights or {}
        self.rng = np.random.default_rng(seed)

    def reseed(self, seed):
        self.rng = np.random.default_rng(seed)

    def sample(self, types: Optional[List[str]] = None):
        r = self.rng
        P = self.pool
        i = r.choice(len(P.normals), p=P.bg_weights) if P.bg_weights is not None else r.integers(len(P.normals))
        bg = apply_grid(P.normals[i], D4[r.integers(8)])
        on = bg > 0
        if types is None:
            k = int(r.choice(4, p=self.count_probs))
            if k == 0:
                types = []
            else:
                cs = self.combos[k]
                w = np.array([self.combo_weights.get("+".join(c), 1.0) for c in cs])
                types = cs[r.choice(len(cs), p=w / w.sum())]
        fail = bg == 2
        masks = {}
        for t in types:
            src = P.defects[t][r.integers(len(P.defects[t]))]
            src = apply_grid(src, D4[r.integers(8)])
            m = extract_pattern(src == 2, t) & on
            masks[t] = m
            fail = fail | m
        grid = np.where(on, np.where(fail, 2, 1), 0).astype(np.int8)
        lab = answers_from_latent(grid, masks)
        mask_arr = np.zeros((len(TYPES), 40, 40), np.float32)
        for t, m in masks.items():
            mask_arr[TYPES.index(t)] = m & fail
        return grid, mask_arr, lab
