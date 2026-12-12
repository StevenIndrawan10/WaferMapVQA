"""Input encoding and equivariant label codecs shared by training and inference."""
from typing import Dict, List, Optional

import numpy as np

from ..constants import DIRECTIONAL_FIELDS, Q4_FIELDS
from ..data.answers import norm_item
from ..geometry import D4, map_dir, map_ori, map_text, polar_maps, wafer_frame


def resize_nearest(a: np.ndarray, size: int) -> np.ndarray:
    h, w = a.shape[-2:]
    ys = np.minimum((np.arange(size) + 0.5) * h / size, h - 1).astype(int)
    xs = np.minimum((np.arange(size) + 0.5) * w / size, w - 1).astype(int)
    return a[..., ys[:, None], xs[None, :]]


def pad_info(h, w, mult=8):
    H = int(np.ceil(h / mult) * mult)
    W = int(np.ceil(w / mult) * mult)
    return (H - h) // 2, (W - w) // 2, H, W


def pad_to(a, info, value=0):
    top, left, H, W = info
    h, w = a.shape[-2:]
    out = np.full(a.shape[:-2] + (H, W), value, dtype=a.dtype)
    out[..., top:top + h, left:left + w] = a
    return out


def unpad(a, info, h, w):
    top, left, _, _ = info
    return a[..., top:top + h, left:left + w]


def encode_grid(grid: np.ndarray, size: Optional[int] = None):
    """grid (H, W) in {0,1,2} -> float32 (6, Hp, Wp), plus (pad_info, working H, W)."""
    g = resize_nearest(grid, size) if size else grid
    h, w = g.shape
    info = pad_info(h, w)
    gp = pad_to(g, info, 0)
    onehot = np.stack([gp == 0, gp == 1, gp == 2]).astype(np.float32)
    frame = wafer_frame(gp > 0)
    r, _, x, y = polar_maps(gp.shape, frame)
    coords = np.stack([x, y, r]).astype(np.float32)
    coords = np.clip(coords, -1.5, 1.5)
    return np.concatenate([onehot, coords], 0), info, (h, w)


class LocVocab:
    """Q3 answer vocabulary with the permutation induced by every D4 view."""

    def __init__(self, items: List[str]):
        self.items = list(items)
        self.index = {norm_item(s): i for i, s in enumerate(self.items)}
        self.perm = {}
        for t in D4:
            p = np.full(len(self.items), -1, dtype=np.int64)
            for i, s in enumerate(self.items):
                j = self.index.get(norm_item(map_text(s, t)))
                if j is not None:
                    p[i] = j
            self.perm[t] = p

    def __len__(self):
        return len(self.items)

    def encode(self, items: List[str]):
        v = np.zeros(len(self.items), dtype=np.float32)
        ok = True
        for s in items or []:
            j = self.index.get(norm_item(s))
            if j is None:
                ok = False
            else:
                v[j] = 1
        return v, ok

    def transform(self, v: np.ndarray, t):
        """Labels of the original map -> labels of view t (None if some label leaves the vocab)."""
        p = self.perm[t]
        if (v[p < 0] > 0).any():
            return None
        out = np.zeros_like(v)
        out[p[p >= 0]] = v[p >= 0]
        return out

    def back(self, probs_view: np.ndarray, t):
        """Probabilities predicted on view t -> original frame (entries w/o image get NaN)."""
        p = self.perm[t]
        out = np.full(probs_view.shape, np.nan, dtype=np.float32)
        out[..., p >= 0] = probs_view[..., p[p >= 0]]
        return out


FACT_NAMES = list(Q4_FIELDS.keys())


def fact_perm(field: str, t):
    vals = Q4_FIELDS[field]
    idx = {v: i for i, v in enumerate(vals)}
    p = np.arange(len(vals))
    if field == "c1_where":
        for i, v in enumerate(vals):
            if v.endswith(" side"):
                p[i] = idx[f"{map_dir(v.split()[0], t)} side"]
    elif field == "c1_ori":
        for i, v in enumerate(vals):
            if v != "-":
                p[i] = idx[map_ori(v, t)]
    return p


FACT_PERMS = {(f, t): fact_perm(f, t) for f in FACT_NAMES for t in D4}


def encode_facts(fields: Optional[Dict]) -> np.ndarray:
    y = np.full(len(FACT_NAMES), -1, dtype=np.int64)
    if not fields:
        return y
    for i, f in enumerate(FACT_NAMES):
        v = fields.get(f)
        vals = Q4_FIELDS[f]
        if v is not None and v in vals:
            y[i] = vals.index(v)
    return y


def transform_facts(y: np.ndarray, t) -> np.ndarray:
    y = y.copy()
    for i, f in enumerate(FACT_NAMES):
        if f in DIRECTIONAL_FIELDS and y[i] >= 0:
            y[i] = FACT_PERMS[(f, t)][y[i]]
    return y


def back_fact_probs(field: str, probs_view: np.ndarray, t) -> np.ndarray:
    if field not in DIRECTIONAL_FIELDS:
        return probs_view
    p = FACT_PERMS[(field, t)]
    return probs_view[..., p]
