"""Exact wafer-formation and answer rules (recovered from TRAIN wafers; scripts/comp2_make_split.py re-checks them).

pattern(source, class, target wafer):
  1. Near-full / Random: every failing die.   Other classes, on the source's NATIVE grid: 8-connected clusters
     with size >= max(4, 0.15 * largest cluster)
  2. centre-sampled nearest resize to 40x40, random D4, clip to the dies of the target wafer
  3. other classes: drop 8-connected pieces smaller than 8 dies
wafer = normal wafer OR patterns.   Q3: a type's largest region is judged by the median die distance if it goes
around at least ~2/3 of the wafer (angular coverage), by its centre otherwise; edge zone = beyond 0.75 R.
"""
import numpy as np
from scipy import ndimage

from ..comp.rules import KEEP_ALL, SHARE_BINS, resize40, wafer_center_radius
from ..constants import TYPES

S8 = np.ones((3, 3), int)
NATIVE_MIN, NATIVE_REL, CLIP_MIN = 4, 0.15, 8
RING_COVER, N_SECT = 0.64, 36


def filter_cc(m, amin, rel=0.0):
    lab, n = ndimage.label(m, structure=S8)
    if not n:
        return m
    sz = np.bincount(lab.ravel())
    sz[0] = 0
    keep = (sz >= amin) & (sz >= rel * sz.max())
    keep[0] = False
    return keep[lab]


def native_pattern(grid, cls):
    f = grid == 2
    return f if cls in KEEP_ALL else filter_cc(f, NATIVE_MIN, NATIVE_REL)


def native_pattern40(grid, cls):
    return resize40(native_pattern(grid, cls))


def place(pat40, cls, on):
    m = pat40 & on
    return m if cls in KEEP_ALL else filter_cc(m, CLIP_MIN)


def in_edge_zone(mask, on, frame=None):
    if not mask.any():
        return False
    cy, cx, R = frame or wafer_center_radius(on)
    lab, n = ndimage.label(mask, structure=S8)
    if n > 1:
        sz = np.bincount(lab.ravel())
        sz[0] = 0
        y, x = np.nonzero(lab == sz.argmax())
    else:
        y, x = np.nonzero(mask)
    th = np.arctan2(y - cy, x - cx) % (2 * np.pi)
    if len(np.unique((th / (2 * np.pi) * N_SECT).astype(int))) / N_SECT >= RING_COVER:
        v = np.median(np.hypot(y - cy, x - cx)) / R
    else:
        v = np.hypot(y.mean() - cy, x.mean() - cx) / R
    return bool(v > 0.75)


def labels(on, fail, masks):
    """masks {type: placed mask}; returns per-type facts and the answers."""
    frame = wafer_center_radius(on)
    area = np.zeros(len(TYPES), np.float32)
    edge = np.zeros(len(TYPES), np.float32)
    for t, m in masks.items():
        i = TYPES.index(t)
        area[i], edge[i] = m.sum(), in_edge_zone(m, on, frame)
    nf = max(int(fail.sum()), 1)
    present = area > 0
    j = int(area.argmax()) if present.any() else 8
    share = float(area[j]) / nf if j < 8 else 0.0
    return dict(present=present, area=area / nf, edge_t=edge, count=int(present.sum()),
                edge=min(int(edge.sum()), 2), share_bin=int(np.searchsorted(SHARE_BINS, share, side="right")), largest=j)
