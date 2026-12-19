"""Compositional copy-paste synthesis (training only).

WM38: single-defect training maps are split into "pattern" dies (denoised) and background. Patterns of
different types are OR-combined on top of a real *Normal* map (whose ~10% failing dies are genuine
background noise), giving unlimited multi-defect maps -- including combinations never seen in
training -- with exact per-type masks for free.
WM811: rare-class patterns are transplanted into differently-shaped real Normal wafers through
normalised polar coordinates (r, theta), with a random rotation.
Nothing here touches validation or test maps.
"""
import itertools
import math
import random
from collections import Counter, defaultdict
from typing import Dict, List, Optional

import numpy as np
from scipy import ndimage

from .constants import NUM_TYPES, TYPES
from .geometry import D4, apply_grid, wafer_frame

_K8 = np.ones((3, 3), dtype=np.int32)
_K8[1, 1] = 0
_S8 = ndimage.generate_binary_structure(2, 2)

DIFFUSE_TYPES = {"Random", "Near-full"}


def extract_pattern(grid: np.ndarray, dtype: str, nb_k: int = 3, min_size: int = 8) -> np.ndarray:
    """Pattern dies of a single-defect map (boolean mask)."""
    fail = grid == 2
    if dtype in DIFFUSE_TYPES:
        return fail.copy()
    nb = ndimage.convolve(fail.astype(np.int32), _K8, mode="constant")
    core = fail & (nb >= nb_k)
    lab, n = ndimage.label(core, structure=_S8)
    if n:
        sizes = ndimage.sum(core, lab, index=np.arange(1, n + 1))
        keep_ids = np.nonzero(sizes >= min_size)[0] + 1
        core = np.isin(lab, keep_ids)
    # recover thin borders / scratch gaps: fail dies touching the core
    grown = ndimage.binary_dilation(core, structure=_S8) & fail
    return grown


def type_masks_from_single(grid, types, nb_k=3):
    """Pseudo per-type masks for real maps with exactly one type (else None)."""
    m = np.zeros((NUM_TYPES,) + grid.shape, dtype=np.float32)
    if len(types) == 1:
        m[TYPES.index(types[0])] = extract_pattern(grid, types[0], nb_k)
        return m
    if len(types) == 0:
        return m  # Normal: all-zero masks are exact
    return None


class WM38Synth:
    def __init__(self, grids_by_types: List, seed: int = 0, excluded_combos=(), p_real_combo: float = 0.5,
                 noise_rate_jitter: float = 0.0):
        """grids_by_types: [(grid, [types])] from the TRAINING split only."""
        self.rnd = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.patterns = defaultdict(list)
        self.normals = []
        combos = Counter()
        for g, ts in grids_by_types:
            key = "+".join(sorted(ts))
            combos[key] += 1
            if len(ts) == 0:
                self.normals.append(g)
            elif len(ts) == 1:
                p = extract_pattern(g, ts[0])
                if p.sum() >= 3:
                    self.patterns[ts[0]].append(p)
        self.excluded = set(excluded_combos)
        self.real_combos = [(c, n) for c, n in combos.items() if c and "+" in c]
        # pair compatibility learned from training combinations
        self.compatible = set()
        solo = Counter()
        for c, _ in combos.items():
            ts = c.split("+") if c else []
            for a, b in itertools.combinations(sorted(ts), 2):
                self.compatible.add((a, b))
            if len(ts) > 1:
                for t in ts:
                    solo[t] += 1
        self.mixable = [t for t in TYPES if solo[t] > 0 and self.patterns.get(t)]
        self.p_real_combo = p_real_combo
        if not self.normals:  # fall back to empty wafers with Bernoulli noise
            ref = grids_by_types[0][0]
            self.normals = [np.where(ref > 0, 1, 0).astype(np.int8)]
            self.noise_rate = 0.1
        else:
            self.noise_rate = None

    def ready(self):
        return len(self.mixable) >= 2

    def sample_combo(self) -> List[str]:
        for _ in range(100):
            if self.real_combos and self.rnd.random() < self.p_real_combo:
                cs, ws = zip(*self.real_combos)
                c = self.rnd.choices(cs, weights=ws)[0].split("+")
            else:
                k = self.rnd.choice([2, 2, 3, 3, 4])
                if k > len(self.mixable):
                    continue
                c = sorted(self.rnd.sample(self.mixable, k))
                if not all((a, b) in self.compatible for a, b in itertools.combinations(c, 2)):
                    continue
            if "+".join(sorted(c)) in self.excluded:
                continue
            if all(self.patterns.get(t) for t in c):
                return sorted(c)
        return sorted(self.rnd.sample(self.mixable, 2))

    def sample(self, types: Optional[List[str]] = None):
        types = types or self.sample_combo()
        base = self.rnd.choice(self.normals)
        on = base > 0
        if self.noise_rate is not None:
            fail = (self.np_rng.random(base.shape) < self.noise_rate) & on
        else:
            t = self.rnd.choice(D4)
            fail = apply_grid(base == 2, t) & on
        masks = np.zeros((NUM_TYPES,) + base.shape, dtype=np.float32)
        for ty in types:
            p = self.rnd.choice(self.patterns[ty])
            p = apply_grid(p, self.rnd.choice(D4)) & on
            masks[TYPES.index(ty)] = p
            fail |= p
        grid = np.where(on, np.where(fail, 2, 1), 0).astype(np.int8)
        return grid, types, masks


class WM811Transplant:
    """Transplant rare-class patterns into real Normal wafers of other shapes."""

    def __init__(self, items: List, rare_classes: List[str], seed: int = 0):
        """items: [(grid, class_name)] from the TRAINING split only."""
        self.rnd = random.Random(seed)
        self.donors = defaultdict(list)
        self.hosts = []
        for g, c in items:
            if c == "Normal":
                self.hosts.append(g)
            elif c in rare_classes:
                p = extract_pattern(g, c, nb_k=2, min_size=4)
                if p.sum() >= 3:
                    self.donors[c].append((g, p))
        self.classes = [c for c in rare_classes if self.donors.get(c)]

    def ready(self):
        return bool(self.classes) and bool(self.hosts)

    def sample(self, cls: Optional[str] = None):
        cls = cls or self.rnd.choice(self.classes)
        src, pat = self.rnd.choice(self.donors[cls])
        host = self.rnd.choice(self.hosts)
        on_h = host > 0
        cy, cx, R = wafer_frame(on_h)
        sy, sx, sR = wafer_frame(src > 0)
        rot = self.rnd.uniform(0, 2 * math.pi) if cls not in ("Edge-Loc", "Loc", "Scratch") or self.rnd.random() < 0.9 else 0.0
        flip = self.rnd.random() < 0.5
        yy, xx = np.nonzero(on_h)
        dx, dy = (xx - cx) / R, (cy - yy) / R
        if flip:
            dx = -dx
        c, s = math.cos(rot), math.sin(rot)
        rx, ry = c * dx - s * dy, s * dx + c * dy
        u = np.clip(np.round(sx + rx * sR).astype(int), 0, src.shape[1] - 1)
        v = np.clip(np.round(sy - ry * sR).astype(int), 0, src.shape[0] - 1)
        hit = pat[v, u]
        mask = np.zeros(host.shape, dtype=bool)
        mask[yy[hit], xx[hit]] = True
        fail = (host == 2) | mask
        grid = np.where(on_h, np.where(fail, 2, 1), 0).astype(np.int8)
        masks = np.zeros((NUM_TYPES,) + host.shape, dtype=np.float32)
        masks[TYPES.index(cls)] = mask
        return grid, cls, masks
