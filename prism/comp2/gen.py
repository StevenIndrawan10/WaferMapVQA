"""Exact wafer generator (rules.py) with deterministic seeds and a leak-free source split."""
import itertools
import json

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from ..comp.rules import resize40
from ..constants import TYPES
from ..geometry import D4, apply_grid
from .rules import filter_cc, labels, native_pattern, place

SOLO = ("Near-full", "Random")
# Sampling weights of sets with k types. All 15 pairs / 20 triples of the six mixable types are admissible, so any
# unseen combination can be predicted; two kinds are down-weighted:
#   * Edge-Loc with Edge-Ring (never seen together in the labelled wafers, hard to tell apart by definition)
#   * the four triples that do occur in the labelled data (the kickoff slides say test triples are unseen ones)
RARE = 0.3
MAX_DIM = 52  # no recovered source or background is larger
MIN_AREA, MIN_EXCL = 15, 0.5  # every labelled multi-type wafer that decomposes exactly satisfies both
SEEN_TRIPLES = (("Center", "Donut", "Scratch"), ("Edge-Loc", "Loc", "Scratch"), ("Center", "Edge-Ring", "Scratch"),
                ("Donut", "Edge-Ring", "Scratch"))


def valid_sets(kmax=3):
    """Every admissible defect set as tuples of type indices: the empty set, 8 singles, pairs, triples."""
    out = [()]
    for k in range(1, kmax + 1):
        pool = TYPES if k == 1 else [t for t in TYPES if t not in SOLO]
        for c in itertools.combinations(pool, k):
            out.append(tuple(sorted(TYPES.index(t) for t in c)))
    return out


SETS = valid_sets()
SET_ID = {s: i for i, s in enumerate(SETS)}


def set_weight(s):
    names = {TYPES[i] for i in s}
    w = RARE if {"Edge-Loc", "Edge-Ring"} <= names else 1.0
    return w * (RARE if any(names == set(t) for t in SEEN_TRIPLES) else 1.0)


class Pool:
    """Pre-computed 40x40 normals and native-filtered defect patterns."""

    def __init__(self, wm, split=None, part="train", bg_stats=None, max_normals=60000, seed=0):
        z = np.load(wm, allow_pickle=True)
        grids, label = z["grids"], z["label"]
        idx = np.load(split)[part] if split else np.arange(len(label))
        idx = idx[[max(grids[i].shape) <= MAX_DIM for i in idx]]
        rng = np.random.default_rng(seed)
        n = idx[label[idx] == "none"]
        if len(n) > max_normals:
            n = np.sort(rng.choice(n, max_normals, replace=False))
        self.normals = np.stack([resize40(grids[i]) for i in n]).astype(np.int8)
        self.native = {t: [native_pattern(grids[i], t) for i in idx[label[idx] == t]] for t in TYPES}
        self.defects = {t: np.stack([resize40(m) for m in v]) for t, v in self.native.items()}
        self.w = None
        if bg_stats:
            with open(bg_stats) as f:
                st = json.load(f)
            on = (self.normals > 0).sum((1, 2))
            ff = (self.normals == 2).sum((1, 2)) / np.maximum(on, 1)
            b = np.digitize(ff, st["ff_edges"])
            pon = {int(k): v for k, v in st["on_hist"].items()}
            con = {int(k): int(v) for k, v in zip(*np.unique(on, return_counts=True))}
            cb = np.bincount(b, minlength=len(st["ff_hist"]))
            w = np.array([(pon.get(int(o), 0) + 1e-4) / con[int(o)] * (st["ff_hist"][k] + 1e-3) / max(cb[k], 1)
                          for o, k in zip(on, b)])
            self.w = np.cumsum(w / w.sum())

    def normal(self, r):
        if self.w is None:
            return self.normals[int(r.integers(len(self.normals)))]
        return self.normals[min(int(np.searchsorted(self.w, r.random())), len(self.normals) - 1)]


AUG_DEFAULT = {"scale": 0.06, "shift": 0.02, "drop": 0.08, "elastic": 0.0, "morph": 0.0}


def augment_native(m, r, p=None):
    """New plausible pattern from a real one: any-angle rotation (wafers are round, defect angle is arbitrary), mild
    scaling and shift in wafer-normalised coordinates, sampled on the source's own die grid (keeps die texture),
    plus a few random die losses. Optional (p['elastic'] > 0): a smooth random deformation field, and
    (p['morph'] > 0): with that probability, grow or shrink the pattern by one die, so the network cannot memorise
    the exact outline of each source pattern."""
    p = {**AUG_DEFAULT, **(p or {})}
    h, w = m.shape
    y, x = np.mgrid[0:h, 0:w]
    y, x = (y + 0.5) / h * 2 - 1, (x + 0.5) / w * 2 - 1
    a, sc = r.uniform(0, 2 * np.pi), np.exp(r.normal(0, p["scale"]))
    dy, dx = r.normal(0, p["shift"], 2)
    c, s = np.cos(a) / sc, np.sin(a) / sc
    yy, xx = c * y - s * x + dy, s * y + c * x + dx
    if p["elastic"] > 0:  # low-frequency displacement: 4x4 random offsets, bilinear upsampling
        from scipy.ndimage import zoom
        for arr in (yy, xx):
            arr += zoom(r.normal(0, p["elastic"], (4, 4)), (h / 4, w / 4), order=1)[:h, :w]
    i, j = np.floor((yy + 1) * h / 2).astype(int), np.floor((xx + 1) * w / 2).astype(int)
    ok = (i >= 0) & (i < h) & (j >= 0) & (j < w)
    o = np.zeros_like(m)
    o[ok] = m[i[ok], j[ok]]
    if p["morph"] > 0 and r.random() < p["morph"]:
        from scipy.ndimage import binary_dilation, binary_erosion
        g = binary_dilation(o) if r.random() < 0.5 else binary_erosion(o)
        if g.sum() >= 8:
            o = g
    if r.random() < 0.5:
        o &= r.random(m.shape) >= r.uniform(0, p["drop"])
    return o


class Generator:
    def __init__(self, pool, count_probs=(0.08, 0.22, 0.22, 0.48), seed=0, aug=0.0, aug_params=None):
        self.pool, self.r, self.aug, self.ap = pool, np.random.default_rng(seed), aug, aug_params
        self.cp = np.cumsum(np.asarray(count_probs) / np.sum(count_probs))
        self.by_k = {k: [s for s in SETS if len(s) == k] for k in range(4)}
        self.wk = {k: np.cumsum([set_weight(s) for s in v]) / sum(set_weight(s) for s in v) for k, v in self.by_k.items()}

    def sample(self, types=None):
        r, P = self.r, self.pool
        while True:
            bg = apply_grid(P.normal(r), D4[r.integers(8)])
            on, fail = bg > 0, bg == 2
            if types is None:
                k = min(int(np.searchsorted(self.cp, r.random())), 3)
                s = self.by_k[k][min(int(np.searchsorted(self.wk[k], r.random())), len(self.by_k[k]) - 1)]
            else:
                s = tuple(sorted(types))
            masks = {}
            for i in s:
                t = TYPES[i]
                D = P.defects[t]
                j = r.integers(len(D))
                pat = D[j]
                if self.aug and r.random() < self.aug:
                    nat = augment_native(P.native[t][j], r, self.ap)
                    pat = resize40(nat if t in SOLO else filter_cc(nat, 4, 0.1))
                m = place(apply_grid(pat, D4[r.integers(8)]), t, on)
                if m.sum() < MIN_AREA:
                    break
                masks[t] = m
            if len(masks) < len(s) or not self.visible(masks):  # too small / hidden by the others: draw again
                continue
            for m in masks.values():
                fail = fail | m
            grid = np.where(on, np.where(fail, 2, 1), 0).astype(np.int8)
            lab = labels(on, fail, masks)
            M = np.zeros((len(TYPES), 40, 40), bool)
            for t, m in masks.items():
                M[TYPES.index(t)] = m
            lab["set"] = SET_ID[s]
            return grid, M, lab

    @staticmethod
    def visible(masks):
        """every type keeps at least MIN_EXCL of its dies not shared with another type"""
        if len(masks) < 2:
            return True
        c = np.sum(list(masks.values()), 0)
        return all((m & (c == 1)).sum() >= MIN_EXCL * m.sum() for m in masks.values())

    def batch(self, n):
        G = [self.sample() for _ in range(n)]
        o = {"grid": torch.from_numpy(np.stack([g[0] for g in G])),
             "masks": torch.from_numpy(np.stack([g[1] for g in G]))}
        for k in ("area", "edge_t", "present"):
            o[k] = torch.from_numpy(np.stack([g[2][k] for g in G]).astype(np.float32))
        for k in ("set", "count", "edge", "share_bin", "largest"):
            o[k] = torch.tensor([g[2][k] for g in G])
        return o


class Stream(IterableDataset):
    """Infinite batches; worker w of run `seed` always produces the same sequence."""

    def __init__(self, cfg, seed, start=0):
        self.cfg, self.seed, self.start = cfg, seed, start
        # shared_pool: build the read-only WM-811K pool once in the parent; forked workers share its memory instead of
        # each building a copy (~700 MB each). The wafers produced are the same; only the RAM use changes.
        self.pool = None
        if cfg.get("shared_pool"):
            self.pool = Pool(cfg["wm811k"], cfg.get("split"), "train", cfg.get("bg_stats"), cfg.get("max_normals", 60000), seed)

    def __iter__(self):
        wi = get_worker_info()
        w = wi.id if wi else 0
        torch.set_num_threads(1)
        c = self.cfg
        pool = self.pool or Pool(c["wm811k"], c.get("split"), "train", c.get("bg_stats"), c.get("max_normals", 60000), self.seed)
        gen = Generator(pool, c.get("count_probs", (0.08, 0.22, 0.22, 0.48)), seed=[self.seed, w, self.start],
                        aug=c.get("aug", 0.0), aug_params=c.get("aug_params"))
        while True:
            yield gen.batch(c["batch_size"])
