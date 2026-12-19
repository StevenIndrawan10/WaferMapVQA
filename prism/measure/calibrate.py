"""Fit ToolParams to the training Q4 answers ("tool calibration").

The dataset generator computed Q4 with some fixed algorithm we do not know exactly. The training
answers expose its *raw numbers* (die counts per cluster, sector counts, noise %), which is far more
signal than the binned fields. We recover the definitions by coordinate-descent search over a
discrete parameter space, in three cheap stages:
  P (polar)  : radius mode, sector offset, edge band, dominance threshold, inner band grid
  C (cluster): denoise rule, connectivity, closing, count mode, major-cluster size, noise mode
  L (labels) : zone / shape / where / orientation / noise thresholds on cached cluster features
Only the training split is used to fit; the validation split reports agreement.
"""
import itertools
import json
import math
import random
from typing import Dict, List

import numpy as np

from ..constants import n_major_label
from .tools import (ToolParams, WaferGeom, _cluster_stats, _components, label_cluster, noise_label,
                    polar_profile)

POLAR_GRID = {
    "radius_mode": ["area", "max", "bbox"],
    "sector_offset": [0.0, 0.5],
    "edge_lo": [0.75, 0.8, 0.82, 0.85, 0.88, 0.9],
    "dom_thr": [0.4, 0.5, 0.6],
    "min_sector_dies": [1, 2, 3],
    "inner_width": [0.1, 0.15, 0.2, 0.25, 0.3],
    "inner_step": [0.05, 0.1],
    "inner_lo": [0.0, 0.05, 0.1, 0.15],
    "inner_hi": [0.7, 0.75, 0.8, 0.85],
}
CLUSTER_STRUCT = {
    "nb_k": [1, 2, 3, 4, 5],
    "nb_iters": [1, 2],
    "connectivity": [4, 8],
    "close_iters": [0, 1],
    "count_mode": ["kept", "fail_in_hull"],
}
MIN_MAJOR = [3, 5, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80]
NOISE_MODES = ["outside_major", "outside_all", "isolated"]


def _coord_descent(score_fn, P: ToolParams, grid: Dict, sweeps=3, verbose=True, tag=""):
    best = score_fn(P)
    for sw in range(sweeps):
        improved = False
        for name, values in grid.items():
            cur = getattr(P, name)
            for v in values:
                if v == cur:
                    continue
                Q = ToolParams.from_dict({**P.to_dict(), name: v})
                s = score_fn(Q)
                if s > best + 1e-9:
                    best, P, cur, improved = s, Q, v, True
        if verbose:
            print(f"  [{tag}] sweep {sw + 1}: score={best:.4f}")
        if not improved:
            break
    return P, best


# ---------------------------------------------------------------------------------------------

class Calibrator:
    def __init__(self, items: List, seed: int = 0, max_items: int = 3000, verbose: bool = True):
        """items: list of (grid, parsed_q4) from the TRAINING split."""
        rnd = random.Random(seed)
        items = [it for it in items if it[1] is not None]
        if len(items) > max_items:
            items = rnd.sample(items, max_items)
        self.items = items
        self.verbose = verbose
        self._geom_cache = {}

    def _geoms(self, P):
        key = (P.radius_mode, P.sector_offset, P.n_sectors)
        if key not in self._geom_cache:
            self._geom_cache[key] = [WaferGeom(g, P) for g, _ in self.items]
        return self._geom_cache[key]

    # -- stage P ----------------------------------------------------------------------------
    def score_polar(self, P):
        geoms = self._geoms(P)
        hit, tot = 0.0, 0
        for geom, (_, gt) in zip(geoms, self.items):
            pp = polar_profile(geom, P)
            if gt["edge_count"] is not None:
                hit += pp["edge_count"] == gt["edge_count"]
                tot += 1
            if gt["inner_count"] is not None:
                hit += pp["inner_count"] == gt["inner_count"]
                tot += 1
            if gt.get("inner_band") is not None:
                hit += 0.5 * (tuple(round(x, 2) for x in pp["inner_band"]) == tuple(round(x, 2) for x in gt["inner_band"]))
                tot += 0.5
        return hit / max(tot, 1)

    # -- stage C ----------------------------------------------------------------------------
    def _struct_stats(self, P):
        """Per map: sorted kept-die counts of all components + noise ingredients."""
        out = []
        for geom in self._geoms(P):
            lab, n, keep = _components(geom, P)
            if n:
                dies = geom.fail if P.count_mode == "fail_in_hull" else keep
                cnt = np.bincount(lab[dies], minlength=n + 1)[1:]
                sizes = np.sort(cnt)[::-1]
            else:
                sizes = np.zeros(0, dtype=int)
            out.append({"sizes": sizes, "n_fail": int(geom.fail.sum()), "N": geom.N,
                        "in_comp": int((geom.fail & (lab > 0)).sum()), "kept": int(keep.sum())})
        return out

    def _score_struct(self, stats, thr_dies, noise_mode):
        hit, tot = 0.0, 0.0
        for st, (_, gt) in zip(stats, self.items):
            sizes = st["sizes"][st["sizes"] >= max(thr_dies, 1)]
            k = len(sizes)
            if gt["n_major_raw"] is not None:
                hit += n_major_label(k) == n_major_label(gt["n_major_raw"])
                tot += 1
            gsz = [c["dies"] for c in gt["clusters"][:3] if c.get("dies") is not None]
            for i, gd in enumerate(gsz):
                hit += 0.5 * (i < k and int(sizes[i]) == gd)
                tot += 0.5
            if gt.get("noise_pct") is not None:
                if noise_mode == "outside_major":
                    sc = st["n_fail"] - int(sizes.sum())
                elif noise_mode == "outside_all":
                    sc = st["n_fail"] - st["in_comp"]
                else:
                    sc = st["n_fail"] - st["kept"]
                pct = 100.0 * sc / max(st["N"], 1)
                hit += 0.5 * (abs(pct - gt["noise_pct"]) <= 0.15)
                tot += 0.5
        return hit / max(tot, 1)

    def fit_clusters(self, P):
        best = (-1, None)
        keys = list(CLUSTER_STRUCT)
        for combo in itertools.product(*[CLUSTER_STRUCT[k] for k in keys]):
            Q = ToolParams.from_dict({**P.to_dict(), **dict(zip(keys, combo)), "cluster_mode": "cc"})
            stats = self._struct_stats(Q)
            for thr in MIN_MAJOR:
                for nm in NOISE_MODES:
                    s = self._score_struct(stats, thr, nm)
                    if s > best[0]:
                        best = (s, ToolParams.from_dict({**Q.to_dict(), "min_major_dies": thr, "noise_mode": nm}))
        if self.verbose:
            print(f"  [cluster] best structural score={best[0]:.4f}  params="
                  f"{ {k: getattr(best[1], k) for k in keys + ['min_major_dies', 'noise_mode']} }")
        return best[1], best[0]

    # -- stage L ----------------------------------------------------------------------------
    def _c1_cache(self, P):
        rows = []
        for geom, (_, gt) in zip(self._geoms(P), self.items):
            lab, n, keep = _components(geom, P)
            c1 = None
            if n:
                dies_m = geom.fail if P.count_mode == "fail_in_hull" else keep
                cnt = np.bincount(lab[dies_m], minlength=n + 1)[1:]
                i = int(np.argmax(cnt))
                if cnt[i] >= P.min_major_dies:
                    c1 = _cluster_stats((lab == i + 1) & dies_m, geom, P)
            rows.append((c1, gt))
        return rows

    def fit_labels(self, P):
        rows = self._c1_cache(P)
        rows_c = [(c, g) for c, g in rows if c is not None and g["clusters"]]

        def acc(field, Q):
            h = t = 0
            for c, g in rows_c:
                gv = g["clusters"][0].get(field)
                if gv is None:
                    continue
                label_cluster(c, Q)
                h += getattr(c, field) == gv
                t += 1
            return h / max(t, 1)

        zone_grid = {"zone_stat": ["mean", "median", "centroid"],
                     "zone_t": [(a, b, c) for a in (0.1, 0.15, 0.2, 0.25, 0.3) for b in (0.35, 0.4, 0.45, 0.5, 0.55)
                                for c in (0.6, 0.65, 0.7, 0.75, 0.8, 0.85)]}
        P, s_zone = _coord_descent(lambda Q: acc("zone", Q), P, zone_grid, verbose=self.verbose, tag="zone")
        where_grid = {"centered_thr": [0.05, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3],
                      "allaround_cov": [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]}
        P, s_where = _coord_descent(lambda Q: acc("where", Q), P, where_grid, verbose=self.verbose, tag="where")
        shape_grid = {"ext_frac": [0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6],
                      "ann_cov": [0.6, 0.7, 0.75, 0.8, 0.875, 0.95, 1.0],
                      "ann_conc": [0.2, 0.3, 0.35, 0.45, 0.6],
                      "arc_cov": [0.15, 0.2, 0.25, 0.3, 0.4],
                      "arc_r": [0.4, 0.5, 0.6, 0.7, 0.8],
                      "arc_thick": [0.15, 0.2, 0.3, 0.4, 1.0],
                      "elong_ratio": [1.8, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]}
        P, s_shape = _coord_descent(lambda Q: acc("shape", Q), P, shape_grid, verbose=self.verbose, tag="shape")
        s_ori = acc("ori", P)
        # noise thresholds: scan on measured noise fraction
        geoms = self._geoms(P)
        from .tools import extract_clusters
        nz = []
        for geom, (_, gt) in zip(geoms, self.items):
            if gt["noise"] is None:
                continue
            nf = extract_clusters(geom, P, keep_masks=False)["noise_frac"]
            nz.append((nf, gt["noise"]))
        best = (-1, P.noise_t)
        cands = sorted(set(round(x, 4) for x, _ in nz)) or [0.01]
        qs = np.quantile([x for x, _ in nz], np.linspace(0, 1, 60)) if nz else [0.01, 0.05]
        cands = sorted(set(list(qs) + [0.005, 0.01, 0.02, 0.03, 0.05, 0.08]))
        for a in cands:
            for b in cands:
                if b <= a:
                    continue
                Q = ToolParams.from_dict({**P.to_dict(), "noise_t": (float(a), float(b))})
                s = np.mean([noise_label(x, Q) == y for x, y in nz]) if nz else 0
                if s > best[0]:
                    best = (s, (float(a), float(b)))
        P = ToolParams.from_dict({**P.to_dict(), "noise_t": best[1]})
        report = {"zone": s_zone, "where": s_where, "shape": s_shape, "ori": s_ori, "noise": best[0]}
        if self.verbose:
            print("  [labels] c1 accuracies on calibration set:", json.dumps({k: round(v, 4) for k, v in report.items()}))
        return P, report

    # -- full ------------------------------------------------------------------------------
    def fit(self, P: ToolParams = None):
        P = P or ToolParams()
        if self.verbose:
            print(f"[calibrate] {len(self.items)} training maps")
        P, sp = _coord_descent(self.score_polar, P, POLAR_GRID, verbose=self.verbose, tag="polar")
        P, sc = self.fit_clusters(P)
        P, rep = self.fit_labels(P)
        rep.update({"polar": sp, "cluster_struct": sc})
        return P, rep
