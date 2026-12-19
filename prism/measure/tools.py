"""Deterministic measurement tools: Q4 facts are *computed* from the die grid, not guessed.

Every threshold lives in `ToolParams`; `calibrate.py` fits them to the training answers so the
tools reproduce the dataset's own definitions (cluster counts, die counts, polar profile, ...).
Splitting the work into `extract_clusters` (slow, depends on clustering params) and
`label_cluster` (fast, depends on decision thresholds) makes calibration cheap.
"""
import math
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np
from scipy import ndimage

from ..constants import (DIRS8, ORIS, fail_bin, n_major_label, sector_bin)
from ..geometry import angle_to_dir, polar_maps, wafer_frame

_K8 = np.ones((3, 3), dtype=np.int32)
_K8[1, 1] = 0
_S4 = ndimage.generate_binary_structure(2, 1)
_S8 = ndimage.generate_binary_structure(2, 2)


@dataclass
class ToolParams:
    # wafer frame / polar profile
    radius_mode: str = "area"          # area | max | bbox
    n_sectors: int = 16
    sector_offset: float = 0.0         # in units of one sector
    edge_lo: float = 0.85              # edge band = r >= edge_lo
    dom_thr: float = 0.5               # sector dominated if fail fraction > dom_thr
    min_sector_dies: int = 1
    inner_width: float = 0.2
    inner_step: float = 0.05
    inner_lo: float = 0.0
    inner_hi: float = 0.85             # upper end of the best inner band must be <= inner_hi
    # clustering
    cluster_mode: str = "cc"           # cc (neighbour-filter + connected components) | dbscan
    nb_k: int = 3                      # keep fail die if >= nb_k of its 8 neighbours fail
    nb_iters: int = 1
    connectivity: int = 8
    close_iters: int = 0
    dbscan_eps: float = 1.5
    dbscan_min: int = 4
    count_mode: str = "kept"           # kept | fail_in_hull (fail dies inside the closed component)
    min_major_dies: int = 20
    min_major_frac: float = 0.0
    # cluster labels
    centered_thr: float = 0.15         # centroid offset (norm. radius) below which -> centered
    allaround_cov: float = 0.75        # fraction of sectors touched -> "all around"
    zone_stat: str = "mean"            # mean | median | centroid
    zone_t: tuple = (0.2, 0.45, 0.75)  # center | inner | middle | edge
    ext_frac: float = 0.35             # extensive if cluster covers this fraction of the wafer
    ann_cov: float = 0.8               # annular if sector coverage >= ann_cov
    ann_conc: float = 0.35             # ... and angular concentration below this
    arc_cov: float = 0.25              # arc if coverage >= arc_cov and mean r >= arc_r
    arc_r: float = 0.6
    arc_thick: float = 0.3             # ... and radial thickness <= arc_thick
    elong_ratio: float = 3.0           # elongated if sqrt(l1/l2) >= elong_ratio
    # background noise
    noise_mode: str = "outside_major"  # outside_major | outside_all | isolated
    noise_t: tuple = (0.01, 0.05)      # none < t0 <= light < t1 <= heavy

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        d = dict(d or {})
        for k in ("zone_t", "noise_t"):
            if k in d and isinstance(d[k], list):
                d[k] = tuple(d[k])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class Cluster:
    n: int
    frac: float
    mean_r: float
    median_r: float
    r_lo: float
    r_hi: float
    cent_r: float
    cent_angle: float     # degrees, E=0, N=90
    coverage: float       # fraction of sectors touched
    conc: float           # mean resultant length of die angles (0 = spread around, 1 = one direction)
    elong: float
    axis_angle: float     # principal axis angle in [0, 180)
    thickness: float
    fill: float
    mask: Optional[np.ndarray] = field(default=None, repr=False)
    shape: str = ""
    zone: str = ""
    where: str = ""
    ori: str = "-"

    def feature_vector(self):
        return [self.n, self.frac, self.mean_r, self.median_r, self.r_lo, self.r_hi, self.cent_r,
                self.coverage, self.conc, self.elong, self.thickness, self.fill,
                math.sin(math.radians(2 * self.axis_angle)), math.cos(math.radians(2 * self.axis_angle))]


CLUSTER_FEATURES = ["n", "frac", "mean_r", "median_r", "r_lo", "r_hi", "cent_r", "coverage", "conc",
                    "elong", "thickness", "fill", "axis_sin2", "axis_cos2"]


# ---------------------------------------------------------------------------------------------

class WaferGeom:
    """Per-map cached geometry."""

    def __init__(self, grid: np.ndarray, P: ToolParams):
        self.grid = grid
        self.on = grid > 0
        self.fail = grid == 2
        self.N = int(self.on.sum())
        self.frame = wafer_frame(self.on, P.radius_mode)
        self.r, self.theta, self.x, self.y = polar_maps(grid.shape, self.frame)
        ang = (np.degrees(self.theta) - 90.0) % 360.0  # 0 at North, growing counter-clockwise
        self.sector = (np.floor(ang / (360.0 / P.n_sectors) + P.sector_offset) % P.n_sectors).astype(np.int32)


def polar_profile(geom: WaferGeom, P: ToolParams) -> Dict:
    on, fail, r, sec = geom.on, geom.fail, geom.r, geom.sector

    def dominated(band):
        m = on & band
        tot = np.bincount(sec[m], minlength=P.n_sectors)
        bad = np.bincount(sec[m & fail], minlength=P.n_sectors)
        ok = tot >= P.min_sector_dies
        return int(((bad > P.dom_thr * tot) & ok).sum())

    edge = dominated(r >= P.edge_lo)
    best, best_band = -1, (0.0, 0.0)
    lo = P.inner_lo
    while lo + P.inner_width <= P.inner_hi + 1e-6:
        hi = lo + P.inner_width
        c = dominated((r >= lo) & (r < hi))
        if c > best:
            best, best_band = c, (round(lo, 2), round(hi, 2))
        lo += P.inner_step
    return {"edge_count": edge, "inner_count": max(best, 0), "inner_band": best_band}


def _denoise(fail, on, P: ToolParams):
    keep = fail.copy()
    for _ in range(max(P.nb_iters, 1)):
        nb = ndimage.convolve(keep.astype(np.int32), _K8, mode="constant")
        keep = keep & (nb >= P.nb_k)
    return keep


def _components(geom: WaferGeom, P: ToolParams):
    fail, on = geom.fail, geom.on
    if P.cluster_mode == "dbscan":
        from sklearn.cluster import DBSCAN
        ys, xs = np.nonzero(fail)
        lab = np.zeros(fail.shape, dtype=np.int32)
        if len(ys) == 0:
            return lab, 0, fail & False
        db = DBSCAN(eps=P.dbscan_eps, min_samples=P.dbscan_min).fit(np.stack([ys, xs], 1))
        lab[ys, xs] = db.labels_ + 1  # noise (-1) -> 0
        return lab, int(lab.max()), lab > 0
    keep = _denoise(fail, on, P)
    region = keep
    if P.close_iters > 0:
        region = ndimage.binary_closing(keep, structure=_S8, iterations=P.close_iters) & on
    lab, n = ndimage.label(region, structure=_S8 if P.connectivity == 8 else _S4)
    return lab, n, keep


def _cluster_stats(mask, geom: WaferGeom, P: ToolParams) -> Cluster:
    n = int(mask.sum())
    r = geom.r[mask]
    xs, ys = geom.x[mask], geom.y[mask]
    cx, cy = float(xs.mean()), float(ys.mean())
    th = geom.theta[mask]
    conc = float(np.hypot(np.cos(th).mean(), np.sin(th).mean()))
    sec = geom.sector[mask]
    coverage = len(np.unique(sec)) / P.n_sectors
    if n >= 3:
        cov = np.cov(np.stack([xs, ys]))
        w, v = np.linalg.eigh(cov)
        l2, l1 = max(w[0], 1e-6), max(w[1], 1e-6)
        elong = math.sqrt(l1 / l2)
        axis = math.degrees(math.atan2(v[1, 1], v[0, 1])) % 180.0
    else:
        elong, axis = 1.0, 0.0
    yy, xx = np.nonzero(mask)
    bbox = (yy.max() - yy.min() + 1) * (xx.max() - xx.min() + 1)
    return Cluster(n=n, frac=n / max(geom.N, 1), mean_r=float(r.mean()), median_r=float(np.median(r)),
                   r_lo=float(np.percentile(r, 5)), r_hi=float(np.percentile(r, 95)),
                   cent_r=float(math.hypot(cx, cy)), cent_angle=float(math.degrees(math.atan2(cy, cx))),
                   coverage=coverage, conc=conc, elong=elong, axis_angle=axis,
                   thickness=float(np.percentile(r, 90) - np.percentile(r, 10)), fill=n / max(bbox, 1), mask=mask)


def extract_clusters(geom: WaferGeom, P: ToolParams, keep_masks=True) -> Dict:
    lab, n, keep = _components(geom, P)
    clusters = []
    if n:
        sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
        thr = max(P.min_major_dies, P.min_major_frac * geom.N)
        for i in np.argsort(-sizes):
            comp = lab == (i + 1)
            dies = comp & geom.fail if P.count_mode == "fail_in_hull" else comp & keep
            cnt = int(dies.sum())
            if cnt < thr:
                continue
            clusters.append(_cluster_stats(dies, geom, P))
    clusters.sort(key=lambda c: -c.n)
    in_major = np.zeros_like(geom.fail)
    for c in clusters:
        in_major |= c.mask
    if P.noise_mode == "outside_all":
        scattered = geom.fail & ~(lab > 0)
    elif P.noise_mode == "isolated":
        scattered = geom.fail & ~keep
    else:
        scattered = geom.fail & ~in_major
    if not keep_masks:
        for c in clusters:
            c.mask = None
    noise_frac = float(scattered.sum()) / max(geom.N, 1)
    return {"clusters": clusters, "noise_frac": noise_frac, "n_components": int(n)}


def label_cluster(c: Cluster, P: ToolParams) -> Cluster:
    stat = {"mean": c.mean_r, "median": c.median_r, "centroid": c.cent_r}[P.zone_stat]
    t0, t1, t2 = P.zone_t
    c.zone = "center" if stat < t0 else "inner" if stat < t1 else "middle" if stat < t2 else "edge"
    if c.frac >= P.ext_frac:
        c.shape = "extensive"
    elif c.coverage >= P.ann_cov and c.conc <= P.ann_conc:
        c.shape = "annular"
    elif c.coverage >= P.arc_cov and c.mean_r >= P.arc_r and c.thickness <= P.arc_thick and c.elong < P.elong_ratio * 2:
        c.shape = "arc"
    elif c.elong >= P.elong_ratio:
        c.shape = "elongated"
    else:
        c.shape = "compact"
    if c.cent_r < P.centered_thr:
        c.where = "centered"
    elif c.coverage >= P.allaround_cov:
        c.where = "all around"
    else:
        c.where = f"{angle_to_dir(c.cent_angle)} side"
    if c.shape == "elongated":
        a = c.axis_angle
        c.ori = min(ORIS, key=lambda o: min(abs(a - _ORI_DEG[o]), 180 - abs(a - _ORI_DEG[o])))
    else:
        c.ori = "-"
    return c


_ORI_DEG = {"E-W": 0.0, "NE-SW": 45.0, "N-S": 90.0, "NW-SE": 135.0}


def noise_label(frac: float, P: ToolParams) -> str:
    return "none" if frac < P.noise_t[0] else "light" if frac < P.noise_t[1] else "heavy"


def compute_facts(grid: np.ndarray, P: ToolParams = None, keep_masks=False) -> Dict:
    """All Q4 facts (raw numbers + binned field values) plus an evidence card."""
    P = P or ToolParams()
    geom = WaferGeom(grid, P)
    pct = 100.0 * geom.fail.sum() / max(geom.N, 1)
    pol = polar_profile(geom, P)
    cl = extract_clusters(geom, P, keep_masks=True)
    clusters = [label_cluster(c, P) for c in cl["clusters"]]
    f = {
        "N": geom.N,
        "fail_pct": float(pct),
        "n_fail": int(geom.fail.sum()),
        "fail_bin": fail_bin(pct),
        "n_major_raw": len(clusters),
        "n_major": n_major_label(len(clusters)),
        "edge_count": pol["edge_count"],
        "inner_count": pol["inner_count"],
        "inner_band": pol["inner_band"],
        "edge_ring": sector_bin(pol["edge_count"]),
        "inner_ring": sector_bin(pol["inner_count"]),
        "noise_frac": cl["noise_frac"],
        "noise": noise_label(cl["noise_frac"], P),
        "clusters": clusters if keep_masks else [_strip(c) for c in clusters],
    }
    c1 = clusters[0] if clusters else None
    f["c1_shape"] = c1.shape if c1 else None
    f["c1_zone"] = c1.zone if c1 else None
    f["c1_where"] = c1.where if c1 else None
    f["c1_ori"] = c1.ori if c1 else None
    return f


def _strip(c: Cluster) -> Cluster:
    c.mask = None
    return c


def evidence_card(facts: Dict, perception: Optional[Dict] = None, max_clusters: int = 3) -> Dict:
    """Compact JSON evidence card given to the reasoner (VLM) and used for consistency rewards."""
    card = {
        "dies": facts["N"],
        "fail_pct": round(facts["fail_pct"], 1),
        "major_clusters": facts["n_major_raw"],
        "clusters": [
            {"shape": c.shape, "dies": c.n, "zone": c.zone, "where": c.where,
             "orientation": c.ori, "radius": [round(c.r_lo, 2), round(c.r_hi, 2)]}
            for c in facts["clusters"][:max_clusters]
        ],
        "edge_sectors_dominated": facts["edge_count"],
        "inner_sectors_dominated": facts["inner_count"],
        "background_noise_pct": round(100 * facts["noise_frac"], 1),
    }
    if perception:
        card["type_probs"] = {k: round(float(v), 3) for k, v in perception.get("type_probs", {}).items()}
        if "type_area" in perception:
            card["type_area_dies"] = {k: int(v) for k, v in perception["type_area"].items() if v > 0}
        if "type_where" in perception:
            card["type_where"] = perception["type_where"]
    return card


# ---------------------------------------------------------------------------------------------
# multi-scale feature vector for the learned per-field heads (GBDT)
# ---------------------------------------------------------------------------------------------

def map_features(grid: np.ndarray, P: ToolParams) -> np.ndarray:
    """Rotation-invariant hand-crafted features at several scales (used by learned Q4 heads)."""
    geom = WaferGeom(grid, P)
    feats = [geom.N, 100.0 * geom.fail.sum() / max(geom.N, 1)]
    for k in (2, 3, 4, 5):
        Q = ToolParams(**{**P.to_dict(), "nb_k": k})
        cl = extract_clusters(geom, Q, keep_masks=False)
        sizes = sorted([c.n for c in cl["clusters"]], reverse=True) + [0, 0, 0]
        feats += [len(cl["clusters"]), cl["noise_frac"], cl["n_components"]] + sizes[:3]
    for thr in (0.3, 0.5, 0.7):
        for lo in (0.75, 0.85, 0.9):
            Q = ToolParams(**{**P.to_dict(), "dom_thr": thr, "edge_lo": lo})
            pp = polar_profile(geom, Q)
            feats += [pp["edge_count"], pp["inner_count"]]
    # radial fail profile (10 rings)
    for lo in np.linspace(0, 1, 10, endpoint=False):
        band = geom.on & (geom.r >= lo) & (geom.r < lo + 0.1)
        feats.append(float(geom.fail[band].mean()) if band.any() else 0.0)
    P0 = P
    cl = extract_clusters(geom, P0, keep_masks=True)
    cs = [label_cluster(c, P0) for c in cl["clusters"]]
    for i in range(3):
        feats += cs[i].feature_vector() if i < len(cs) else [0.0] * len(CLUSTER_FEATURES)
    return np.asarray(feats, dtype=np.float32)
