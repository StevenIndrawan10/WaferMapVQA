"""Question definitions (kickoff slide 5) and the defect-extraction rule of the generator.

All constants here were recovered from the training data (scripts/comp_reverse_engineer.py):
  * maps are WM-811K wafers resized to 40x40 with centre-sampled nearest neighbour, then a random
    rotation / flip (49/50 train normals match a WM-811K 'none' wafer exactly);
  * a defect type is a real WM-811K defect wafer of that class, resized + transformed the same way,
    whose failing dies are denoised (8-connected clusters >= CC_MIN dies; Near-full and Random keep
    all failing dies) and OR-ed onto the normal wafer;
  * Q3 judges each type by its largest 8-connected region: rings / very large regions by the median
    distance of their dies, other regions by their centre; edge zone = beyond 0.75 R, R = sqrt(area/pi).
"""
import numpy as np
from scipy import ndimage

from ..constants import TYPES

S8 = ndimage.generate_binary_structure(2, 2)

CC_MIN = 8
KEEP_ALL = ("Near-full", "Random")
RING_TYPES = ("Donut", "Edge-Ring")
LARGE_FRAC = 0.3
EDGE_R = 0.75

SHARE_BINS = [0.38, 0.49, 0.64]          # Q4 option boundaries
SHARE_TEXT = ["Less than 38%", "38% to less than 49%", "49% to less than 64%", "64% or more"]
EDGE_TEXT = ["0", "1", "2 or more"]
COUNT_TEXT = ["0", "1", "2", "3"]
NONE_Q2 = "None of these three patterns"
NONE_Q5 = "None of these apply: this wafer has no defect pattern"


def resize40(a: np.ndarray, n: int = 40) -> np.ndarray:
    h, w = a.shape
    ys = np.minimum((np.arange(n) + 0.5) * h / n, h - 1).astype(int)
    xs = np.minimum((np.arange(n) + 0.5) * w / n, w - 1).astype(int)
    return a[ys[:, None], xs[None, :]]


def extract_pattern(fail40: np.ndarray, cls: str, cc_min: int = CC_MIN) -> np.ndarray:
    """Defect dies of a (resized) defect wafer."""
    if cls in KEEP_ALL:
        return fail40.copy()
    lab, n = ndimage.label(fail40, structure=S8)
    if not n:
        return fail40.copy()
    sz = ndimage.sum(fail40, lab, index=np.arange(1, n + 1))
    return np.isin(lab, np.nonzero(sz >= cc_min)[0] + 1)


def wafer_center_radius(on):
    ys, xs = np.nonzero(on)
    return ys.mean(), xs.mean(), np.sqrt(on.sum() / np.pi)


def in_edge_zone(mask: np.ndarray, on: np.ndarray, cls: str) -> bool:
    if mask.sum() == 0:
        return False
    cy, cx, R = wafer_center_radius(on)
    lab, n = ndimage.label(mask, structure=S8)
    sz = np.bincount(lab.ravel())[1:]
    reg = lab == (np.argmax(sz) + 1)
    yy, xx = np.nonzero(reg)
    if cls in RING_TYPES or reg.sum() >= LARGE_FRAC * on.sum():
        v = np.median(np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)) / R
    else:
        v = np.hypot(yy.mean() - cy, xx.mean() - cx) / R
    return bool(v > EDGE_R)


def answers_from_latent(grid: np.ndarray, masks: dict) -> dict:
    """grid 40x40 (0 off / 1 pass / 2 fail), masks {type: bool mask of its dies} -> latent answers."""
    on, fail = grid > 0, grid == 2
    types = [t for t, m in masks.items() if (m & fail).any()]
    n_fail = max(int(fail.sum()), 1)
    counts = {t: int((masks[t] & fail).sum()) for t in types}
    largest = max(counts, key=counts.get) if counts else None
    share = counts[largest] / n_fail if largest else 0.0
    edge = sum(in_edge_zone(masks[t] & fail, on, t) for t in types)
    return {
        "types": sorted(types),
        "count": len(types),
        "edge": min(edge, 2),
        "share": share,
        "share_bin": int(np.searchsorted(SHARE_BINS, share, side="right")),
        "largest": largest,
    }


def type_vector(types):
    v = np.zeros(len(TYPES), np.float32)
    for t in types:
        v[TYPES.index(t)] = 1
    return v


# ----------------------------------------------------------------------------------------------
# Q5: cause reference sheet
# ----------------------------------------------------------------------------------------------

def load_cause_sheet(path):
    import csv
    sheet = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sheet.setdefault(r["pattern"], set()).add(r["possible_cause"].strip())
    return sheet


def q5_answer_given_largest(options: dict, largest, sheet) -> list:
    """Letters that are correct if `largest` is the largest type (None = no defect)."""
    if largest is None:
        return [L for L, t in options.items() if t.strip().startswith("None of these apply")]
    ok = sheet.get(largest, set())
    return [L for L, t in options.items()
            if not t.strip().startswith("None of these apply") and t.strip() not in ok]
