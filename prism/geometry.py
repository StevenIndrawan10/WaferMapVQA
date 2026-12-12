"""Dihedral (D4) transforms of die grids and the matching transforms of answers.

A view is t = (k, f): rotate k*90 deg counter-clockwise (np.rot90), then mirror left-right if f.
Image top is North, right is East. Directions are expressed as vectors (dx, dy_up).
Rotating/flipping the map changes direction words in a known way (answer equivariance);
defect types and causes are invariant.
"""
import math
import re

import numpy as np

from .constants import DIRS8, DIR_ANGLE, ORIS, ORI_ANGLE

D4 = [(k, f) for f in (0, 1) for k in range(4)]
IDENTITY = (0, 0)


def apply_grid(g: np.ndarray, t) -> np.ndarray:
    k, f = t
    g = np.rot90(g, k, axes=(-2, -1))
    if f:
        g = np.flip(g, axis=-1)
    return np.ascontiguousarray(g)


def invert_grid(g: np.ndarray, t) -> np.ndarray:
    k, f = t
    if f:
        g = np.flip(g, axis=-1)
    g = np.rot90(g, -k, axes=(-2, -1))
    return np.ascontiguousarray(g)


def apply_torch(x, t):
    """Same as apply_grid for a torch tensor [..., H, W]."""
    import torch
    k, f = t
    x = torch.rot90(x, k, dims=(-2, -1))
    if f:
        x = torch.flip(x, dims=(-1,))
    return x


def invert_torch(x, t):
    import torch
    k, f = t
    if f:
        x = torch.flip(x, dims=(-1,))
    return torch.rot90(x, -k, dims=(-2, -1))


def apply_vec(dx: float, dy: float, t):
    k, f = t
    for _ in range(k % 4):
        dx, dy = -dy, dx  # 90 deg CCW
    if f:
        dx = -dx
    return dx, dy


def angle_to_dir(deg: float) -> str:
    idx = int(round((90.0 - deg) / 45.0)) % 8
    return DIRS8[idx]


def map_dir(d: str, t) -> str:
    a = math.radians(DIR_ANGLE[d])
    dx, dy = apply_vec(math.cos(a), math.sin(a), t)
    return angle_to_dir(math.degrees(math.atan2(dy, dx)))


def map_ori(o: str, t) -> str:
    if o not in ORI_ANGLE:
        return o
    a = math.radians(ORI_ANGLE[o])
    dx, dy = apply_vec(math.cos(a), math.sin(a), t)
    ang = math.degrees(math.atan2(dy, dx)) % 180.0
    best = min(ORIS, key=lambda s: min(abs(ang - ORI_ANGLE[s]), 180 - abs(ang - ORI_ANGLE[s])))
    return best


def inverse(t):
    """Inverse view of t."""
    k, f = t
    if f:
        return (k, 1)  # a reflection composed this way is its own inverse
    return ((-k) % 4, 0)


_ORI_RE = re.compile(r"\b(NE-SW|NW-SE|E-W|N-S|SW-NE|SE-NW|W-E|S-N)\b")
_DIR_RE = re.compile(r"(?<![A-Za-z-])(NE|NW|SE|SW|N|E|S|W)(?![A-Za-z-])")
_ORI_CANON = {"SW-NE": "NE-SW", "SE-NW": "NW-SE", "W-E": "E-W", "S-N": "N-S"}


def map_text(text: str, t) -> str:
    """Rewrite every compass token inside an answer string for view t."""
    if t == IDENTITY or not text:
        return text
    holders = {}

    def _ori(m):
        key = f"\x00{len(holders)}\x00"
        holders[key] = map_ori(_ORI_CANON.get(m.group(1), m.group(1)), t)
        return key

    out = _ORI_RE.sub(_ori, text)
    out = _DIR_RE.sub(lambda m: map_dir(m.group(1), t), out)
    for k, v in holders.items():
        out = out.replace(k, v)
    return out


# ---------------------------------------------------------------------------------------------
# wafer frame / polar coordinates
# ---------------------------------------------------------------------------------------------

def wafer_frame(on: np.ndarray, radius_mode: str = "area"):
    ys, xs = np.nonzero(on)
    if len(ys) == 0:
        h, w = on.shape
        return (h - 1) / 2.0, (w - 1) / 2.0, max(h, w) / 2.0
    cy, cx = ys.mean(), xs.mean()
    if radius_mode == "area":
        R = math.sqrt(len(ys) / math.pi)
    elif radius_mode == "max":
        R = float(np.sqrt((ys - cy) ** 2 + (xs - cx) ** 2).max()) + 0.5
    else:  # bbox
        R = ((ys.max() - ys.min() + 1) + (xs.max() - xs.min() + 1)) / 4.0
    return float(cy), float(cx), float(max(R, 1e-6))


def polar_maps(shape, frame):
    cy, cx, R = frame
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    dx = xx - cx
    dy = cy - yy
    r = np.sqrt(dx * dx + dy * dy) / R
    theta = np.arctan2(dy, dx)
    return r, theta, dx / R, dy / R
