"""Turn the rendered wafer-map PNG back into the exact die grid.

Grid encoding: 0 = off-wafer, 1 = pass, 2 = fail.
  WM38 : 416x416 colour PNG of a 52x52 grid (8 px per die). black=off, light grey=pass, red=fail.
  WM811: greyscale PNG, 1 px = 1 die. black=off, grey=pass, white=fail.
The decoding is exact (no learning), so every downstream measurement works on the true die grid.
"""
import os
from functools import lru_cache

import numpy as np
from PIL import Image

OFF, PASS, FAIL = 0, 1, 2


def _load(path):
    if isinstance(path, np.ndarray):
        return path
    ext = os.path.splitext(str(path))[1].lower()
    if ext == ".npy":
        return np.load(path)
    return np.asarray(Image.open(path).convert("RGB"))


def _estimate_cells(size: int, hint: int):
    """Return the number of dies along one axis."""
    if hint and size % hint == 0:
        return hint
    if size <= 128:
        return size
    for cell in (8, 16, 4, 10, 6, 12, 5):
        if size % cell == 0:
            return size // cell
    return hint or size


def decode_color(img: np.ndarray, n_hint: int = 52) -> np.ndarray:
    """WM38-style colour map -> grid."""
    if img.ndim == 2:
        return decode_gray(img)
    h, w = img.shape[:2]
    nh, nw = _estimate_cells(h, n_hint), _estimate_cells(w, n_hint)
    ch, cw = h / nh, w / nw
    img = img.astype(np.float32)
    grid = np.zeros((nh, nw), dtype=np.int8)
    # sample the central half of each cell to avoid anti-aliased borders / grid lines
    ys = ((np.arange(nh) + 0.5) * ch).astype(int)
    xs = ((np.arange(nw) + 0.5) * cw).astype(int)
    r = max(int(ch * 0.25), 0)
    acc = np.zeros((nh, nw, 3), dtype=np.float32)
    cnt = 0
    for oy in range(-r, r + 1):
        for ox in range(-r, r + 1):
            yy = np.clip(ys + oy, 0, h - 1)
            xx = np.clip(xs + ox, 0, w - 1)
            acc += img[yy][:, xx]
            cnt += 1
    acc /= cnt
    R, G, B = acc[..., 0], acc[..., 1], acc[..., 2]
    bright = acc.mean(-1)
    red = R - np.maximum(G, B)
    grid[:] = PASS
    grid[bright < 50] = OFF
    grid[(red > 60) & (R > 100)] = FAIL
    return grid


def decode_gray(img: np.ndarray) -> np.ndarray:
    """WM811-style greyscale map (1 px per die) -> grid."""
    if img.ndim == 3:
        img = img[..., :3].mean(-1)
    v = img.astype(np.float32)
    levels = np.unique(np.round(v))
    grid = np.full(v.shape, PASS, dtype=np.int8)
    if len(levels) <= 3:
        # exact palette: lowest = off, highest = fail (if it is bright), middle = pass
        lo = levels[0]
        grid[np.round(v) == lo] = OFF if lo < 64 else PASS
        if levels[-1] > 192 and len(levels) >= 2:
            grid[np.round(v) == levels[-1]] = FAIL
        return grid
    grid[v < 64] = OFF
    grid[v > 192] = FAIL
    return grid


def decode(path, dataset: str = "auto", n_hint: int = 52) -> np.ndarray:
    img = _load(path)
    if img.ndim == 2 and img.max() <= 2:  # already a grid (e.g. .npy)
        return img.astype(np.int8)
    if dataset == "wm811":
        return decode_gray(img)
    if dataset == "wm38":
        return decode_color(img, n_hint)
    # auto: colour if channels differ noticeably
    if img.ndim == 3 and np.abs(img[..., 0].astype(int) - img[..., 1].astype(int)).max() > 40:
        return decode_color(img, n_hint)
    return decode_gray(img)


@lru_cache(maxsize=200000)
def decode_cached(path: str, dataset: str = "auto") -> np.ndarray:
    g = decode(path, dataset)
    g.setflags(write=False)
    return g


def render_wm38(grid: np.ndarray, cell: int = 8) -> np.ndarray:
    """Grid -> WM38-style RGB image (used for VLM input of synthetic / transformed maps)."""
    pal = np.array([[0, 0, 0], [200, 200, 200], [220, 30, 30]], dtype=np.uint8)
    img = pal[grid.astype(int)]
    return np.kron(img, np.ones((cell, cell, 1), dtype=np.uint8))


def render_wm811(grid: np.ndarray, scale: int = 1) -> np.ndarray:
    pal = np.array([0, 127, 255], dtype=np.uint8)
    img = pal[grid.astype(int)]
    if scale > 1:
        img = np.kron(img, np.ones((scale, scale), dtype=np.uint8))
    return np.stack([img] * 3, -1)
