"""Decode a wafer-map PNG into its die grid: 0 = off wafer, 1 = pass, 2 = fail."""

import numpy as np

OFF, PASS, FAIL = 0, 1, 2


def _estimate_cells(size: int, hint: int):
    if hint and size % hint == 0:
        return hint
    if size <= 128:
        return size
    for cell in (8, 16, 4, 10, 6, 12, 5):
        if size % cell == 0:
            return size // cell
    return hint or size


def decode_color(img: np.ndarray, n_hint: int = 52) -> np.ndarray:
    h, w = img.shape[:2]
    nh, nw = _estimate_cells(h, n_hint), _estimate_cells(w, n_hint)
    ch, cw = h / nh, w / nw
    img = img.astype(np.float32)
    grid = np.zeros((nh, nw), dtype=np.int8)
    # sample the central half of each cell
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
