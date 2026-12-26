"""The 8 rotations / flips (D4) of a grid. A view t = (k, f): rotate by k*90 degrees, then mirror if f."""

import numpy as np


D4 = [(k, f) for f in (0, 1) for k in range(4)]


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
