"""Perception inference with answer-equivariant 8-view test-time voting.

Every view's outputs are mapped back to the original frame before averaging: masks are
inverse-rotated, Q3 location labels and directional Q4 fields are re-indexed by the D4 permutation,
type probabilities are invariant.
"""
from typing import Dict, List

import numpy as np
import torch

from ..constants import NUM_TYPES, Q4_FIELDS, TYPES, WM811_CLASSES
from ..geometry import D4, IDENTITY, apply_grid, invert_grid
from .common import FACT_NAMES, back_fact_probs, encode_grid, resize_nearest, unpad


@torch.no_grad()
def predict_grids(model, grids: List[np.ndarray], dataset: str, vocab=None, tta=True, batch_size=128,
                  device=None, size=None) -> List[Dict]:
    device = device or next(model.parameters()).device
    views = D4 if tta else [IDENTITY]
    out = [None] * len(grids)
    for s in range(0, len(grids), batch_size):
        chunk = grids[s:s + batch_size]
        acc = [dict() for _ in chunk]
        for t in views:
            xs, infos = [], []
            for g in chunk:
                x, info, hw = encode_grid(apply_grid(g, t), size)
                xs.append(x)
                infos.append((info, hw))
            # pad batch to common shape (WM811 maps already share `size`)
            H = max(x.shape[1] for x in xs)
            W = max(x.shape[2] for x in xs)
            X = np.zeros((len(xs), 6, H, W), np.float32)
            X[:, 0] = 1.0
            for i, x in enumerate(xs):
                X[i, :, :x.shape[1], :x.shape[2]] = x
            Xt = torch.from_numpy(X).to(device)
            o = model(Xt, Xt[:, 0:1] < 0.5)
            if dataset == "wm811":
                tp = torch.softmax(o["type_logits"].float(), 1).cpu().numpy()
            else:
                tp = torch.sigmoid(o["type_logits"].float()).cpu().numpy()
            pool = torch.sigmoid(o["mask_pool"].float()).cpu().numpy()
            mk = torch.sigmoid(o["masks"].float()).cpu().numpy()
            loc = torch.sigmoid(o["loc_logits"].float()).cpu().numpy() if "loc_logits" in o else None
            facts = {k: torch.softmax(v.float(), 1).cpu().numpy() for k, v in o.get("facts", {}).items()}
            for i, g in enumerate(chunk):
                info, (h, w) = infos[i]
                m = unpad(mk[i], info, h, w)
                if size:  # back to native resolution
                    hh, ww = apply_grid(g, t).shape
                    m = _resize_hw(m, hh, ww)
                m = invert_grid(m, t)
                a = acc[i]
                a.setdefault("type", []).append(tp[i])
                a.setdefault("pool", []).append(pool[i])
                a.setdefault("masks", []).append(m)
                if loc is not None and vocab is not None:
                    a.setdefault("loc", []).append(vocab.back(loc[i], t))
                for k, v in facts.items():
                    a.setdefault("f_" + k, []).append(back_fact_probs(k, v[i], t))
        for i, a in enumerate(acc):
            r = {
                "type_probs_raw": np.mean(a["type"], 0),
                "mask_pool": np.mean(a["pool"], 0),
                "masks": np.mean(a["masks"], 0).astype(np.float32),
            }
            if "loc" in a:
                r["loc_probs"] = np.nanmean(np.stack(a["loc"]), 0)
            r["fact_probs"] = {k[2:]: np.mean(v, 0) for k, v in a.items() if k.startswith("f_")}
            out[s + i] = r
    return out


def _resize_hw(m, hh, ww):
    ys = np.minimum((np.arange(hh) + 0.5) * m.shape[-2] / hh, m.shape[-2] - 1).astype(int)
    xs = np.minimum((np.arange(ww) + 0.5) * m.shape[-1] / ww, m.shape[-1] - 1).astype(int)
    return m[..., ys[:, None], xs[None, :]]


def compact(pred: Dict, grid: np.ndarray, mask_thr=0.5, keep_masks=False) -> Dict:
    """Replace the heavy per-type masks by per-type mass / area / centroid (enough for reasoning)."""
    from ..geometry import wafer_frame
    on, fail = grid > 0, grid == 2
    cy, cx, R = wafer_frame(on)
    yy, xx = np.mgrid[0:grid.shape[0], 0:grid.shape[1]]
    m = pred["masks"]
    mass, area, cent = {}, {}, {}
    for i, t in enumerate(TYPES):
        w = m[i] * fail
        mass[t] = float(w.sum())
        area[t] = int(((m[i] > mask_thr) & fail).sum())
        if w.sum() > 1e-6:
            cent[t] = (float((w * (xx - cx)).sum() / w.sum() / R), float((w * (cy - yy)).sum() / w.sum() / R))
        else:
            cent[t] = None
    out = {k: v for k, v in pred.items() if k != "masks"}
    out.update({"type_mass": mass, "type_area": area, "type_centroid": cent})
    if keep_masks:
        out["masks"] = m.astype(np.float16)
    return out


def summarize(pred: Dict, grid: np.ndarray, dataset: str, mask_thr=0.5) -> Dict:
    """Human-readable perception summary used by the reasoner and evidence card."""
    on, fail = grid > 0, grid == 2
    s = {}
    if dataset == "wm811":
        p = pred["type_probs_raw"]
        s["class_probs"] = {c: float(p[i]) for i, c in enumerate(WM811_CLASSES)}
        s["type_probs"] = {c: float(p[i]) for i, c in enumerate(TYPES)}
    else:
        s["type_probs"] = {c: float(pred["type_probs_raw"][i]) for i, c in enumerate(TYPES)}
    m = pred["masks"]
    s["type_area"] = {c: int(((m[i] > mask_thr) & fail).sum()) for i, c in enumerate(TYPES)}
    s["type_mass"] = {c: float((m[i] * fail).sum()) for i, c in enumerate(TYPES)}
    return s
