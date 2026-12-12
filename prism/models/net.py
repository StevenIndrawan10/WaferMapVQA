"""Perception network: residual U-Net on the raw die grid.

Input  : one-hot(off, pass, fail) + CoordConv(x, y, r)  -> 6 x H x W (H, W padded to a multiple of 8)
Outputs: per-type mask logits (8 x H x W), image-level type logits (multi-label for WM38, 9-way for
         WM811), mask-pooled type logits (log-sum-exp over the wafer), optional Q3 location logits and
         Q4 fact logits. A transformer layer at 1/8 resolution gives global context (rings, near-full).
"""
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(c):
    return nn.GroupNorm(min(8, c // 4) if c >= 8 else 1, c)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, dilation=1, drop=0.0):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=dilation, dilation=dilation, bias=False)
        self.n1 = _gn(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.n2 = _gn(cout)
        self.skip = nn.Conv2d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()

    def forward(self, x):
        h = F.silu(self.n1(self.c1(x)))
        h = self.drop(h)
        h = self.n2(self.c2(h))
        return F.silu(h + self.skip(x))


class Bottleneck(nn.Module):
    def __init__(self, c, heads=4, layers=1):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, c, 16, 16))
        layer = nn.TransformerEncoderLayer(c, heads, dim_feedforward=2 * c, dropout=0.1, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.tf = nn.TransformerEncoder(layer, layers)

    def forward(self, x):
        b, c, h, w = x.shape
        pos = F.interpolate(self.pos, size=(h, w), mode="bilinear", align_corners=False)
        t = (x + pos).flatten(2).transpose(1, 2)
        t = self.tf(t)
        return t.transpose(1, 2).reshape(b, c, h, w)


class PrismNet(nn.Module):
    def __init__(self, in_ch=6, width=48, n_types=8, n_cls: Optional[int] = None, n_loc: int = 0,
                 fact_dims: Optional[Dict[str, int]] = None, drop=0.1, lse_beta=4.0, use_masks=True):
        super().__init__()
        w = width
        self.e1 = nn.Sequential(ResBlock(in_ch, w), ResBlock(w, w))
        self.e2 = nn.Sequential(ResBlock(w, 2 * w), ResBlock(2 * w, 2 * w, drop=drop))
        self.e3 = nn.Sequential(ResBlock(2 * w, 4 * w), ResBlock(4 * w, 4 * w, dilation=2, drop=drop))
        self.e4 = nn.Sequential(ResBlock(4 * w, 4 * w), ResBlock(4 * w, 4 * w, dilation=2))
        self.bott = Bottleneck(4 * w)
        self.d3 = ResBlock(8 * w, 2 * w)
        self.d2 = ResBlock(4 * w, w)
        self.d1 = ResBlock(2 * w, w)
        self.use_masks = use_masks
        self.mask_head = nn.Conv2d(w, n_types, 1)
        self.lse_beta = lse_beta
        gdim = 4 * w * 2 + w * 2 + (n_types if use_masks else 0)
        self.trunk = nn.Sequential(nn.Linear(gdim, 256), nn.SiLU(), nn.Dropout(0.2))
        self.n_cls = n_cls
        self.type_head = nn.Linear(256, n_cls if n_cls else n_types)
        self.loc_head = nn.Linear(256, n_loc) if n_loc else None
        self.fact_heads = nn.ModuleDict({k: nn.Linear(256, v) for k, v in (fact_dims or {}).items()})

    @staticmethod
    def _lse(x, on, beta):
        # log-sum-exp pooling restricted to on-wafer pixels (smooth max)
        x = x * beta
        x = x.masked_fill(~on, -1e4)
        n = on.flatten(2).sum(-1).clamp(min=1).float()
        return (torch.logsumexp(x.flatten(2), -1) - torch.log(n)) / beta

    def forward(self, x, on=None):
        if on is None:
            on = x[:, 0:1] < 0.5  # channel 0 = off-wafer
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        e4 = self.bott(self.e4(F.max_pool2d(e3, 2)))
        d3 = self.d3(torch.cat([F.interpolate(e4, size=e3.shape[-2:], mode="nearest"), e3], 1))
        d2 = self.d2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="nearest"), e2], 1))
        d1 = self.d1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="nearest"), e1], 1))
        masks = self.mask_head(d1)
        on_b = on.expand_as(masks)
        feats = [e4.mean((2, 3)), e4.amax((2, 3)), d1.mean((2, 3)), d1.amax((2, 3))]
        mask_pool = self._lse(masks, on_b, self.lse_beta)
        if self.use_masks:
            feats.append(mask_pool)
        g = self.trunk(torch.cat(feats, 1))
        out = {"masks": masks, "mask_pool": mask_pool, "type_logits": self.type_head(g)}
        if self.loc_head is not None:
            out["loc_logits"] = self.loc_head(g)
        if len(self.fact_heads):
            out["facts"] = {k: h(g) for k, h in self.fact_heads.items()}
        return out
