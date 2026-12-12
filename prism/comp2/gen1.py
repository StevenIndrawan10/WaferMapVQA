"""Adapter that lets a first-generation PrismNet (the 0.843 submission) join a second-generation ensemble.

It exposes the same interface as SetProgramNet for inference (forward on raw grids + marginals). Its independent
presence probabilities are turned into a distribution over the admissible defect sets whose count marginal equals the
network's own count head: P(S) = P(count=|S|) * prod_i p_i^[i in S] (1-p_i)^[i not in S] / Z_|S|.
"""
import numpy as np
import torch
import torch.nn as nn

from ..comp.train import load_model
from ..perception.common import encode_grid
from .gen import SETS


class Gen1(nn.Module):
    G = 1  # not equivariant: posterior() applies 8-view test-time augmentation

    def __init__(self, path):
        super().__init__()
        self.net, self.ck = load_model(path)
        B = torch.zeros(len(SETS), 8)
        for i, s in enumerate(SETS):
            B[i, list(s)] = 1
        self.register_buffer("B", B.to(next(self.net.parameters()).device), persistent=False)

    def forward(self, grid):
        x = np.stack([encode_grid(g)[0] for g in grid.cpu().numpy().astype(np.int8)])
        o = self.net(torch.from_numpy(x).to(grid.device))
        return {"presence": o["type_logits"].float(), **{k: v.float() for k, v in o["facts"].items()}}

    def marginals(self, o):
        p = torch.sigmoid(o["presence"]).clamp(1e-5, 1 - 1e-5)
        cnt = torch.softmax(o["count"], 1)
        lp = torch.log(p) @ self.B.T + torch.log(1 - p) @ (1 - self.B).T          # [b, sets]
        k = self.B.sum(1).long()
        sets = torch.zeros_like(lp)
        for c in range(4):
            sel = k == c
            sets[:, sel] = torch.softmax(lp[:, sel], 1) * cnt[:, c:c + 1]
        return {"sets": sets, "presence": sets @ self.B, "count": cnt, "edge": torch.softmax(o["edge"], 1),
                "share": torch.softmax(o["share"], 1), "largest": torch.softmax(o["largest"], 1)}
