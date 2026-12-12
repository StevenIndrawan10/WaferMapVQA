"""Numerical check that every answer of the network is invariant under the 8 rotations / reflections."""
import _bootstrap  # noqa: F401
import torch

from prism.comp2.net import SetProgramNet
from prism.geometry import D4, apply_torch, invert_torch

torch.manual_seed(0)
m = SetProgramNet(6).eval()
g = torch.randint(1, 3, (2, 40, 40))
g[:, :4, :7] = 0
with torch.no_grad():
    o = m(g)
    p = m.marginals(o)
    for t in D4:
        o2 = m(apply_torch(g, t))
        p2 = m.marginals(o2)
        print(t, "max answer diff %.1e" % max(float((p[k] - p2[k]).abs().max()) for k in p),
              "mask diff %.1e" % float((invert_torch(o2["masks"], t) - o["masks"]).abs().max()))
for G, fs in ((8, (8, 12, 16, 24)), (1, (32, 64, 96))):
    print("group", G, {f: "%.2fM" % (sum(q.numel() for q in SetProgramNet(f, G).parameters()) / 1e6) for f in fs})
