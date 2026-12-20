"""SetProgramNet: D4-equivariant residual U-Net + type queries + exact inference over defect sets.

Perception (group=8): every feature map is a regular representation of D4 (p4m group convolutions), the only
coordinate input is the radius, attention has no absolute positions -> at initialisation all answers are invariant to
rotation and reflection (scripts/comp2_test_equiv.py checks it). Training makes the per-channel GroupNorm affine
parameters differ between the 8 copies of a field, so a trained network is only approximately invariant; for exact
invariance at inference use engine.posterior(views="canon8") (8 views, canonical order, averaged).

Reasoning: a small probabilistic program answered by exact enumeration of all admissible defect sets S:
   P(S|x)      ~ exp( sum_t u_t + sum_{s<t} v_st + c_|S| )              (composes to unseen combinations)
   e_t         = P(type t lies in the edge zone | x, t in S)
   P(L=t|S,x)  = softmax of size scores restricted to S
   P(bin|L=t)  = share distribution if t is the largest type
Q1 = marginal of |S|; Q2 = sets restricted by the options; Q3 = Poisson-binomial of e_t over S; Q4 / Q5 = marginals
over S and L. All five answers are marginals of one joint posterior.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..constants import TYPES
from ..geometry import D4, apply_torch
from .gen import SETS

NT = len(TYPES)


def _tables():
    a = torch.arange(9).reshape(3, 3)
    T = [apply_torch(a, t) for t in D4]
    idx = {tuple(x.flatten().tolist()): i for i, x in enumerate(T)}
    mul = torch.tensor([[idx[tuple(apply_torch(T[h], D4[g]).flatten().tolist())] for h in range(8)] for g in range(8)])
    inv = torch.tensor([int((mul[g] == 0).nonzero()[0]) for g in range(8)])
    return mul, inv


_MUL, _INV = _tables()


class GConv(nn.Module):
    """Group convolution on [B, C*G, H, W]; G=8 (p4m) or 1 (ordinary). lift=True: input is a plain image."""

    def __init__(self, cin, cout, k=3, G=8, dilation=1, lift=False):
        super().__init__()
        self.cin, self.cout, self.k, self.G, self.dil, self.lift = cin, cout, k, G, dilation, lift
        gi = 1 if lift else G
        self.w = nn.Parameter(torch.empty(cout, cin, gi, k, k))
        nn.init.normal_(self.w, std=math.sqrt(2.0 / (cin * gi * k * k)))
        if G == 8:
            sp = torch.arange(k * k).reshape(k, k)
            rows = []
            for g in range(8):
                s = apply_torch(sp, D4[g]).flatten()
                rows.append(s if lift else torch.cat([_MUL[_INV[g], h] * k * k + s for h in range(8)]))
            self.register_buffer("ix", torch.stack(rows), persistent=False)

    def forward(self, x):
        if self.G == 1:
            w = self.w[:, :, 0]
        else:
            gi = 1 if self.lift else 8
            w = self.w.reshape(self.cout, self.cin, -1)[:, :, self.ix]
            w = w.permute(0, 2, 1, 3).reshape(self.cout * 8, self.cin * gi, self.k, self.k)
        return F.conv2d(x, w, padding=self.dil * (self.k // 2), dilation=self.dil)


def gn(c, G):
    return nn.GroupNorm(max(1, math.gcd(8, c)), c * G)


class Block(nn.Module):
    def __init__(self, ci, co, G, dil=1):
        super().__init__()
        self.c1, self.n1 = GConv(ci, co, 3, G, dil), gn(co, G)
        self.c2, self.n2 = GConv(co, co, 3, G), gn(co, G)
        self.skip = GConv(ci, co, 1, G) if ci != co else nn.Identity()
        self.se = nn.Sequential(nn.Linear(co, max(8, co // 4)), nn.SiLU(), nn.Linear(max(8, co // 4), co))
        self.co, self.G = co, G

    def forward(self, x):
        h = F.silu(self.n1(self.c1(x)))
        h = self.n2(self.c2(h))
        b = h.shape[0]
        s = torch.sigmoid(self.se(h.reshape(b, self.co, -1).mean(2)) + 2.0)  # squeeze over positions and group
        h = h * s.repeat_interleave(self.G, 1)[:, :, None, None]
        return F.silu(h + self.skip(x))


class GroupAttention(nn.Module):
    """Self-attention over (position, group element) tokens without positions: equivariant."""

    def __init__(self, c, G, heads=4, layers=2):
        super().__init__()
        self.c, self.G = c, G
        layer = nn.TransformerEncoderLayer(c, heads, 2 * c, dropout=0.0, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    def forward(self, x):
        b, _, H, W = x.shape
        t = x.reshape(b, self.c, self.G * H * W).transpose(1, 2)
        return self.tf(t).transpose(1, 2).reshape(b, self.c * self.G, H, W)


class QueryLayer(nn.Module):
    def __init__(self, d, heads=4):
        super().__init__()
        self.n1, self.n2, self.n3, self.nm = (nn.LayerNorm(d) for _ in range(4))
        self.sa = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ca = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 3 * d), nn.GELU(), nn.Linear(3 * d, d))

    def forward(self, q, m):
        m = self.nm(m)
        q = q + self.ca(self.n1(q), m, m, need_weights=False)[0]
        h = self.n2(q)
        q = q + self.sa(h, h, h, need_weights=False)[0]
        return q + self.ff(self.n3(q))


def encode(grid):
    """int grid [B,40,40] -> one-hot + radius (invariant coordinate) [B,4,40,40]."""
    on = (grid > 0).float()
    n = on.sum((1, 2)).clamp(min=1)
    ar = torch.arange(40, device=grid.device, dtype=torch.float32)
    cy = (on * ar[None, :, None]).sum((1, 2)) / n
    cx = (on * ar[None, None, :]).sum((1, 2)) / n
    R = torch.sqrt(n / math.pi)
    r = torch.sqrt((ar[None, :, None] - cy[:, None, None]) ** 2 + (ar[None, None, :] - cx[:, None, None]) ** 2)
    return torch.stack([(grid == 0).float(), (grid == 1).float(), (grid == 2).float(),
                        (r / R[:, None, None]).clamp(max=1.5)], 1)


class SetProgramNet(nn.Module):
    def __init__(self, fields=12, group=8, d=192, program=True, qlayers=2):
        super().__init__()
        G, f = group, fields
        self.G, self.f, self.program = G, f, program
        self.stem = GConv(4, f, 5, G, lift=True)
        self.n0 = gn(f, G)
        self.e1 = nn.Sequential(Block(f, f, G), Block(f, f, G))
        self.e2 = nn.Sequential(Block(f, 2 * f, G), Block(2 * f, 2 * f, G, 2))
        self.e3 = nn.Sequential(Block(2 * f, 4 * f, G), Block(4 * f, 4 * f, G, 2))
        self.e4 = nn.Sequential(Block(4 * f, 4 * f, G), Block(4 * f, 4 * f, G))
        self.att = GroupAttention(4 * f, G)
        self.d3 = Block(8 * f, 2 * f, G)
        self.d2 = Block(4 * f, f, G)
        self.d1 = Block(2 * f, f, G)
        self.mask = nn.Sequential(nn.Conv2d(2 * f + 1, 64, 1), nn.SiLU(), nn.Conv2d(64, NT, 1))
        self.p1, self.p3, self.p4 = nn.Linear(2 * f, d), nn.Linear(8 * f, d), nn.Linear(8 * f, d)
        self.q = nn.Parameter(torch.randn(NT, d) * 0.02)
        self.ql = nn.ModuleList([QueryLayer(d) for _ in range(qlayers)])
        self.mp = nn.Linear(2 * f, d)
        self.sym = nn.Sequential(nn.Linear(8, d), nn.GELU(), nn.Linear(d, d))
        self.ql2 = QueryLayer(d)
        self.norm = nn.LayerNorm(d)
        self.unary = nn.Linear(d, 1)
        self.pa, self.pb = nn.Linear(d, 32), nn.Linear(d, 32)
        self.cnt = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 4))
        self.eh, self.lh, self.sh = nn.Linear(d, 1), nn.Linear(d, 1), nn.Linear(d, 4)
        if not program:
            self.flat = nn.ModuleDict({"edge": nn.Linear(2 * d, 3), "share": nn.Linear(2 * d, 4),
                                       "largest": nn.Linear(2 * d, 9)})
        B = torch.zeros(len(SETS), NT)
        for i, s in enumerate(SETS):
            B[i, list(s)] = 1
        self.register_buffer("B", B, persistent=False)
        self.register_buffer("k", B.sum(1).long(), persistent=False)

    def inv(self, x, c):
        b, _, H, W = x.shape
        x = x.reshape(b, c, self.G, H, W)
        return torch.cat([x.mean(2), x.amax(2)], 1)  # invariant to the group, equivariant in space

    def cat(self, a, b, ca, cb):  # field-wise concatenation (keeps the group axis innermost)
        G = self.G
        return torch.cat([a.reshape(len(a), ca, G, *a.shape[2:]), b.reshape(len(b), cb, G, *b.shape[2:])], 1).flatten(1, 2)

    def forward(self, grid):
        x = encode(grid)
        f = self.f
        e1 = self.e1(F.silu(self.n0(self.stem(x))))
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        e4 = self.att(self.e4(F.max_pool2d(e3, 2)))
        up = lambda a: F.interpolate(a, scale_factor=2, mode="nearest")
        d3 = self.d3(self.cat(up(e4), e3, 4 * f, 4 * f))
        d2 = self.d2(self.cat(up(d3), e2, 2 * f, 2 * f))
        d1 = self.d1(self.cat(up(d2), e1, f, f))
        i1 = self.inv(d1, f)
        fail = x[:, 2:3]
        masks = self.mask(torch.cat([i1, fail], 1)).float()
        i4, i3 = self.inv(e4, 4 * f), self.inv(e3, 4 * f)
        mem = torch.cat([self.p4(i4.flatten(2).transpose(1, 2)), self.p3(i3.flatten(2).transpose(1, 2)),
                         self.p1(F.avg_pool2d(i1, 4).flatten(2).transpose(1, 2))], 1)
        q = self.q[None].expand(len(x), -1, -1)
        for l in self.ql:
            q = l(q, mem)
        with torch.autocast(x.device.type, enabled=False):  # evidence read back from the masks (soft executor)
            p = torch.sigmoid(masks) * fail
            a = p.sum((2, 3))
            nf = fail.sum((2, 3)).clamp(min=1)
            r = x[:, 3:4]
            w = p / a.clamp(min=1e-3)[:, :, None, None]
            rm = (w * r).sum((2, 3))
            rs = ((w * (r - rm[:, :, None, None]) ** 2).sum((2, 3)) + 1e-6).sqrt()
            out_frac = (w * torch.sigmoid((r - 0.75) * 40)).sum((2, 3))
            ar = torch.arange(40, device=x.device, dtype=torch.float32)
            cy, cx = (w.sum(3) * ar).sum(2), (w.sum(2) * ar).sum(2)
            on = 1 - x[:, 0:1]
            no = on.sum((2, 3)).clamp(min=1)
            oy, ox = (on.sum(3) * ar).sum(2) / no, (on.sum(2) * ar).sum(2) / no
            tot = w.sum((2, 3)).clamp(min=1e-3)
            cen = torch.sqrt((cy / tot - oy) ** 2 + (cx / tot - ox) ** 2 + 1e-4) / torch.sqrt(no / math.pi)
            sym = torch.stack([a / nf, torch.log1p(a) / 5, p.amax((2, 3)), rm, rs, out_frac, cen.clamp(max=2),
                               (nf / no).expand_as(a)], -1)
            pooled = torch.einsum("bthw,bchw->btc", w, i1.float())
        q = q + self.mp(pooled) + self.sym(sym)
        q = self.norm(self.ql2(q, mem))
        with torch.autocast(x.device.type, enabled=False):
            q = q.float()
            g = torch.cat([q.mean(1), q.amax(1)], -1)
            u = self.unary(q)[..., 0]
            cl = self.cnt(g)
            out = {"masks": masks, "unary": u, "edge_t": self.eh(q)[..., 0], "size": self.lh(q)[..., 0],
                   "share_t": self.sh(q), "count_l": cl}
            if self.program:
                V = torch.einsum("bsd,btd->bst", self.pa(q), self.pb(q)) / 32 ** 0.5
                V = torch.triu(V + V.transpose(1, 2), 1)
                out["set_l"] = u @ self.B.T + torch.einsum("ns,bst,nt->bn", self.B, V, self.B) + cl[:, self.k]
            else:
                out.update({k + "_l": h(g) for k, h in self.flat.items()})
        return out

    # ------------------------------------------------------------------ exact inference
    def largest_given_set(self, size):
        """P(L=t | S) for every set: [b, n_sets, 8] (0 outside S)."""
        s = size[:, None, :].masked_fill(self.B[None] == 0, -1e4)
        return torch.softmax(s, -1) * self.B[None]

    def edge_given_set(self, edge_t):
        """Poisson-binomial distribution of the number of edge-zone types (0, 1, >=2) for every set."""
        e = torch.sigmoid(edge_t)[:, None, :] * self.B[None]
        p0, p1 = torch.ones_like(e[..., 0]), torch.zeros_like(e[..., 0])
        for t in range(NT):
            p1 = p1 * (1 - e[..., t]) + p0 * e[..., t]
            p0 = p0 * (1 - e[..., t])
        return torch.stack([p0, p1, (1 - p0 - p1).clamp(min=0)], -1)

    def marginals(self, o):
        """probabilities of every answer; sets: posterior over SETS (only with the program)."""
        if not self.program:
            return {"presence": torch.sigmoid(o["unary"]), "count": torch.softmax(o["count_l"], 1),
                    "edge": torch.softmax(o["edge_l"], 1), "share": torch.softmax(o["share_l"], 1),
                    "largest": torch.softmax(o["largest_l"], 1)}
        ps = torch.softmax(o["set_l"], 1)
        cnt = torch.stack([ps[:, self.k == c].sum(1) for c in range(4)], 1)
        edge = torch.einsum("bn,bnc->bc", ps, self.edge_given_set(o["edge_t"]))
        L = torch.einsum("bn,bnt->bt", ps, self.largest_given_set(o["size"]))
        none = ps[:, self.k == 0].sum(1)
        share = torch.einsum("bt,btc->bc", L, torch.softmax(o["share_t"], -1))
        share = share + torch.stack([none] + [torch.zeros_like(none)] * 3, 1)
        return {"sets": ps, "presence": ps @ self.B, "count": cnt, "edge": edge, "share": share,
                "largest": torch.cat([L, none[:, None]], 1)}

    # ------------------------------------------------------------------ training objective
    def losses(self, o, b):
        M = b["masks"].float()
        fl = (b["grid"] == 2)[:, None].float()
        pres = b["present"]
        bce = F.binary_cross_entropy_with_logits(o["masks"], M, reduction="none")
        bce = (bce * fl).sum((2, 3)) / fl.sum((2, 3)).clamp(min=1)  # only failing dies can belong to a defect
        p = torch.sigmoid(o["masks"]) * fl
        dice = 1 - (2 * (p * M).sum((2, 3)) + 1) / (p.sum((2, 3)) + M.sum((2, 3)) + 1)
        npres = pres.sum().clamp(min=1)
        L = {"mask": bce.sum(1).mean() + (dice * pres).sum() / npres}
        L["edge_t"] = (F.binary_cross_entropy_with_logits(o["edge_t"], b["edge_t"], reduction="none") * pres).sum() / npres
        has = (b["count"] > 0).float()
        nh = has.sum().clamp(min=1)
        lt = b["largest"].clamp(max=7)
        st = o["share_t"][torch.arange(len(M), device=M.device), lt]
        L["share_t"] = (F.cross_entropy(st, b["share_bin"], reduction="none") * has).sum() / nh
        if self.program:
            L["set"] = F.cross_entropy(o["set_l"], b["set"])
            lg = o["size"].masked_fill(pres < 0.5, -1e4)
            L["largest"] = (F.cross_entropy(lg, lt, reduction="none") * has).sum() / nh
            m = self.marginals(o)
            nll = lambda q, y: F.nll_loss(torch.log(q.clamp(min=1e-6)), y)
            L["q3"], L["q4"] = nll(m["edge"], b["edge"]), nll(m["share"], b["share_bin"])
        else:
            L["pres"] = F.binary_cross_entropy_with_logits(o["unary"], pres) * 4
            for k, y in (("count", "count"), ("edge", "edge"), ("share", "share_bin"), ("largest", "largest")):
                L[k] = F.cross_entropy(o[k + "_l"], b[y])
        return L
