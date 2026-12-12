"""Fine-tune on the real labelled wafers with partial-label losses, mixed with synthetic batches.

Partial labels per real wafer (train / examples):
  Q1 -> count, Q3 -> edge count, Q4 -> share bin            (cross-entropy)
  Q2 -> presence of the 3 listed types (one present or none)  (BCE on those 3 only)
  Q5 -> the set of types that could be the largest           (-log sum of their probabilities)
5-fold cross-validation over real wafers gives an honest estimate of the gain; the final model is
fine-tuned on all real wafers with the step count chosen by CV.
"""
import copy
import math
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..constants import TYPES
from ..geometry import D4, apply_grid
from ..perception.common import encode_grid
from .train import EMA, HEADS, SynthStream, build_model, evaluate, load_model, losses


def real_batch(wafers, labels, bs, rng):
    idx = rng.choice(len(wafers), size=bs, replace=True)
    X, cnt, edg, shr, pm, pv, lc = [], [], [], [], [], [], []
    for i in idx:
        w, l = wafers[i], labels[i]
        X.append(encode_grid(apply_grid(w.grid, D4[rng.integers(8)]))[0])
        cnt.append(-1 if l["count"] is None else l["count"])
        edg.append(-1 if l["edge"] is None else l["edge"])
        shr.append(-1 if l["share_bin"] is None else l["share_bin"])
        m = np.zeros(len(TYPES), np.float32)
        v = np.zeros(len(TYPES), np.float32)
        for t, val in l["present"].items():
            m[TYPES.index(t)] = 1
            v[TYPES.index(t)] = val
        pm.append(m)
        pv.append(v)
        c = np.zeros(9, np.float32)
        for t in l["largest_cands"] or []:
            c[8 if t is None else TYPES.index(t)] = 1
        if c.sum() == 0:
            c[:] = 1
        lc.append(c)
    T = lambda a, dt=torch.float32: torch.tensor(np.array(a), dtype=dt)
    return {"x": T(X), "count": T(cnt, torch.long), "edge": T(edg, torch.long), "share": T(shr, torch.long),
            "pmask": T(pm), "pval": T(pv), "lcand": T(lc)}


def real_losses(out, b):
    L = {}
    for k in ("count", "edge", "share"):
        if (b[k] >= 0).any():
            L["r_" + k] = F.cross_entropy(out["facts"][k], b[k], ignore_index=-1)
    bce = F.binary_cross_entropy_with_logits(out["type_logits"], b["pval"], reduction="none")
    L["r_presence"] = (bce * b["pmask"]).sum() / b["pmask"].sum().clamp(min=1)
    lp = torch.log_softmax(out["facts"]["largest"], 1)
    L["r_largest"] = -(torch.logsumexp(lp + torch.log(b["lcand"].clamp(min=1e-12)), 1)).mean()
    return L


def finetune(base_ckpt, cfg, train_w, sheet, steps=1500, real_bs=32, synth_bs=96, lr=3e-4, val_w=None,
             eval_every=250, seed=0, verbose=True):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    model, ck = load_model(base_ckpt, dev)
    mcfg = ck["cfg"]
    labels = [w.label(sheet) for w in train_w]
    rng = np.random.default_rng(seed)
    nw = cfg.get("num_workers", 4)
    dl = DataLoader(SynthStream(mcfg, seed=seed + 7), batch_size=synth_bs, num_workers=nw, persistent_workers=nw > 0)
    it = iter(dl)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.get("weight_decay", 0.05))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    ema = EMA(model, cfg.get("ft_ema", 0.99))
    from .answer import Answerer
    cp = np.asarray(mcfg.get("count_probs", (0.08, 0.22, 0.22, 0.48)))
    ans = Answerer(sheet, {"count": cp / cp.sum()})
    hist = []
    for step in range(1, steps + 1):
        model.train()
        sb = {k: v.to(dev) for k, v in next(it).items()}
        rb = {k: v.to(dev) for k, v in real_batch(train_w, labels, real_bs, rng).items()}
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            so = model(sb["x"])
            ro = model(rb["x"])
        f = lambda o: {k: ({kk: vv.float() for kk, vv in v.items()} if isinstance(v, dict) else v.float()) for k, v in o.items()}
        L = losses(f(so), sb, mcfg)
        L.update({k: v * cfg.get("real_w", 1.0) for k, v in real_losses(f(ro), rb).items()})
        loss = sum(L.values())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        ema.update(model)
        if val_w is not None and (step % eval_every == 0 or step == steps):
            s, per, _ = evaluate(ema.m, val_w, ans, tta=False)
            hist.append((step, s, per))
            if verbose:
                print(f"  [ft] step {step} val {s:.4f} " + " ".join(f"{q}={v:.3f}" for q, v in per.items()), flush=True)
    return ema.m, hist, mcfg
