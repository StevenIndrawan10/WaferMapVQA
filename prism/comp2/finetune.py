"""Learning from the multiple-choice answers themselves ("learning from denotations").

A labelled competition wafer gives five answers, not masks. Under the set program every answer is an exact marginal
of the network's joint posterior, so the probability of the observed answer is available in closed form:

  Q1  P(count = n)                                  Q3  P(#edge types = e)
  Q4  P(share bin = b)                              Q2  sum of P(S) over sets S whose overlap with the three listed
                                                         types is exactly the chosen option
  Q5  sum_T P(largest = T) * [chosen option is correct if T is the largest] / #correct options for T

The fine-tuning loss is the negative log of these five probabilities (an exact marginal likelihood of the answers),
mixed with the usual simulator loss so the network keeps the test-like mix of defect sets.

Fairness: only the competition's training answers are used. The number of fine-tuning steps is chosen by K-fold
cross-validation over the labelled wafers, under the extra condition that the held-out simulated score (test-like
mix) does not drop; if no step count helps, the network is not fine-tuned at all. The fold scores are the honest
estimate; after the final fine-tune, the score on the labelled wafers is in-sample and is not reported as a result.
"""
import copy
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..comp.answer import competition_score
from ..comp.rules import COUNT_TEXT, EDGE_TEXT, SHARE_TEXT, q5_answer_given_largest
from ..constants import TYPES
from ..geometry import D4, apply_grid
from .engine import EMA, SimVal, decide, device, posterior
from .gen import SETS, Stream


def real_targets(wafers, sheet):
    """Tensors describing the observed answers of each wafer (-1 / zeros where a question is missing)."""
    n = len(wafers)
    y = {k: np.full(n, -1, np.int64) for k in ("count", "edge", "share")}
    q2 = np.zeros((n, len(SETS)), np.float32)
    q5 = np.zeros((n, 9), np.float32)
    has2, has5 = np.zeros(n, np.float32), np.zeros(n, np.float32)
    for i, w in enumerate(wafers):
        for q, k, texts in (("Q1", "count", COUNT_TEXT), ("Q3", "edge", EDGE_TEXT), ("Q4", "share", SHARE_TEXT)):
            if q in w.qs and w.qs[q].answer:
                y[k][i] = texts.index(w.qs[q].answer_text.strip())
        if "Q2" in w.qs and w.qs["Q2"].answer:
            o = w.qs["Q2"].options
            listed = {TYPES.index(t) for t in o.values() if t in TYPES}
            a = w.qs["Q2"].answer_text
            want = {TYPES.index(a)} if a in TYPES else set()
            q2[i] = [set(s) & listed == want for s in SETS]
            has2[i] = 1
        if "Q5" in w.qs and w.qs["Q5"].answer:
            for j, T in enumerate(TYPES + [None]):
                ok = q5_answer_given_largest(w.qs["Q5"].options, T, sheet)
                if w.qs["Q5"].answer in ok:
                    q5[i, j] = 1.0 / len(ok)
            has5[i] = 1
    grids = np.stack([w.grid for w in wafers]).astype(np.int8)
    return {"grid": grids, **y, "q2": q2, "q5": q5, "has2": has2, "has5": has5}


def answer_loss(model, o, b):
    m = model.marginals(o)
    lg = lambda p: torch.log(p.clamp(min=1e-6))
    L = 0.0
    for k in ("count", "edge", "share"):
        ok = b[k] >= 0
        if ok.any():
            L = L + torch.nn.functional.nll_loss(lg(m[k][ok]), b[k][ok])
    p2 = (m["sets"] * b["q2"]).sum(1)
    p5 = (m["largest"] * b["q5"]).sum(1)
    L = L + (-lg(p2) * b["has2"]).sum() / b["has2"].sum().clamp(min=1)
    L = L + (-lg(p5) * b["has5"]).sum() / b["has5"].sum().clamp(min=1)
    return L


def real_batch(T, idx, bs, r, dev):
    j = r.choice(idx, bs, replace=True)
    g = np.stack([apply_grid(T["grid"][i], D4[r.integers(8)]) for i in j])
    b = {"grid": torch.from_numpy(g.astype(np.int64))}
    for k in ("count", "edge", "share", "q2", "q5", "has2", "has5"):
        b[k] = torch.from_numpy(T[k][j])
    return {k: v.to(dev) for k, v in b.items()}


def run(model0, cfg, T, train_idx, checkpoints, sim_iter, evaluate, seed=0):
    """Fine-tune a copy of model0 on wafers train_idx; call evaluate(ema_model) at each checkpoint step."""
    dev = device()
    model = copy.deepcopy(model0).train()
    ema = EMA(model, cfg.get("ft_ema", 0.995))
    ema.n = 10 ** 6  # start averaging from the loaded weights
    lr = cfg.get("ft_lr", 3e-4)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.get("weight_decay", 0.02))
    warm = 50
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm))
    r = np.random.default_rng(seed)
    amp = dev.type == "cuda"
    dtype = torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
    lam, rbs = cfg.get("ft_lambda", 1.0), cfg.get("ft_real_batch", 64)
    res = {0: evaluate(ema.m)}
    for step in range(1, max(checkpoints) + 1):
        sb = {k: v.to(dev, non_blocking=True) for k, v in next(sim_iter).items()}
        sb["grid"] = sb["grid"].long()
        rb = real_batch(T, train_idx, rbs, r, dev)
        opt.zero_grad(set_to_none=True)
        if cfg.get("ft_split_backward"):   # same gradient (loss is a sum, GroupNorm is per sample), less memory
            with torch.autocast(dev.type, dtype=dtype, enabled=amp):
                ls = sum(model.losses(model(sb["grid"]), sb).values())
            ls.backward()
            with torch.autocast(dev.type, dtype=dtype, enabled=amp):
                lr_ = lam * answer_loss(model, model(rb["grid"]), rb)
            lr_.backward()
        else:
            with torch.autocast(dev.type, dtype=dtype, enabled=amp):
                os_, or_ = model(sb["grid"]), model(rb["grid"])
            loss = sum(model.losses(os_, sb).values()) + lam * answer_loss(model, or_, rb)
            loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        if torch.isfinite(gn):
            opt.step()
        sched.step()
        ema.update(model)
        if step in checkpoints:
            res[step] = evaluate(ema.m)
    return ema.m, res


def cross_validate(model, cfg, real, sheet, out, folds=4, checkpoints=(250, 500, 1000, 2000)):
    """K-fold CV of answer fine-tuning on one trained network. Returns (chosen steps or 0, report)."""
    dev = device()
    T = real_targets(real, sheet)
    sv = SimVal(cfg, 2048, 779)
    priors = {**sv.priors, "sheet": sheet}
    r = np.random.default_rng(cfg.get("ft_seed", 0))
    perm = r.permutation(len(real))
    parts = np.array_split(perm, folds)
    nw = cfg.get("num_workers", 4)
    sim_iter = iter(DataLoader(Stream(cfg, 1000 + cfg.get("seed", 0), 0), batch_size=None, num_workers=nw,
                               pin_memory=dev.type == "cuda", prefetch_factor=4 if nw else None))
    rep = {"folds": [], "checkpoints": list(checkpoints)}
    t0 = time.time()
    for f in range(folds):
        held = [real[i] for i in parts[f]]
        tr = np.concatenate([parts[g] for g in range(folds) if g != f])

        def evaluate(m):
            P = posterior([m], [w.grid for w in held])
            ans = {w.image_id: decide(w.qs, {k: v[i] for k, v in P.items()}, priors) for i, w in enumerate(held)}
            return {"real": competition_score(held, ans)[0], "sim": sv.score([m])["sim"]}

        _, res = run(model, cfg, T, tr, set(checkpoints), sim_iter, evaluate, seed=f)
        rep["folds"].append({str(k): v for k, v in res.items()})
        print(f"[ft-cv] fold {f + 1}/{folds} ({time.time() - t0:.0f}s): " +
              " | ".join(f"step {k}: real {v['real']:.4f} sim {v['sim']:.4f}" for k, v in res.items()), flush=True)
    steps = [0] + list(checkpoints)
    mean = {s: {k: float(np.mean([fo[str(s)][k] for fo in rep["folds"]])) for k in ("real", "sim")} for s in steps}
    rep["mean"] = {str(s): v for s, v in mean.items()}
    base = mean[0]
    tol = cfg.get("ft_sim_tol", 0.003)
    ok = [s for s in checkpoints if mean[s]["sim"] >= base["sim"] - tol]
    best = max(ok, key=lambda s: mean[s]["real"]) if ok else 0
    gain = mean[best]["real"] - base["real"] if best else 0.0
    chosen = best if gain >= cfg.get("ft_min_gain", 0.002) else 0
    rep.update({"chosen_steps": chosen, "cv_gain": gain, "base_cv_real": base["real"],
                "chosen_cv_real": mean[chosen]["real"] if chosen else base["real"]})
    for s in steps:
        print(f"[ft-cv] mean over folds, step {s:5d}: real {mean[s]['real']:.4f}  sim {mean[s]['sim']:.4f}")
    print(f"[ft-cv] chosen: {chosen} steps (CV gain {gain:+.4f}; requires >= {cfg.get('ft_min_gain', 0.002)} and sim drop "
          f"<= {tol})", flush=True)
    with open(os.path.join(out, "ft_cv.json"), "w") as fh:
        json.dump(rep, fh, indent=1)
    return chosen, rep


def finetune_all(model, cfg, real, sheet, steps, seed=0):
    """Final fine-tune on every labelled wafer for the step count chosen by cross-validation."""
    dev = device()
    T = real_targets(real, sheet)
    nw = cfg.get("num_workers", 4)
    sim_iter = iter(DataLoader(Stream(cfg, 2000 + seed, 0), batch_size=None, num_workers=nw,
                               pin_memory=dev.type == "cuda", prefetch_factor=4 if nw else None))
    m, _ = run(model, cfg, T, np.arange(len(real)), {steps}, sim_iter, lambda m: None, seed=seed)
    return m
