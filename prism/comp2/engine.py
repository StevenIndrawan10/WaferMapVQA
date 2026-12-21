"""Training / evaluation engine.

Fairness protocol
  train   : generated from WM-811K wafers that are NOT sources of any labelled competition wafer
  simval  : generated from the held-out wafers; used for checkpoint selection and decision priors
  real    : the 520 labelled wafers; never used for training, selection or tuning - only reported
  test    : read only by `predict`
"""
import copy
import json
import math
import os
import time
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..comp.answer import competition_score
from ..comp.progress import Progress
from ..comp.rules import COUNT_TEXT, EDGE_TEXT, SHARE_TEXT, q5_answer_given_largest
from ..constants import TYPES
from ..geometry import D4, apply_torch
from .gen import SETS, Generator, Pool, Stream
from .net import SetProgramNet

FIELDS = ("count", "edge", "share")


def build(cfg):
    return SetProgramNet(cfg.get("fields", 12), cfg.get("group", 8), cfg.get("d", 192), cfg.get("program", True),
                         cfg.get("qlayers", 2))


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------------- decisions
def decide(qs, P, priors):
    """Balanced-accuracy optimal letter for every question: argmax P(y|x) / P(y), priors from the simulator."""
    out = {}
    for q, k, texts in (("Q1", "count", COUNT_TEXT), ("Q3", "edge", EDGE_TEXT), ("Q4", "share", SHARE_TEXT)):
        if q in qs:
            s = P[k] / np.asarray(priors[k])
            o = {L: texts.index(t) for L, t in qs[q].options.items() if t in texts}
            out[q] = max(o, key=lambda L: s[o[L]])
    if "Q2" in qs:
        o = qs["Q2"].options
        listed = [TYPES.index(t) for t in o.values() if t in TYPES]
        sc = {}
        for L, t in o.items():
            want = {TYPES.index(t)} if t in TYPES else set()
            if "sets" in P:
                sc[L] = sum(p for p, s in zip(P["sets"], SETS) if set(s) & set(listed) == want)
            else:
                p = np.clip(P["presence"], 1e-6, 1 - 1e-6)
                sc[L] = float(np.prod([p[i] if i in want else 1 - p[i] for i in listed]))
        out["Q2"] = max(sc, key=sc.get)
    if "Q5" in qs:
        sc = {L: 0.0 for L in qs["Q5"].options}
        for j, T in enumerate(TYPES + [None]):
            ok = q5_answer_given_largest(qs["Q5"].options, T, priors["sheet"])
            for L in ok:
                sc[L] += float(P["largest"][j]) / len(ok)
        out["Q5"] = max(sc, key=sc.get)
    return out


VIEWS = "single"   # default of posterior(); scripts/comp2_run.py --views sets it


def canonical_views(g):
    """[b,40,40] -> [b,8,40,40]: the 8 rotations/flips of every grid, sorted by their bytes. A rotated or flipped input
    gives exactly the same tensor, so anything computed from it is bit-identical for all 8 orientations."""
    V = torch.stack([apply_torch(g, t) for t in D4], 1)
    key = V.flatten(2).to(torch.int8).cpu().numpy()
    order = np.array([sorted(range(8), key=lambda i: key[b, i].tobytes()) for b in range(len(g))])
    return V[torch.arange(len(g), device=g.device)[:, None], torch.from_numpy(order).to(g.device)]


@torch.no_grad()
def posterior(models, grids, bs=256, views=None) -> Dict[str, np.ndarray]:
    """Mean posterior of an ensemble (list of models) over a stack of grids.

    views="single": one forward pass per grid (how the submitted CSVs were made).
    views="canon8": average over the 8 rotations/flips in a canonical order. The p4m network is equivariant at
    initialisation, but its trained GroupNorm scales differ between the 8 copies of a field, so a single pass changes
    ~0.5 % of the answers under rotation; canon8 makes the answers exactly invariant (same held-out score). canon8 runs
    in strict fp32 (no autocast, no TF32)."""
    views = views or VIEWS
    dev = device()
    grids = np.asarray(grids)
    acc = None
    for m in models:
        m.eval()
        parts = []
        # canon8: one wafer (8 views) per batch. Larger batches make cuDNN (torch 2.7) pick convolution algorithms
        # with a large workspace (10 GB for the 32 M network at 2 wafers); the answers do not depend on it.
        step = 1 if views == "canon8" else bs
        for s in range(0, len(grids), step):
            g = torch.from_numpy(grids[s:s + step].astype(np.int64)).to(dev)
            if views == "canon8":
                V = canonical_views(g)
                tf = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
                try:                                   # strict fp32: the same answers on any GPU, as far as possible
                    o = m(V.flatten(0, 1))
                finally:
                    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf
                q = m.marginals({k: v.float() for k, v in o.items()})
                q = {k: v.reshape(len(g), 8, *v.shape[1:]).double().mean(1) for k, v in q.items()}
                parts.append({k: v.float().cpu().numpy() for k, v in q.items()})
                continue
            views_ = [(0, 0)] if m.G == 8 else D4      # ordinary networks get 8-view test-time augmentation
            r = None
            for t in views_:
                with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                    o = m(apply_torch(g, t))
                q = m.marginals(o)
                r = q if r is None else {k: r[k] + q[k] for k in r}
            parts.append({k: (v / len(views_)).float().cpu().numpy() for k, v in r.items()})
        r = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        acc = r if acc is None else {k: acc[k] + r[k] for k in acc}
    return {k: v / len(models) for k, v in acc.items()}


def bal(pred, y):
    return float(np.mean([(pred[y == c] == c).mean() for c in np.unique(y)]))


def make_q2(present, r):
    """Q2 like the competition's: three listed types, at most one present; answer = its index or 3 (none)."""
    yes, no = np.nonzero(present)[0], np.nonzero(~present)[0]
    k = 3 if (len(yes) == 0 or r.random() < 0.25) else 2
    sel = list(r.choice(no, k, replace=False))
    if k == 3:
        return sel, 3
    a = int(r.integers(3))
    sel.insert(a, r.choice(yes))
    return sel, a


class SimVal:
    """part='simval': wafers from sources never used in training; part='train': new wafers from training sources
    (only a memorisation diagnostic)."""

    def __init__(self, cfg, n=4096, seed=777, part="simval"):
        part = part if cfg.get("split") else "train"
        pool = Pool(cfg["wm811k"], cfg.get("split"), part, cfg.get("bg_stats"), 20000, seed)
        g = Generator(pool, cfg.get("count_probs", (0.08, 0.22, 0.22, 0.48)), seed=seed)
        b = g.batch(n)
        self.grids = b["grid"].numpy()
        self.y = {"count": b["count"].numpy(), "edge": b["edge"].numpy(), "share": b["share_bin"].numpy()}
        r = np.random.default_rng(seed)
        self.q2 = [make_q2(p > 0.5, r) for p in b["present"].numpy()]
        self.largest, self.present = b["largest"].numpy(), b["present"].numpy()
        self.priors = {k: (np.bincount(v, minlength={"count": 4, "edge": 3, "share": 4}[k]) + 1) /
                       (len(v) + {"count": 4, "edge": 3, "share": 4}[k]) for k, v in self.y.items()}

    def score(self, models):
        P = posterior(models, self.grids)
        s = {k: bal((P[k] / self.priors[k]).argmax(1), self.y[k]) for k in FIELDS}
        S = np.array([[t in q for t in range(8)] for q in SETS])
        pred = []
        for i, (sel, _) in enumerate(self.q2):
            if "sets" in P:
                hit = S[:, sel]
                sc = [P["sets"][i][(hit.sum(1) == 1) & hit[:, j]].sum() for j in range(3)] + [P["sets"][i][hit.sum(1) == 0].sum()]
            else:
                p = np.clip(P["presence"][i][sel], 1e-6, 1 - 1e-6)
                o = p / (1 - p)
                sc = list(o) + [1.0]
            pred.append(int(np.argmax(sc)))
        s["q2"] = bal(np.array(pred), np.array([a for _, a in self.q2]))
        s["largest"] = bal(P["largest"].argmax(1), self.largest)
        s["sim"] = ((s["count"] + s["edge"] + s["share"] + s["q2"]) / 4 + 0.1 * s["largest"]) / 1.1
        return s


def real_score(models, wafers, priors):
    P = posterior(models, [w.grid for w in wafers])
    ans = {w.image_id: decide(w.qs, {k: v[i] for k, v in P.items()}, priors) for i, w in enumerate(wafers)}
    s, per = competition_score(wafers, ans)
    return s, per, ans


# ---------------------------------------------------------------------------------- training
class EMA:
    def __init__(self, model, decay):
        self.m = copy.deepcopy(model).eval().requires_grad_(False)
        self.d, self.n = decay, 0

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.d, (1 + self.n) / (10 + self.n))
        for e, p in zip(self.m.parameters(), model.parameters()):
            e.lerp_(p.detach(), 1 - d)


def train(cfg, real, sheet, out):
    dev = device()
    os.makedirs(out, exist_ok=True)
    seed = cfg.get("seed", 0)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
    print("[data] building the simulated validation set ...", flush=True)
    sv = SimVal(cfg)
    seen = SimVal(cfg, 2048, 778, "train")
    priors = {**sv.priors, "sheet": sheet}
    model = build(cfg).to(dev)
    if cfg.get("init") and not os.path.exists(os.path.join(out, "resume.pt")):
        # continue from an earlier network's weights (its EMA weights = the saved best.pt)
        model.load_state_dict(torch.load(cfg["init"], map_location=dev, weights_only=False)["state_dict"])
        print(f"[train] initialised from {cfg['init']}", flush=True)
    ema = EMA(model, cfg.get("ema", 0.999))
    steps = cfg["steps"]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1.5e-3), weight_decay=cfg.get("weight_decay", 0.02))
    warm = min(1000, max(1, steps // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))))
    amp = dev.type == "cuda"
    dtype = torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
    start, best, hist = 0, -1.0, []
    resume = os.path.join(out, "resume.pt")
    if os.path.exists(resume):
        ck = torch.load(resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); ema.m.load_state_dict(ck["ema"]); ema.n = ck["step"]
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best, hist = ck["step"], ck["best"], ck["hist"]
        print(f"[train] resuming from step {start}", flush=True)
    nw = cfg.get("num_workers", 4)
    it = iter(DataLoader(Stream(cfg, seed, start), batch_size=None, num_workers=nw, pin_memory=amp,
                         prefetch_factor=4 if nw else None))
    npar = sum(p.numel() for p in model.parameters())
    print(f"[model] fields {cfg.get('fields')}, group {cfg.get('group', 8)}, program {cfg.get('program', True)}: "
          f"{npar / 1e6:.2f} M parameters | seed {seed} | {steps} steps", flush=True)
    print("[note] " + ("'seen' (wafers built from training-pool sources, like the test)" if cfg.get("select", "sim") == "seen"
                       else "'sim' (held-out simulated wafers, test-like mix)")
          + " selects the checkpoint; 'real' is monitoring only", flush=True)
    bar = Progress(steps, desc="train", log_every=cfg.get("log_every", 200))
    csv = os.path.join(out, "val_log.csv")
    if start == 0:
        with open(csv, "w") as f:
            f.write("step,elapsed_s,loss,sim,sim_count,sim_edge,sim_share,sim_q2,sim_largest,seen,real,Q1,Q2,Q3,Q4,Q5\n")
    t0, run, agg, n = time.time(), None, {}, 0
    if amp:
        torch.cuda.reset_peak_memory_stats()
    bar_off = start
    for step in range(start + 1, steps + 1):
        b = {k: v.to(dev, non_blocking=True) for k, v in next(it).items()}
        b["grid"] = b["grid"].long()
        model.train()
        with torch.autocast(dev.type, dtype=dtype, enabled=amp):
            o = model(b["grid"])
        L = model.losses(o, b)
        loss = sum(L.values())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        if torch.isfinite(gn):
            opt.step()
        sched.step()
        ema.update(model)
        if step % 20 == 0 or step == steps or run is None:  # read the loss rarely: it blocks the GPU queue
            v = float(loss)
            run = v if run is None else 0.8 * run + 0.2 * v
            for k, x in L.items():
                agg[k] = agg.get(k, 0.0) + float(x)
            n += 1
            bar.set(loss=run)
        bar.update(step)
        if step % cfg.get("eval_every", 1000) == 0 or step == steps:
            s = sv.score([ema.m])
            r, per, _ = real_score([ema.m], real, priors)
            sn = seen.score([ema.m])
            hist.append({"step": step, **{k: v / max(n, 1) for k, v in agg.items()}, **{"sim_" + k: v for k, v in s.items()},
                         "real": r, "seen": sn["sim"], **per})
            # select: "sim" = held-out sources (default); "seen" = sources from the training pool, i.e. drawn like the
            # test, which the host built from WM-811K wafers
            crit = sn["sim"] if cfg.get("select", "sim") == "seen" else s["sim"]
            better = crit > best
            best = max(best, crit)
            bar.message(f"[val] step {step:6d} | sim {s['sim']:.4f} (best {'seen ' if cfg.get('select', 'sim') == 'seen' else ''}{best:.4f}{' *' if better else ''}) count={s['count']:.3f} "
                        f"edge={s['edge']:.3f} share={s['share']:.3f} q2={s['q2']:.3f} | seen-src {sn['sim']:.4f} | real {r:.4f} "
                        + " ".join(f"{q}={v:.3f}" for q, v in per.items())
                        + " | " + " ".join(f"{k}={v / max(n, 1):.3f}" for k, v in agg.items()))
            with open(csv, "a") as f:
                f.write(f"{step},{time.time() - t0:.0f},{run:.4f},{s['sim']:.4f},{s['count']:.4f},{s['edge']:.4f},"
                        f"{s['share']:.4f},{s['q2']:.4f},{s['largest']:.4f},{sn['sim']:.4f},{r:.4f},"
                        + ",".join(f"{per[q]:.4f}" for q in ("Q1", "Q2", "Q3", "Q4", "Q5")) + "\n")
            agg, n = {}, 0
            bar.set(sim=s["sim"], real=r)
            ck = {"state_dict": ema.m.state_dict(), "cfg": cfg, "step": step, "sim": s, "real": r}
            if better:
                torch.save(ck, os.path.join(out, "best.pt"))
            tmp = resume + ".tmp"
            torch.save({"model": model.state_dict(), "ema": ema.m.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "step": step, "best": best, "hist": hist}, tmp)
            os.replace(tmp, resume)
            with open(os.path.join(out, "history.json"), "w") as f:
                json.dump(hist, f, indent=1)
    bar.close()
    peak = torch.cuda.max_memory_allocated() / 2**30 if amp else 0.0
    json.dump({"params_M": npar / 1e6, "peak_train_gpu_GB": peak, "best_sim": best, "steps": steps},
              open(os.path.join(out, "train_info.json"), "w"), indent=1)
    print(f"[done] best sim {best:.4f}; peak GPU memory while training {peak:.2f} GB", flush=True)


def load(path):
    ck = torch.load(path, map_location=device(), weights_only=False)
    m = build(ck["cfg"])
    m.load_state_dict(ck["state_dict"])
    return m.to(device()).eval(), ck


def breakdown(wafers: List, ans):
    out = {}
    for k in "0123":
        ws = [w for w in wafers if w.qs["Q1"].answer_text == k]
        out[k] = {"n": len(ws), **{q: round(float(np.mean([ans[w.image_id][q] == w.qs[q].answer for w in ws])), 3)
                                   for q in ("Q1", "Q2", "Q3", "Q4", "Q5")}}
    return out
