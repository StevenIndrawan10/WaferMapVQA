"""Train the perception network on the WM-811K-based generator, validate on real labelled wafers.

Real competition wafers are NOT used for training here (optionally only in fine-tuning, see
finetune.py), so the 520 labelled wafers (train + examples) are an honest validation set.
"""
import copy
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from ..constants import TYPES
from ..geometry import D4, IDENTITY, apply_grid
from ..models.losses import asymmetric_loss, mask_loss
from ..models.net import PrismNet
from ..perception.common import encode_grid
from .answer import Answerer, competition_score
from .synth import Generator, WM811KPool

HEADS = {"count": 4, "edge": 3, "share": 4, "largest": 9}


def lab_targets(lab):
    largest = TYPES.index(lab["largest"]) if lab["largest"] else 8
    pres = np.zeros(len(TYPES), np.float32)
    for t in lab["types"]:
        pres[TYPES.index(t)] = 1
    return pres, lab["count"], lab["edge"], lab["share_bin"], largest


class SynthStream(IterableDataset):
    def __init__(self, cfg, seed=0):
        self.cfg = cfg
        self.seed = seed
        self.gen = None

    def _init(self):
        wi = get_worker_info()
        wid = wi.id if wi else 0
        st = None
        if self.cfg.get("bg_stats") and os.path.exists(self.cfg["bg_stats"]):
            with open(self.cfg["bg_stats"]) as f:
                st = json.load(f)
            st["on_hist"] = {int(k): v for k, v in st["on_hist"].items()}
        pool = WM811KPool(self.cfg["wm811k"], max_normals=self.cfg.get("max_normals", 60000), seed=self.seed + wid,
                          bg_stats=st)
        self.gen = Generator(pool, count_probs=self.cfg.get("count_probs", (0.08, 0.22, 0.22, 0.48)),
                             seed=self.seed * 1000 + wid + int(time.time()) % 100000,
                             exclusive=self.cfg.get("exclusive", True))

    def __iter__(self):
        if self.gen is None:
            self._init()
        while True:
            grid, masks, lab = self.gen.sample()
            x, _, _ = encode_grid(grid)
            pres, c, e, s, l = lab_targets(lab)
            yield {"x": torch.from_numpy(x), "masks": torch.from_numpy(masks), "presence": torch.from_numpy(pres),
                   "count": torch.tensor(c), "edge": torch.tensor(e), "share": torch.tensor(s),
                   "largest": torch.tensor(l)}


def build_model(cfg):
    return PrismNet(in_ch=6, width=cfg.get("width", 64), n_types=len(TYPES), n_cls=None, n_loc=0,
                    fact_dims=HEADS, drop=cfg.get("dropout", 0.1))


def losses(out, b, cfg):
    on = b["x"][:, 0:1] < 0.5
    L = {"presence": asymmetric_loss(out["type_logits"], b["presence"]),
         "mil": F.binary_cross_entropy_with_logits(out["mask_pool"], b["presence"]) * 0.5,
         "mask": mask_loss(out["masks"], b["masks"], torch.ones(len(b["x"]), dtype=torch.bool, device=on.device), on)
         * cfg.get("mask_w", 1.0)}
    for k in HEADS:
        L[k] = F.cross_entropy(out["facts"][k], b[k], label_smoothing=cfg.get("label_smoothing", 0.05))
    return L


@torch.no_grad()
def predict(model, grids, tta=True, bs=256):
    """grids: list of 40x40 arrays -> list of prob dicts (D4 TTA: every answer is invariant)."""
    dev = next(model.parameters()).device
    model.eval()
    views = D4 if tta else [IDENTITY]
    out = []
    for s in range(0, len(grids), bs):
        chunk = grids[s:s + bs]
        acc = {k: 0 for k in ("presence", *HEADS)}
        for t in views:
            X = torch.from_numpy(np.stack([encode_grid(apply_grid(g, t))[0] for g in chunk])).to(dev)
            o = model(X)
            acc["presence"] = acc["presence"] + torch.sigmoid(o["type_logits"].float())
            for k in HEADS:
                acc[k] = acc[k] + torch.softmax(o["facts"][k].float(), 1)
        for i in range(len(chunk)):
            out.append({k: (v[i] / len(views)).cpu().numpy() for k, v in acc.items()})
    return out


def evaluate(model, wafers, answerer, tta=False):
    probs = predict(model, [w.grid for w in wafers], tta=tta)
    P = {w.image_id: p for w, p in zip(wafers, probs)}
    ans = {w.image_id: answerer.answer(w.qs, P[w.image_id]) for w in wafers}
    score, per = competition_score(wafers, ans)
    return score, per, P


class EMA:
    def __init__(self, model, decay):
        self.m = copy.deepcopy(model).eval()
        self.d = decay
        for p in self.m.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for e, p in zip(self.m.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(self.d).add_(p.detach(), alpha=1 - self.d)
            else:
                e.copy_(p)


def train(cfg, val_wafers, sheet, out_dir, verbose=True):
    torch.manual_seed(cfg.get("seed", 0))
    np.random.seed(cfg.get("seed", 0))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(out_dir, exist_ok=True)
    ds = SynthStream(cfg, seed=cfg.get("seed", 0))
    nw = cfg.get("num_workers", 4)
    dl = DataLoader(ds, batch_size=cfg.get("batch_size", 128), num_workers=nw, persistent_workers=nw > 0,
                    prefetch_factor=4 if nw else None)
    model = build_model(cfg).to(dev)
    if cfg.get("init"):  # continue from a checkpoint (e.g. after a driver crash)
        model.load_state_dict(torch.load(cfg["init"], map_location=dev, weights_only=False)["state_dict"])
        print(f"[train] initialised from {cfg['init']}")
    steps = cfg.get("steps", 30000)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 2e-3), weight_decay=cfg.get("weight_decay", 0.05))
    warm = min(1000, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    ema = EMA(model, cfg.get("ema", 0.999))
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    cp = np.asarray(cfg.get("count_probs", (0.08, 0.22, 0.22, 0.48)))
    answerer = Answerer(sheet, {"count": cp / cp.sum()})
    best, hist, t0 = -1, [], time.time()
    agg = {}
    eval_every = cfg.get("eval_every", 1000)
    it = iter(dl)
    from .progress import Progress
    bar = Progress(steps, desc="train", log_every=cfg.get("log_every", 200))
    run_loss = None
    csv_path = os.path.join(out_dir, "val_log.csv")
    with open(csv_path, "w") as fh:
        fh.write("step,elapsed_s,val_score,Q1,Q2,Q3,Q4,Q5,train_loss\n")
    for step in range(1, steps + 1):
        b = {k: v.to(dev, non_blocking=True) for k, v in next(it).items()}
        model.train()
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            out = model(b["x"])
        out = {k: ({kk: vv.float() for kk, vv in v.items()} if isinstance(v, dict) else v.float()) for k, v in out.items()}
        L = losses(out, b, cfg)
        loss = sum(L.values())
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        ema.update(model)
        for k, v in L.items():
            agg[k] = agg.get(k, 0.0) + float(v)
        agg["_n"] = agg.get("_n", 0) + 1
        lv = float(loss)
        run_loss = lv if run_loss is None else 0.98 * run_loss + 0.02 * lv
        bar.set(loss=run_loss)
        bar.update(step)
        if step % eval_every == 0 or step == steps:
            score, per, _ = evaluate(ema.m, val_wafers, answerer, tta=False)
            n_acc = max(agg.pop("_n", 1), 1)
            rec = {"step": step, **{k: v / n_acc for k, v in agg.items()}, "val": score, **{f"val_{q}": v for q, v in per.items()}}
            hist.append(rec)
            agg = {}
            if verbose:
                bar.message(f"[val] step {step:6d} | val score {score:.4f} (best {max(best, score):.4f}) | "
                            + " ".join(f"{q}={v:.3f}" for q, v in per.items())
                            + " | losses " + " ".join(f"{k}={rec[k]:.3f}" for k in L))
            with open(csv_path, "a") as fh:
                fh.write(f"{step},{time.time() - t0:.0f},{score:.4f}," + ",".join(f"{per[q]:.4f}" for q in
                         ("Q1", "Q2", "Q3", "Q4", "Q5")) + f",{run_loss:.4f}\n")
            bar.set(val=score, best=max(best, score))
            if score > best:
                best = score
                torch.save({"state_dict": ema.m.state_dict(), "cfg": cfg, "step": step, "val": score},
                           os.path.join(out_dir, "best.pt"))
            torch.save({"state_dict": ema.m.state_dict(), "cfg": cfg, "step": step, "val": score},
                       os.path.join(out_dir, "last.pt"))
            with open(os.path.join(out_dir, "history.json"), "w") as f:
                json.dump(hist, f, indent=1)
    bar.close()
    return best


def load_model(path, dev=None):
    dev = dev or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(path, map_location=dev, weights_only=False)
    m = build_model(ck["cfg"])
    m.load_state_dict(ck["state_dict"])
    return m.to(dev).eval(), ck
