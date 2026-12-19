"""Perception training (one model per dataset).

Fairness rules enforced here:
  * fits only on split == "train" (never "val", "heldout" or "test");
  * checkpoint / epoch selection uses split == "val" only;
  * the synthesiser is built from training maps only and skips held-out combinations;
  * out-of-fold mode (--folds K) produces predictions for every training map from a model that did
    not see it, which is what downstream rankers / the VLM evidence cards are trained on.
"""
import copy
import json
import math
import os
import random
import time
from collections import Counter
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from ..constants import NUM_TYPES, Q4_FIELDS, TYPES, WM811_CLASSES
from ..models.losses import asymmetric_loss, fact_loss, logit_adjusted_ce, mask_loss, masked_bce
from ..models.net import PrismNet
from ..synth import WM38Synth, WM811Transplant
from .common import FACT_NAMES, LocVocab
from .dataset import WaferDataset, collate


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(pc: Dict, dataset: str, n_loc: int) -> PrismNet:
    fact_dims = {k: len(v) for k, v in Q4_FIELDS.items()} if (dataset == "wm38" and pc.get("fact_head", True)) else None
    return PrismNet(in_ch=6, width=pc.get("width", 48), n_types=NUM_TYPES,
                    n_cls=len(WM811_CLASSES) if dataset == "wm811" else None,
                    n_loc=n_loc if pc.get("loc_head", True) else 0, fact_dims=fact_dims,
                    drop=pc.get("dropout", 0.1), use_masks=pc.get("mask_loss", 1.0) > 0)


class EMA:
    def __init__(self, model, decay=0.999):
        self.m = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.m.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for e, p in zip(self.m.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
            else:
                e.copy_(p)


def compute_losses(out, batch, dataset, pc, log_prior):
    w = pc.get("loss_weights", {})
    L = {}
    if dataset == "wm38":
        mh = batch["multihot"]
        if pc.get("presence_loss", "asl") == "asl":
            L["type"] = asymmetric_loss(out["type_logits"], mh)
        else:
            L["type"] = F.binary_cross_entropy_with_logits(out["type_logits"], mh)
        L["mil"] = F.binary_cross_entropy_with_logits(out["mask_pool"], mh) * w.get("mil", 0.5)
    else:
        y = batch["cls"]
        L["type"] = logit_adjusted_ce(out["type_logits"], y, log_prior, tau=pc.get("la_tau", 1.0),
                                      label_smoothing=pc.get("label_smoothing", 0.0))
        mh = batch["multihot"]
        L["mil"] = F.binary_cross_entropy_with_logits(out["mask_pool"], mh) * w.get("mil", 0.5)
    if pc.get("mask_loss", 1.0) > 0:
        L["mask"] = mask_loss(out["masks"], batch["masks"], batch["has_mask"], batch["on"]) * pc.get("mask_loss", 1.0)
    if "loc_logits" in out:
        L["loc"] = masked_bce(out["loc_logits"], batch["loc"], batch["has_loc"]) * w.get("loc", 1.0)
    if "facts" in out:
        L["facts"] = fact_loss(out["facts"], batch["facts"], FACT_NAMES) * w.get("facts", 0.5)
    return L


@torch.no_grad()
def quick_eval(model, loader, dataset, device):
    """Validation metric used for checkpoint selection (no TTA)."""
    model.eval()
    if dataset == "wm38":
        exact, f1s = [], []
        for b in loader:
            b = {k: v.to(device) for k, v in b.items()}
            p = torch.sigmoid(model(b["x"], b["on"])["type_logits"]) > 0.5
            y = b["multihot"] > 0.5
            exact += (p == y).all(1).tolist()
            tp = (p & y).sum(1).float()
            denom = p.sum(1) + y.sum(1)
            f1 = torch.where(denom == 0, torch.ones_like(tp), 2 * tp / denom.clamp(min=1))
            f1s += f1.tolist()
        return {"exact": float(np.mean(exact)), "set_f1": float(np.mean(f1s)),
                "score": float(np.mean(f1s) + np.mean(exact)) / 2}
    preds, ys = [], []
    for b in loader:
        b = {k: v.to(device) for k, v in b.items()}
        preds += model(b["x"], b["on"])["type_logits"].argmax(1).tolist()
        ys += b["cls"].tolist()
    preds, ys = np.array(preds), np.array(ys)
    rec = [float((preds[ys == c] == c).mean()) for c in range(len(WM811_CLASSES)) if (ys == c).any()]
    return {"acc": float((preds == ys).mean()), "macro_recall": float(np.mean(rec)),
            "score": float(np.mean(rec) + (preds == ys).mean()) / 2}


def train_one(items_train, items_val, cfg, out_dir, dataset, loc_vocab: LocVocab = None, verbose=True):
    pc = cfg["perception"]
    seed_all(pc.get("seed", 0))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    size = pc.get("size_wm811", 64) if dataset == "wm811" else None

    synth = None
    if pc.get("synth_prob", 0) > 0:
        if dataset == "wm38":
            gbt = [(it["grid"], it["types"]) for it in items_train if it.get("types") is not None]
            # synth_allow_heldout=True: the synthesiser may compose a held-out combination from
            # single-defect training parts (no held-out map is ever used) -- this is the claim we test.
            # False: strict protocol, the combination is never shown in any form.
            excl = [] if pc.get("synth_allow_heldout", True) else cfg.get("splits", {}).get("heldout_combos", [])
            synth = WM38Synth(gbt, seed=pc.get("seed", 0), excluded_combos=excl)
        else:
            gc = [(it["grid"], WM811_CLASSES[it["cls"]]) for it in items_train if it.get("cls") is not None]
            synth = WM811Transplant(gc, pc.get("rare_classes", ["Near-full", "Donut", "Random", "Scratch", "Loc"]),
                                    seed=pc.get("seed", 0))
        if verbose:
            print(f"[train] synthesiser ready={synth.ready()}")

    ds_tr = WaferDataset(items_train, dataset, loc_vocab, train=True, size=size, synth=synth,
                         p_synth=pc.get("synth_prob", 0), equivariant_aug=pc.get("equivariant_aug", True),
                         seed=pc.get("seed", 0))
    ds_va = WaferDataset(items_val, dataset, loc_vocab, train=False, size=size)
    sampler = None
    log_prior = None
    if dataset == "wm811":
        cnt = Counter(it["cls"] for it in ds_tr.items)
        prior = np.array([cnt.get(c, 0) + 1 for c in range(len(WM811_CLASSES))], dtype=np.float64)
        prior /= prior.sum()
        log_prior = torch.tensor(np.log(prior), dtype=torch.float32, device=device)
        if pc.get("balanced_sampler", "sqrt") != "none":
            pw = 0.5 if pc.get("balanced_sampler", "sqrt") == "sqrt" else 1.0
            wts = [1.0 / (cnt[it["cls"]] ** pw) for it in ds_tr.items]
            sampler = WeightedRandomSampler(wts, num_samples=len(wts), replacement=True)
    bs = pc.get("batch_size", 128)
    nw = pc.get("num_workers", 0)
    dl_tr = DataLoader(ds_tr, batch_size=bs, shuffle=sampler is None, sampler=sampler, num_workers=nw,
                       collate_fn=collate, drop_last=len(ds_tr) > bs, persistent_workers=nw > 0)
    dl_va = DataLoader(ds_va, batch_size=256, shuffle=False, num_workers=0, collate_fn=collate)

    model = build_model(pc, dataset, len(loc_vocab) if loc_vocab else 0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=pc.get("lr", 2e-3), weight_decay=pc.get("weight_decay", 0.05))
    epochs = pc.get("epochs", 60)
    steps = epochs * max(len(dl_tr), 1)
    warm = min(500, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(warm, 1)) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    ema = EMA(model, pc.get("ema", 0.999))
    use_amp = device.type == "cuda" and pc.get("amp", True)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    os.makedirs(out_dir, exist_ok=True)
    best, best_ep, hist = -1, -1, []
    patience = pc.get("patience", 15)
    for ep in range(epochs):
        model.train()
        t0, agg = time.time(), Counter()
        for b in dl_tr:
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            with torch.autocast(device.type, enabled=use_amp):
                out = model(b["x"], b["on"])
            out = _to_float(out)
            L = compute_losses(out, b, dataset, pc, log_prior)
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
                agg[k] += float(v)
            agg["n"] += 1
        m = quick_eval(ema.m, dl_va, dataset, device) if len(ds_va) else {"score": -ep}
        hist.append({"epoch": ep, **{k: v / agg["n"] for k, v in agg.items() if k != "n"}, **m})
        if verbose:
            print(f"[train] ep {ep:3d}  " + "  ".join(f"{k}={v / agg['n']:.4f}" for k, v in agg.items() if k != "n")
                  + "  | val " + "  ".join(f"{k}={v:.4f}" for k, v in m.items()) + f"  ({time.time() - t0:.0f}s)")
        if m["score"] > best:
            best, best_ep = m["score"], ep
            save_checkpoint(ema.m, cfg, dataset, loc_vocab, os.path.join(out_dir, "best.pt"), m)
        if ep - best_ep >= patience:
            if verbose:
                print(f"[train] early stop at epoch {ep} (best {best_ep})")
            break
    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump(hist, f, indent=1)
    return os.path.join(out_dir, "best.pt"), best


def _to_float(out):
    def f(v):
        if isinstance(v, dict):
            return {k: f(x) for k, x in v.items()}
        return v.float()
    return f(out)


def save_checkpoint(model, cfg, dataset, vocab, path, metrics):
    torch.save({"state_dict": model.state_dict(), "cfg": cfg, "dataset": dataset,
                "loc_vocab": vocab.items if vocab else None, "metrics": metrics}, path)


def load_checkpoint(path, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(path, map_location=device, weights_only=False)
    vocab = LocVocab(ck["loc_vocab"]) if ck.get("loc_vocab") else None
    model = build_model(ck["cfg"]["perception"], ck["dataset"], len(vocab) if vocab else 0)
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), vocab, ck


def build_loc_vocab(items, min_count=1):
    cnt = Counter()
    for it in items:
        for s in it.get("q3") or []:
            cnt[s] += 1
    vocab = [s for s, c in cnt.most_common() if c >= min_count]
    # make the vocabulary closed under D4 so every rotated label is representable
    from ..geometry import D4, map_text
    from ..data.answers import norm_item
    seen = {norm_item(s) for s in vocab}
    for s in list(vocab):
        for t in D4:
            m = map_text(s, t)
            if norm_item(m) not in seen:
                vocab.append(m)
                seen.add(norm_item(m))
    return LocVocab(vocab)
