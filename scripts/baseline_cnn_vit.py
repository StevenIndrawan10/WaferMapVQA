"""Baselines: a standard ResNet-18 (CNN) or a tiny Vision Transformer with five answer heads, trained on exactly the
data SetProgramNet trains on. ARCH=resnet18 (default) or ARCH=vit_tiny (ViT-Tiny: 4x4 patches -> 100 tokens, width
192, 12 layers, 3 heads, ~5.5 M parameters, as in the tiny-ViT wafer classifiers).

Purpose: separate the contribution of the network (equivariant U-Net + set program) from that of the generated data.
Same as the ablation network nt_s51 (docs/ABLATIONS.md §5): generator, training sources (configs/comp2_5090_notest40.yaml:
split_notest.npz, so set A's sources are never seen), augmentation, 4-channel input (prism.comp2.net.encode), batch
256, AdamW, learning rate, weight decay, EMA, and the decision rules (prism.comp2.evalsim). Differences: the network
(ResNet-18, CIFAR-style stem for 40x40 inputs, ~11 M parameters) and its outputs (independent heads instead of a set
posterior; Q2 from independent per-type presence probabilities), and no answer fine-tuning on the 520 real wafers, so
compare it with nt_s51 before fine-tuning (set A 0.8497).

  [ARCH=vit_tiny] python scripts/baseline_cnn_vit.py runs/baseline/<name> [steps]
Writes ckpt.pt (resumable), log.txt and result.json (set A: one view and 8-view average)."""
import json
import math
import os
import sys
import time

sys.path.insert(0, ".")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torchvision  # noqa: E402
import yaml  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from prism.comp2 import engine as E  # noqa: E402
from prism.comp2.evalsim import report  # noqa: E402
from prism.comp2.gen import Stream  # noqa: E402
from prism.comp2.net import encode  # noqa: E402
from prism.geometry import D4, apply_torch  # noqa: E402

OUT = sys.argv[1]
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 60000
os.makedirs(OUT, exist_ok=True)
cfg = yaml.safe_load(open("configs/comp2_5090_notest40.yaml"))
cfg.update(shared_pool=True, num_workers=int(os.environ.get("WORKERS", 5)))
HEADS = {"count": 4, "edge": 3, "share": 4, "largest": 9, "presence": 8}


class ViTTiny(nn.Module):
    def __init__(self, dim=192, depth=12, heads=3, patch=4):
        super().__init__()
        self.patch = nn.Conv2d(4, dim, patch, patch)
        n = (40 // patch) ** 2
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, n + 1, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.0, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.enc = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, sum(HEADS.values()))

    def forward(self, x):
        z = self.patch(x).flatten(2).transpose(1, 2)
        z = torch.cat([self.cls.expand(len(z), -1, -1), z], 1) + self.pos
        return self.head(self.norm(self.enc(z)[:, 0]))


class ResNetVQA(nn.Module):
    def __init__(self):
        super().__init__()
        if os.environ.get("ARCH", "resnet18") == "vit_tiny":
            self.m = ViTTiny()
        else:
            m = torchvision.models.resnet18(num_classes=sum(HEADS.values()))
            m.conv1 = nn.Conv2d(4, 64, 3, 1, 1, bias=False)   # 40x40 input: no stride-2 stem, no max-pool
            m.maxpool = nn.Identity()
            self.m = m

    def forward(self, grid):
        z = self.m(encode(grid))
        out, i = {}, 0
        for k, n in HEADS.items():
            out[k] = z[:, i:i + n]
            i += n
        return out


def probs(o):
    return {k: (torch.sigmoid(v) if k == "presence" else F.softmax(v.float(), 1)) for k, v in o.items()}


@torch.no_grad()
def posterior(model, grids, views):
    model.eval()
    out = []
    for s in range(0, len(grids), 256):
        g = torch.from_numpy(grids[s:s + 256].astype(np.int64)).cuda()
        ts = D4 if views == "d4" else [D4[0]]
        acc = None
        for t in ts:
            p = probs(model(apply_torch(g, t)))
            acc = p if acc is None else {k: acc[k] + p[k] for k in acc}
        out.append({k: (v / len(ts)).float().cpu().numpy() for k, v in acc.items()})
    model.train()
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


def main():
    torch.manual_seed(0)
    dev = torch.device("cuda")
    model = ResNetVQA().to(dev)
    ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(cfg["ema"]))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    warm = 1000
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS)))
    step = 0
    ck = f"{OUT}/ckpt.pt"
    if os.path.exists(ck):
        st = torch.load(ck, map_location=dev)
        model.load_state_dict(st["model"]); ema.load_state_dict(st["ema"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); step = st["step"]
    log = open(f"{OUT}/log.txt", "a")
    print(f"[{os.environ.get('ARCH', 'resnet18')}] {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters, steps {step}->{STEPS}",
          file=log, flush=True)
    dl = DataLoader(Stream(cfg, seed=7, start=step), batch_size=None, num_workers=cfg["num_workers"],
                    persistent_workers=True, prefetch_factor=2)
    t0, run = time.time(), {}
    for b in dl:
        if step >= STEPS:
            break
        g = b["grid"].to(dev, non_blocking=True).long()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(g)
        y = {"count": b["count"], "edge": b["edge"], "share": b["share_bin"], "largest": b["largest"]}
        loss = sum(F.cross_entropy(o[k].float(), y[k].to(dev)) for k in y)
        loss = loss + F.binary_cross_entropy_with_logits(o["presence"].float(), b["present"].to(dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); ema.update_parameters(model)
        step += 1
        run["loss"] = 0.98 * run.get("loss", loss.item()) + 0.02 * loss.item()
        if step % 500 == 0:
            print(f"step {step}/{STEPS} loss {run['loss']:.4f} {time.time() - t0:.0f}s", file=log, flush=True)
        if step % 5000 == 0 or step == STEPS:
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "step": step}, ck)
    # evaluation on set A (sources never seen in training), EMA weights as for SetProgramNet
    ecfg = {**yaml.safe_load(open("configs/comp2_5090.yaml")), "split": "runs/comp2/split.npz"}
    sv = E.SimVal(ecfg, 4096, 777, "simval")
    net = ema.module
    res = {"steps": step, "params_M": sum(p.numel() for p in net.parameters()) / 1e6}
    for v in ("single", "d4"):
        res[v] = report(posterior(net, sv.grids, v), sv)
        print(f"set A [{v}] score {res[v]['score']:.4f} "
              f"by count {[round(res[v]['by_count'][str(c)]['mean5'], 3) for c in range(4)]}", file=log, flush=True)
    json.dump(res, open(f"{OUT}/result.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
