"""Fine-tune a synthetic-trained model on real partial labels.

python scripts/comp_finetune.py cv    --base runs/comp/synth_w64/best.pt     # 5-fold CV over real wafers
python scripts/comp_finetune.py final --base runs/comp/synth_w64/best.pt --steps 1000 --tag ft_final
"""
import argparse
import json
import os

import _bootstrap  # noqa: F401
import numpy as np
import torch
import yaml

from prism.comp.answer import Answerer, competition_score
from prism.comp.data import load_split
from prism.comp.finetune import finetune
from prism.comp.rules import load_cause_sheet
from prism.comp.train import predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cv", "final"])
    ap.add_argument("--config", default="configs/comp.yaml")
    ap.add_argument("--base", required=True)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--tag", default="ft")
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    sheet = load_cause_sheet(os.path.join(cfg["data_root"], "cause_reference_sheet.csv"))
    real = load_split(cfg["data_root"], "train") + load_split(cfg["data_root"], "examples")
    out = os.path.join(cfg["work_dir"], a.tag)
    os.makedirs(out, exist_ok=True)
    if a.cmd == "cv":
        rng = np.random.default_rng(0)
        # stratify folds by defect count so every fold holds 3-type wafers
        folds = [[] for _ in range(a.folds)]
        for k in (0, 1, 2, 3):
            ws = [w for w in real if w.qs["Q1"].answer_text == str(k)]
            rng.shuffle(ws)
            for j, w in enumerate(ws):
                folds[j % a.folds].append(w)
        curves = []
        for f in range(a.folds):
            tr = [w for g in range(a.folds) if g != f for w in folds[g]]
            print(f"[cv] fold {f + 1}/{a.folds}: train {len(tr)} real wafers, val {len(folds[f])}")
            _, hist, _ = finetune(a.base, cfg, tr, sheet, steps=a.steps, lr=a.lr, val_w=folds[f], eval_every=250,
                                  seed=f)
            curves.append(hist)
        steps = [h[0] for h in curves[0]]
        mean = [float(np.mean([c[i][1] for c in curves])) for i in range(len(steps))]
        print("[cv] mean held-out score by fine-tuning step:", dict(zip(steps, [round(m, 4) for m in mean])))
        with open(os.path.join(out, "cv.json"), "w") as fh:
            json.dump({"steps": steps, "mean": mean, "curves": [[(s, sc, per) for s, sc, per in c] for c in curves]}, fh,
                      indent=1)
    else:
        model, _, mcfg = finetune(a.base, cfg, real, sheet, steps=a.steps, lr=a.lr, val_w=None)
        torch.save({"state_dict": model.state_dict(), "cfg": mcfg, "step": a.steps, "val": None},
                   os.path.join(out, "best.pt"))
        print("[final] saved", os.path.join(out, "best.pt"))


if __name__ == "__main__":
    main()
