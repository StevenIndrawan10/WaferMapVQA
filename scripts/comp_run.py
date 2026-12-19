"""Competition driver.

python scripts/comp_run.py train   --config configs/comp.yaml [--tag name] [--set steps=50000]
python scripts/comp_run.py eval    --config configs/comp.yaml [--tag name]       # TTA + bias tuning on real labels
python scripts/comp_run.py predict --config configs/comp.yaml [--tag name]       # writes submission.csv
"""
import argparse
import json
import os

import _bootstrap  # noqa: F401
import numpy as np
import yaml

from prism.comp.answer import Answerer, competition_score, tune_bias
from prism.comp.data import load_split
from prism.comp.rules import COUNT_TEXT, EDGE_TEXT, SHARE_TEXT, load_cause_sheet
from prism.comp.train import load_model, predict, train


def load_cfg(path, sets):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for s in sets:
        k, v = s.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    return cfg


def breakdown(wafers, answers):
    out = {}
    for k in (0, 1, 2, 3):
        ws = [w for w in wafers if w.qs["Q1"].answer_text == str(k)]
        if ws:
            s, per = competition_score(ws, answers)
            out[k] = {"n": len(ws), "acc": {q: round(np.mean([answers[w.image_id][q] == w.qs[q].answer for w in ws]), 3)
                                             for q in ("Q1", "Q2", "Q3", "Q4", "Q5")}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval", "predict"])
    ap.add_argument("--config", default="configs/comp.yaml")
    ap.add_argument("--tag", default="synth")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_cfg(a.config, a.set)
    out = os.path.join(cfg["work_dir"], a.tag)
    os.makedirs(out, exist_ok=True)
    sheet = load_cause_sheet(os.path.join(cfg["data_root"], "cause_reference_sheet.csv"))
    val = load_split(cfg["data_root"], "train") + load_split(cfg["data_root"], "examples")

    if a.cmd == "train":
        train(cfg, val, sheet, out)
        return

    import torch
    model, ck = load_model(os.path.join(out, a.ckpt))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    cp = np.asarray(ck["cfg"].get("count_probs", (0.08, 0.22, 0.22, 0.48)))
    probs = {w.image_id: p for w, p in zip(val, predict(model, [w.grid for w in val], tta=True))}
    n_par = sum(p.numel() for p in model.parameters())
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    print(f"[model] {ck['cfg'].get('width')}-wide PrismNet, {n_par / 1e6:.2f} M parameters, "
          f"peak GPU memory at inference {peak:.2f} GB (checkpoint step {ck.get('step')})")
    ans0 = Answerer(sheet, {"count": cp / cp.sum()})
    a0 = {w.image_id: ans0.answer(w.qs, probs[w.image_id]) for w in val}
    s0, per0 = competition_score(val, a0)
    print(f"[eval] TTA, default decisions: score {s0:.4f}  " + " ".join(f"{q}={v:.3f}" for q, v in per0.items()))
    print("[eval] accuracy by true defect count:", json.dumps(breakdown(val, a0)))
    # bias tuning (balanced accuracy) -- 2-fold cross-fitting for an honest estimate, then fit on all
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(val))
    halves = [[val[i] for i in idx[: len(val) // 2]], [val[i] for i in idx[len(val) // 2:]]]
    cross = {}
    for h in (0, 1):
        A = Answerer(sheet, {"count": cp / cp.sum()})
        for field, q, texts in (("count", "Q1", COUNT_TEXT), ("edge", "Q3", EDGE_TEXT), ("share", "Q4", SHARE_TEXT)):
            tune_bias(A, halves[h], probs, field, q, texts)
        other = halves[1 - h]
        cross.update({w.image_id: A.answer(w.qs, probs[w.image_id]) for w in other})
    s1, per1 = competition_score(val, cross)
    print(f"[eval] TTA, bias tuned (2-fold cross-fit): score {s1:.4f}  " + " ".join(f"{q}={v:.3f}" for q, v in per1.items()))
    A = Answerer(sheet, {"count": cp / cp.sum()})
    for field, q, texts in (("count", "Q1", COUNT_TEXT), ("edge", "Q3", EDGE_TEXT), ("share", "Q4", SHARE_TEXT)):
        tune_bias(A, val, probs, field, q, texts)
    use_bias = s1 > s0
    with open(os.path.join(out, "decision.json"), "w") as f:
        json.dump({"use_tuned_bias": bool(use_bias), "bias": {k: v.tolist() for k, v in A.bias.items()},
                   "default_bias": {k: v.tolist() for k, v in ans0.bias.items()},
                   "val_default": [s0, per0], "val_crossfit_tuned": [s1, per1]}, f, indent=1)
    print(f"[eval] using {'tuned' if use_bias else 'default'} biases for prediction")

    if a.cmd == "predict":
        with open(os.path.join(out, "decision.json")) as f:
            dec = json.load(f)
        A = Answerer(sheet)
        A.bias = {k: np.asarray(v) for k, v in dec["bias" if dec["use_tuned_bias"] else "default_bias"].items()}
        test = load_split(cfg["data_root"], "test")
        tp = {w.image_id: p for w, p in zip(test, predict(model, [w.grid for w in test], tta=True))}
        rows = []
        for w in test:
            ans = A.answer(w.qs, tp[w.image_id])
            for q, Q in w.qs.items():
                rows.append((Q.row_id, ans[q]))
        rows.sort()
        path = os.path.join(out, "submission.csv")
        with open(path, "w", newline="") as f:
            f.write("row_id,answer\n")
            for r, L in rows:
                f.write(f"{r},{L}\n")
        from collections import Counter
        q1 = Counter(A.answer(w.qs, tp[w.image_id])["Q1"] for w in test)
        print(f"[predict] {len(rows)} rows -> {path}; predicted Q1 letters on test: {dict(q1)}")


if __name__ == "__main__":
    main()
