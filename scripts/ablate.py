"""Ablations from the shipped checkpoints on sets A and B (report Tables IV and V, error analysis).

python scripts/ablate.py runs/re_ablation     # recompute everything, about 1 hour on an RTX 4060
Entries already in <folder>/ablation.json are kept, so an interrupted run continues.
"""
import json
import os
import sys
import time

sys.path.insert(0, ".")
import numpy as np
import torch
import yaml

from prism.comp.data import load_split
from prism.comp.rules import load_cause_sheet
from prism.comp2 import engine as E
from prism.comp2.gen import SET_ID, SETS
from prism.constants import TYPES

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
torch.backends.cudnn.benchmark = False
cfg = {**yaml.safe_load(open("configs/comp2_5090.yaml")), "split": "runs/comp2/split.npz"}
bal = E.bal

t0 = time.time()
SETS_EVAL = {"held-out sources": E.SimVal(cfg, 4096, 777, "simval"),
             "training sources": E.SimVal(cfg, 4096, 4242, "train")}
print(f"[sets] built in {time.time() - t0:.0f}s", flush=True)
real = load_split("data", "train") + load_split("data", "examples")
pri = {k: np.asarray(v) for k, v in json.load(open("submission/priors.json")).items()}
pri["sheet"] = load_cause_sheet("data/cause_reference_sheet.csv")
S = np.array([[t in q for t in range(8)] for q in SETS])


def scores(P, sv):
    r = {}
    for rule in ("ba", "argmax"):
        s = {}
        for k in ("count", "edge", "share"):
            p = P[k] / sv.priors[k] if rule == "ba" else P[k]
            s[k] = bal(p.argmax(1), sv.y[k])
        r[rule] = s
    q2set, q2ind = [], []
    for i, (sel, _) in enumerate(sv.q2):
        hit = S[:, sel]
        q2set.append(int(np.argmax([P["sets"][i][(hit.sum(1) == 1) & hit[:, j]].sum() for j in range(3)]
                                   + [P["sets"][i][hit.sum(1) == 0].sum()])))
        p = np.clip(P["presence"][i][sel], 1e-6, 1 - 1e-6)
        q2ind.append(int(np.argmax([p[j] * np.prod(np.delete(1 - p, j)) for j in range(3)] + [np.prod(1 - p)])))
    ans = np.array([a for _, a in sv.q2])
    largest = bal(P["largest"].argmax(1), sv.largest)
    true_set = np.array([SET_ID.get(tuple(np.nonzero(p > 0.5)[0]), -1) for p in sv.present])
    pred_set = P["sets"].argmax(1)

    def comp(s, q2):
        return ((s["count"] + s["edge"] + s["share"] + q2) / 4 + 0.1 * largest) / 1.1

    out = {"Q1": r["ba"]["count"], "Q2": bal(np.array(q2set), ans), "Q3": r["ba"]["edge"], "Q4": r["ba"]["share"],
           "Q5": largest, "set_acc": float((pred_set == true_set).mean())}
    out["score"] = comp(r["ba"], out["Q2"])
    out["score_argmax_rule"] = comp(r["argmax"], out["Q2"])
    out["score_independent_q2"] = comp(r["ba"], bal(np.array(q2ind), ans))
    pp = S[pred_set]
    tp = sv.present > 0.5
    out["type_errors"] = {TYPES[t]: {"missed": int((tp[:, t] & ~pp[:, t]).sum()), "false": int((~tp[:, t] & pp[:, t]).sum()),
                                     "present": int(tp[:, t].sum())} for t in range(8)}
    return out


ENTRIES = [("fz_s41", "N1 after stage A", ["single"]),
           ("fe_s141", "N1 after stage B", ["single"]),
           ("fe_s141_ft", "N1", ["single", "canon8"]),
           ("fw_s161_ft", "N2", ["single", "canon8"]),
           ("fe_s141_ft+fw_s161_ft", "final: mean of N1 and N2", ["single", "canon8"]),
           ("nt_s51", "held-out network, before fine-tuning", ["single"]),
           ("nt_s51_ft", "held-out network", ["single", "canon8"])]
PART = os.path.join(OUT, "ablation.json")
res = json.load(open(PART)) if os.path.exists(PART) else {}
CACHE = {}


def post(tag, view, name, sv):
    if (tag, view, name) not in CACHE:
        if tag not in MODELS_:
            MODELS_.clear()
            MODELS_[tag] = E.load(f"runs/comp2/{tag}/best.pt")[0]
            torch.cuda.empty_cache()
        CACHE[(tag, view, name)] = E.posterior([MODELS_[tag]], sv.grids, bs=8 if view == "canon8" else 32, views=view)
    return CACHE[(tag, view, name)]


MODELS_ = {}
todo = [(e, d, v) for e, d, vs in ENTRIES for v in vs if f"{e}|{v}" not in res]
for entry, desc, v in todo:
    tags = entry.split("+")
    row = {"desc": desc}
    for name, sv in SETS_EVAL.items():
        Ps = [post(t, v, name, sv) for t in tags]
        P = {k: sum(p[k] for p in Ps) / len(Ps) for k in Ps[0]}
        row[name] = scores(P, sv)
    if v == "single" and len(tags) == 1 and not entry.endswith("_ft"):
        s, per, _ = E.real_score([E.load(f"runs/comp2/{entry}/best.pt")[0]], real, pri)
        row["real520"] = {"score": s, "per_question": per} if not isinstance(s, dict) else s
    res[f"{entry}|{v}"] = row
    with open(PART, "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(f"[{entry} {v}] held-out {row['held-out sources']['score']:.4f}  training-sources "
          f"{row['training sources']['score']:.4f}" + (f"  real520 {row['real520']}" if "real520" in row else ""),
          flush=True)

print(f"[done] {time.time() - t0:.0f}s -> {PART}", flush=True)
