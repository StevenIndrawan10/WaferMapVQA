"""Report ablations from the shipped checkpoints (evaluation only; no test images, no leaderboard).

Run from the repository root:  python scripts/ablate.py runs/ablation
Sets: 4096 simulated wafers from held-out WM-811K sources (seed 777, 'simval') and 4096 from training sources
(seed 4242, built like the test), plus the 520 answered competition wafers (only meaningful for networks that were
not fine-tuned on them: fz_s41, fe_s141, nt_s51).
"""
import json
import os
import sys
import time

sys.path.insert(0, ".")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from prism.comp.data import load_split  # noqa: E402
from prism.comp.rules import load_cause_sheet  # noqa: E402
from prism.comp2 import engine as E  # noqa: E402
from prism.comp2.gen import SET_ID, SETS  # noqa: E402
from prism.constants import TYPES  # noqa: E402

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
    """Competition-style score on a simulated set, with the full method and with ablated decision rules."""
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
        p = np.clip(P["presence"][i][sel], 1e-6, 1 - 1e-6)          # independent per-type marginals instead of sets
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
    # per-type errors: presence of each type in the most likely set vs the truth
    pp = S[pred_set]
    tp = sv.present > 0.5
    out["type_errors"] = {TYPES[t]: {"missed": int((tp[:, t] & ~pp[:, t]).sum()), "false": int((~tp[:, t] & pp[:, t]).sum()),
                                     "present": int(tp[:, t].sum())} for t in range(8)}
    return out


MODELS = [("fz_s41", "base network (150k steps, aug 0.5)"),
          ("fe_s141", "+ exact continuation (25k, aug 0, 'seen' selection)"),
          ("fe_s141_ft", "+ answer fine-tuning (= exact)"),
          ("nt_s51", "generalist before fine-tuning"),
          ("nt_s51_ft", "generalist")]
PART = os.path.join(OUT, "partial.json")
res = json.load(open(PART)) if os.path.exists(PART) else {}
for tag, desc in MODELS:
    m, ck = E.load(f"runs/comp2/{tag}/best.pt")
    views = ["single", "canon8"] if tag in ("fe_s141_ft", "nt_s51_ft") else ["single"]
    for v in views:
        if f"{tag}|{v}" in res:
            continue
        row = {"desc": desc}
        for name, sv in SETS_EVAL.items():
            P = E.posterior([m], sv.grids, bs=128 if v == "single" else 16, views=v)
            row[name] = scores(P, sv)
        if v == "single" and not tag.endswith("_ft"):
            s, per, _ = E.real_score([m], real, pri)
            row["real520"] = {"score": s, "per_question": per} if not isinstance(s, dict) else s
        res[f"{tag}|{v}"] = row
        json.dump(res, open(PART, "w"), indent=1, default=float)
        print(f"[{tag} {v}] held-out {row['held-out sources']['score']:.4f}  training-sources "
              f"{row['training sources']['score']:.4f}" + (f"  real520 {row['real520']}" if "real520" in row else ""),
              flush=True)
    del m
    torch.cuda.empty_cache()

with open(os.path.join(OUT, "ablation.json"), "w") as f:
    json.dump(res, f, indent=1, default=float)
print(f"[done] {time.time() - t0:.0f}s -> {OUT}/ablation.json", flush=True)
