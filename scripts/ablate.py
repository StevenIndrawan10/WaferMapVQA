"""Ablations of the final system from the shipped checkpoints (evaluation only; no test images, no leaderboard).

Run from the repository root:  python scripts/ablate.py runs/ablation
Sets: 4096 simulated wafers from the 'simval' WM-811K sources of split.npz (seed 777) and 4096 from its training
sources (seed 4242, built like the test), plus the 520 answered competition wafers (only meaningful for networks that
were not fine-tuned on them: fz_s41, fe_s141, nt_s51). The final networks were trained on all of WM-811K, so for them
both sets are built from seen sources; only the ablation network nt_s51(_ft) never saw the 'simval' sources.
Entries: one network, or an ensemble "a+b" (the mean of the networks' posteriors, as in engine.posterior), each with
one view ('single') or the 8-view canonical average ('canon8'). Results already in runs/ablation/partial.json are kept.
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


# (entry, description, views). Entries with "+" are ensembles: the mean of the members' posteriors.
ENTRIES = [("fz_s41", "network 1, base (150k steps, aug 0.5)", ["single"]),
           ("fe_s141", "network 1, + exact continuation (25k, aug 0, 'seen' selection)", ["single"]),
           ("fe_s141_ft", "network 1, + answer fine-tuning", ["single", "canon8"]),
           ("fw_s161_ft", "network 2 (fields 48, 32 M), full recipe", ["single", "canon8"]),
           ("fe_s141_ft+fw_s161_ft", "final: mean of network 1 and network 2", ["single", "canon8"]),
           ("nt_s51", "ablation network without the test's sources, before fine-tuning", ["single"]),
           ("nt_s51_ft", "ablation network without the test's sources", ["single", "canon8"])]
PART = os.path.join(OUT, "partial.json")
res = json.load(open(PART)) if os.path.exists(PART) else {}
CACHE = {}       # (tag, view, set) -> posterior of one network


def post(tag, view, name, sv):
    if (tag, view, name) not in CACHE:
        if tag not in MODELS_:
            MODELS_.clear()
            MODELS_[tag] = E.load(f"runs/comp2/{tag}/best.pt")[0]
            torch.cuda.empty_cache()
        # canon8: 1 wafer x 8 views per batch (the 32 M network needs a 10 GB cuDNN workspace at 2 wafers)
        CACHE[(tag, view, name)] = E.posterior([MODELS_[tag]], sv.grids, bs=8 if view == "canon8" else 32, views=view)
    return CACHE[(tag, view, name)]


MODELS_ = {}
CHECK = os.environ.get("ABLATE_CHECK")  # e.g. "fe_s141_ft|single": recompute a stored entry and compare
todo = [(e, d, v) for e, d, vs in ENTRIES for v in vs if f"{e}|{v}" not in res]
if CHECK:
    todo.insert(0, (CHECK.split("|")[0], "check", CHECK.split("|")[1]))
for entry, desc, v in todo:
    tags = entry.split("+")
    row = {"desc": desc}
    for name, sv in SETS_EVAL.items():
        Ps = [post(t, v, name, sv) for t in tags]
        P = {k: sum(p[k] for p in Ps) / len(Ps) for k in Ps[0]}      # = engine.posterior(models, ...)
        row[name] = scores(P, sv)
    if v == "single" and len(tags) == 1 and not entry.endswith("_ft"):
        s, per, _ = E.real_score([E.load(f"runs/comp2/{entry}/best.pt")[0]], real, pri)
        row["real520"] = {"score": s, "per_question": per} if not isinstance(s, dict) else s
    key = f"{entry}|{v}" if desc != "check" else f"CHECK {entry}|{v}"
    if desc == "check":
        old = res[f"{entry}|{v}"]
        print(f"[check] {entry}|{v}: stored {old['held-out sources']['score']:.6f} / {old['training sources']['score']:.6f}, "
              f"recomputed {row['held-out sources']['score']:.6f} / {row['training sources']['score']:.6f}", flush=True)
        continue
    res[key] = row
    json.dump(res, open(PART, "w"), indent=1, default=float)
    print(f"[{entry} {v}] held-out {row['held-out sources']['score']:.4f}  training-sources "
          f"{row['training sources']['score']:.4f}" + (f"  real520 {row['real520']}" if "real520" in row else ""),
          flush=True)

with open(os.path.join(OUT, "ablation.json"), "w") as f:
    json.dump(res, f, indent=1, default=float)
print(f"[done] {time.time() - t0:.0f}s -> {OUT}/ablation.json", flush=True)
