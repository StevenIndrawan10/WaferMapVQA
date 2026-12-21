"""External validation on MixedWM38 (Wang et al., IEEE TSM 2020): a public mixed-type wafer dataset from a different
fab (partly GAN-balanced), never used for training or model selection.

python scripts/external_mixedwm38.py convert   # 52x52 maps -> 40x40 grids (same resize40 as WM-811K) + labels
python scripts/external_mixedwm38.py net --config configs/comp2_5090.yaml --tags fe_s141_ft fw_s161_ft --priors runs/comp2/out_ensemble_d4/eval.json \
       --out runs/ext/mixed_fe_s141_ft+fw_s161_ft.npz                                                            # network posteriors
python scripts/external_mixedwm38.py score --net runs/ext/mixed_fe_s141_ft+fw_s161_ft.npz

Only questions whose answer follows from MixedWM38's image-level labels are scored: Q1 (number of pattern types),
Q2 (competition-style: three listed types, which one is present / none), the exact defect set, and the largest pattern
(what Q5 asks about) on wafers with 0 or 1 pattern. Q3/Q4 need per-pattern die masks, which MixedWM38 does not have.
Four-type wafers (4 classes) are outside the competition's 0-3 range and are reported separately.
"""
import argparse
import json
import os
import time

import _bootstrap  # noqa: F401
import numpy as np

from prism.comp.rules import resize40
from prism.comp2.gen import SET_ID, SETS
from prism.constants import TYPES

SRC = "external/mixedwm38/Wafer_Map_Datasets.npz"
GRIDS = "external/mixedwm38/mixed40.npz"
# MixedWM38 one-hot order (C2..C9, README of github.com/Junliangwangdhu/WaferMap; checked on the data: index 5 is
# the near-full class, 83 % failing dies, index 7 the random class)
WM38_ORDER = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Scratch", "Random"]


def convert(a):
    z = np.load(SRC)
    X, Y = z["arr_0"], z["arr_1"]
    X = np.where(X >= 2, 2, X)                      # 105 wafers carry a few dies coded 3: count them as failing
    grids = np.stack([resize40(x) for x in X]).astype(np.int8)
    present = np.zeros((len(Y), len(TYPES)), bool)
    for j, t in enumerate(WM38_ORDER):
        present[:, TYPES.index(t)] = Y[:, j] == 1
    sid = np.array([SET_ID.get(tuple(np.nonzero(p)[0]), -1) for p in present])
    cls = np.unique(present, axis=0, return_inverse=True)[1].ravel()
    np.savez_compressed(GRIDS, grids=grids, present=present, set_id=sid, cls=cls)
    print(f"[convert] {len(grids)} wafers, {len(np.unique(cls))} classes, in the competition's set space "
          f"{(sid >= 0).sum()}, four-type {(present.sum(1) == 4).sum()} -> {GRIDS}")


def net(a):
    import torch
    import yaml
    from prism.comp2 import engine as E
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    models = [E.load(os.path.join(cfg["work_dir"], t, "best.pt"))[0] for t in a.tags]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    P = E.posterior(models, np.load(GRIDS)["grids"], views=a.views)
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    with open(a.priors) as f:
        pri = json.load(f)["priors"]
    np.savez(a.out, **P, **{"prior_" + k: np.asarray(v) for k, v in pri.items()})
    print(f"[net] {'+'.join(a.tags)}: {len(P['count'])} wafers in {time.time() - t0:.0f}s, peak GPU {peak:.2f} GB "
          f"-> {a.out}")


def score(a):
    from prism.comp.data import Question
    from prism.comp.rules import load_cause_sheet
    from prism.comp2.engine import decide, make_q2
    z = np.load(GRIDS)
    present, sid, cls = z["present"], z["set_id"], z["cls"]
    N = np.load(a.net)
    P = {k: N[k] for k in N.files if not k.startswith("prior_")}
    pri = {k[6:]: N[k] for k in N.files if k.startswith("prior_")}
    pri["sheet"] = load_cause_sheet("data/cause_reference_sheet.csv")
    keep = np.ones(len(present), bool)
    COUNT = ["0", "1", "2", "3"]
    r = np.random.default_rng(0)
    rows = []
    for i in np.nonzero(keep)[0]:
        k = int(present[i].sum())
        row = {"cls": int(cls[i]), "k": k}
        p = {key: v[i] for key, v in P.items()}
        if k <= 3:
            qs = {"Q1": Question(0, "Q1", dict(zip("ABCD", COUNT)))}
            sel, ans = make_q2(present[i], r)
            opts = [TYPES[j] for j in sel] + ["None of these three patterns"]     # decide() ignores option order
            qs["Q2"] = Question(0, "Q2", dict(zip("ABCD", opts)))
            d = decide(qs, p, pri)
            row["Q1"] = qs["Q1"].options[d["Q1"]] == COUNT[k]
            row["Q2"] = qs["Q2"].options[d["Q2"]] == opts[ans]
            row["set"] = int(np.argmax(p["sets"])) == int(sid[i])
        if k <= 1:
            j = int(np.nonzero(present[i])[0][0]) if k else 8
            row["largest"] = int(np.argmax(p["largest"])) == j
        rows.append(row)

    def summ(rs):
        out = {}
        for q in ("Q1", "Q2", "set", "largest"):
            v = [x[q] for x in rs if q in x]
            # per-class mean, so the 38 classes count equally (MixedWM38 is class-balanced by construction)
            byc = {}
            for x in rs:
                if q in x:
                    byc.setdefault(x["cls"], []).append(x[q])
            out[q] = (float(np.mean([np.mean(b) for b in byc.values()])) if byc else None, len(v))
        return out

    res = {"all": summ(rows), "by_types": {k: summ([x for x in rows if x["k"] == k]) for k in range(5)},
           "wafers": len(rows)}
    print(f"[score] {a.net}: {len(rows)} wafers")
    for name, s in [("all (0-3 types)", res["all"])] + [(f"{k} types", res["by_types"][k]) for k in range(5)]:
        print(f"  {name:16s} " + " ".join(f"{q}={v:.3f}({n})" if v is not None else f"{q}=  -  " for q, (v, n) in s.items()))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["convert", "net", "score"])
    ap.add_argument("--config")
    ap.add_argument("--tags", nargs="*")
    ap.add_argument("--priors")
    ap.add_argument("--net")
    ap.add_argument("--json")
    ap.add_argument("--views", default="single", choices=["single", "canon8"])
    ap.add_argument("--out")
    a = ap.parse_args()
    {"convert": convert, "net": net, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
