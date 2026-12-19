"""External validation on MixedWM38 (Wang et al., IEEE TSM 2020): a public mixed-type wafer dataset from a different
fab (partly GAN-balanced), never used for training, retrieval libraries or model selection.

python scripts/external_mixedwm38.py convert   # 52x52 maps -> 40x40 grids (same resize40 as WM-811K) + labels
python scripts/external_mixedwm38.py retrieve --out runs/ext/mixed_retrieval.npz [--unlab ...]   # hybrid, step 1
python scripts/external_mixedwm38.py net --config CFG --tags fe_s141_ft --priors runs/comp2/final8_exact/eval.json \
       --out runs/ext/mixed_net_fe.npz                                                            # network posteriors
python scripts/external_mixedwm38.py score --net runs/ext/mixed_net_fe.npz [--retrieval runs/ext/mixed_retrieval.npz]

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


def retrieve(a):
    from retrieve import KEYS, Library, explain, facts
    from prism.comp2.gen import MAX_DIM
    z = np.load(GRIDS)
    grids = z["grids"]
    idx = np.arange(len(grids))
    if a.per_class:
        r = np.random.default_rng(0)
        idx = np.sort(np.concatenate([r.choice(np.nonzero(z["cls"] == c)[0], min(a.per_class, (z["cls"] == c).sum()),
                                               replace=False) for c in np.unique(z["cls"])]))
    L = Library(a.wm, MAX_DIM, a.unlab)
    res, nsol, t0 = {}, {}, time.time()
    passes = [dict(top=1500, tol=0.5, max_nodes=20000), dict(top=20000, tol=0.3, max_nodes=100000)]
    if a.unlab:
        passes.append(dict(top=200000, tol=0.0, max_nodes=1000000))
    for n, i in enumerate(idx):
        for p in passes:                            # the same three passes as the Kaggle hybrid, stop at the first hit
            S = explain(L, grids[i], **p)
            if S:
                break
        F = [facts(grids[i], m) for m in S]
        nsol[int(i)] = len(S)
        if F and all(all(f[k] == F[0][k] for k in KEYS) for f in F):
            res[int(i)] = F[0]
        if (n + 1) % 200 == 0:
            print(f"[retrieve] {n + 1}/{len(idx)} certified {len(res)} ({time.time() - t0:.0f}s)", flush=True)
    ids = sorted(res)
    np.savez(a.out, checked=idx, ids=np.array(ids, int), **{k: np.array([res[i][k] for i in ids]) for k in KEYS},
             present=np.array([res[i]["present"] for i in ids]).reshape(len(ids), len(TYPES)),
             nsol=np.array([nsol[int(i)] for i in idx]))
    print(f"[retrieve] certified {len(ids)}/{len(idx)}; any exact explanation {sum(v > 0 for v in nsol.values())} "
          f"({time.time() - t0:.0f}s) -> {a.out}")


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
    P = E.posterior(models, np.load(GRIDS)["grids"])
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    with open(a.priors) as f:
        pri = json.load(f)["priors"]
    np.savez(a.out, **P, **{"prior_" + k: np.asarray(v) for k, v in pri.items()})
    print(f"[net] {'+'.join(a.tags)}: {len(P['count'])} wafers in {time.time() - t0:.0f}s, peak GPU {peak:.2f} GB "
          f"-> {a.out}")


def score(a):
    from retrieve import onehot
    from prism.comp.data import Question
    from prism.comp.rules import load_cause_sheet
    from prism.comp2.engine import decide, make_q2
    z = np.load(GRIDS)
    present, sid, cls = z["present"], z["set_id"], z["cls"]
    N = np.load(a.net)
    P = {k: N[k] for k in N.files if not k.startswith("prior_")}
    pri = {k[6:]: N[k] for k in N.files if k.startswith("prior_")}
    pri["sheet"] = load_cause_sheet("data/cause_reference_sheet.csv")
    cert = np.zeros(len(present), bool)
    if a.retrieval:
        R = np.load(a.retrieval)
        keep = np.isin(np.arange(len(present)), R["checked"])
        for n, i in enumerate(R["ids"]):
            lab = {k: R[k][n] for k in ("count", "edge", "share_bin", "set", "largest")}
            lab["present"] = R["present"][n]
            for k, v in onehot(lab).items():
                if k in P:
                    P[k][i] = v
            cert[i] = True
    else:
        keep = np.ones(len(present), bool)
    COUNT = ["0", "1", "2", "3"]
    r = np.random.default_rng(0)
    rows = []
    for i in np.nonzero(keep)[0]:
        k = int(present[i].sum())
        row = {"cls": int(cls[i]), "k": k, "cert": bool(cert[i])}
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
           "certified": int(sum(x["cert"] for x in rows)), "wafers": len(rows)}
    if a.retrieval:
        res["certified_only"] = summ([x for x in rows if x["cert"]])
    print(f"[score] {a.net}{' + ' + a.retrieval if a.retrieval else ''}: {len(rows)} wafers, "
          f"certified by retrieval {res['certified']}")
    for name, s in [("all (0-3 types)", res["all"])] + [(f"{k} types", res["by_types"][k]) for k in range(5)]:
        print(f"  {name:16s} " + " ".join(f"{q}={v:.3f}({n})" if v is not None else f"{q}=  -  " for q, (v, n) in s.items()))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["convert", "retrieve", "net", "score"])
    ap.add_argument("--wm", default="external/wm811k/wm811k.npz")
    ap.add_argument("--unlab", default=None)
    ap.add_argument("--per_class", type=int, default=0, help="retrieve: this many wafers per class (0 = all)")
    ap.add_argument("--config")
    ap.add_argument("--tags", nargs="*")
    ap.add_argument("--priors")
    ap.add_argument("--net")
    ap.add_argument("--retrieval")
    ap.add_argument("--json")
    ap.add_argument("--out")
    a = ap.parse_args()
    {"convert": convert, "retrieve": retrieve, "net": net, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
