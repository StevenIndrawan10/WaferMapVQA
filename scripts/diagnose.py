"""Where does the SetProgramNet ensemble still lose points? (fair: held-out simulated wafers only, no test, no labels)

Uses the same held-out simulated set as checkpoint selection (sources never used in training, test-like mix) and
compares, per question:

  A  heads      : the network's own answers (prior-corrected argmax, exactly what the submission uses)
  B  heads|set  : the heads when the TRUE defect set is given        -> how much is lost by getting the set wrong
  C  exec|set   : the exact generator rules (prism/comp2/rules.labels) run on the PREDICTED masks, true set given
  D  exec       : the exact rules on the predicted masks, predicted (MAP) set  -> a deployable alternative to A
plus mask quality (IoU, area-share error) and how many share-bin errors sit right on a bin boundary.

If C >> B for Q3/Q4, the masks are better than the heads: replace the heads by an (exact or soft) rule executor.
If C ~ B and both are low, perception (the masks) or the simulator is the bottleneck.

python scripts/diagnose.py runs/comp2/sp_s0_ft runs/comp2/sp_s1_ft runs/comp2/sp_s2_ft [--n 4096] [--out runs/comp2/diag]
"""
import argparse
import json
import os
import time

import _bootstrap  # noqa: F401
import numpy as np
import torch

from prism.comp.rules import SHARE_BINS
from prism.constants import TYPES
from prism.comp2 import engine as E
from prism.comp2.gen import SETS, Generator, Pool
from prism.comp2.rules import labels

FIELDS = ("count", "edge", "share", "largest")
NCLS = {"count": 4, "edge": 3, "share": 4, "largest": 9}


def bal(pred, y):
    return float(np.mean([(pred[y == c] == c).mean() for c in np.unique(y)]))


@torch.no_grad()
def raw_outputs(models, grids, bs=256):
    """Ensemble-mean marginals plus mask probabilities and per-type heads."""
    dev = E.device()
    acc = {}
    for m in models:
        m.eval()
        for s in range(0, len(grids), bs):
            g = torch.from_numpy(grids[s:s + bs].astype(np.int64)).to(dev)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                o = m(g)
            q = m.marginals(o)
            part = {**{k: v.float() for k, v in q.items()},
                    "maskp": torch.sigmoid(o["masks"].float()), "edgep": torch.sigmoid(o["edge_t"].float()),
                    "sizel": o["size"].float(), "sharep": torch.softmax(o["share_t"].float(), -1),
                    "egs": m.edge_given_set(o["edge_t"].float())}
            for k, v in part.items():
                acc.setdefault(k, []).append(v.cpu().numpy() / len(models))
    n = len(grids)
    out = {}
    per_model = len(acc["count"]) // len(models)
    for k, v in acc.items():
        out[k] = sum(np.concatenate(v[i * per_model:(i + 1) * per_model], 0) for i in range(len(models)))
        assert len(out[k]) == n
    return out


def execute(grid, masks_bool, types):
    on, fail = grid > 0, grid == 2
    ms = {TYPES[t]: masks_bool[t] & fail for t in types if (masks_bool[t] & fail).any()}
    lab = labels(on, fail, ms)
    return lab["edge"], lab["share_bin"], lab["largest"], lab["count"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--thr", type=float, default=0.5, help="mask threshold for the executor")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()
    L = [E.load(os.path.join(d, "best.pt")) for d in a.runs]
    models, cfg = [m for m, _ in L], L[0][1]["cfg"]
    part = "simval" if cfg.get("split") else "train"
    print(f"[diag] {len(models)} network(s); building {a.n} held-out simulated wafers ({part}) ...", flush=True)
    pool = Pool(cfg["wm811k"], cfg.get("split"), part, cfg.get("bg_stats"), 20000, a.seed)
    b = Generator(pool, cfg.get("count_probs", (0.08, 0.22, 0.22, 0.48)), seed=a.seed).batch(a.n)
    grids = b["grid"].numpy()
    M = b["masks"].numpy()
    y = {"count": b["count"].numpy(), "edge": b["edge"].numpy(), "share": b["share_bin"].numpy(),
         "largest": b["largest"].numpy()}
    gset = b["set"].numpy()
    area = b["area"].numpy()
    pres = b["present"].numpy() > 0.5
    priors = {k: (np.bincount(y[k], minlength=NCLS[k]) + 1) / (len(y[k]) + NCLS[k]) for k in ("count", "edge", "share")}
    print(f"[diag] wafers ready ({time.time() - t0:.0f}s); running the networks ...", flush=True)
    P = raw_outputs(models, grids)

    R = {}
    # A: heads as submitted
    A = {k: (P[k] / priors[k]).argmax(1) for k in ("count", "edge", "share")}
    A["largest"] = P["largest"].argmax(1)
    A_raw = {k: P[k].argmax(1) for k in ("count", "edge", "share")}
    # MAP set
    mapset = P["sets"].argmax(1)
    # B: heads given the true set
    Bp = {"edge": P["egs"][np.arange(a.n), gset], }
    S = np.zeros((len(SETS), 8), bool)
    for i, s in enumerate(SETS):
        S[i, list(s)] = True
    lg = np.where(S[gset], P["sizel"], -1e9)
    B_largest = np.where(S[gset].any(1), lg.argmax(1), 8)
    shp = P["sharep"][np.arange(a.n), np.minimum(B_largest, 7)]
    shp[B_largest == 8] = np.array([1, 0, 0, 0])
    B = {"edge": (Bp["edge"] / priors["edge"]).argmax(1), "share": (shp / priors["share"]).argmax(1),
         "largest": B_largest, "count": np.array([len(SETS[s]) for s in gset])}
    # C / D: exact rules on predicted masks
    mb = P["maskp"] >= a.thr
    C = {k: np.zeros(a.n, int) for k in FIELDS}
    D = {k: np.zeros(a.n, int) for k in FIELDS}
    iou, sherr = [], []
    for i in range(a.n):
        e, s, l, c = execute(grids[i], mb[i], SETS[gset[i]])
        C["edge"][i], C["share"][i], C["largest"][i], C["count"][i] = e, s, l, len(SETS[gset[i]])
        e, s, l, c = execute(grids[i], mb[i], SETS[mapset[i]])
        D["edge"][i], D["share"][i], D["largest"][i], D["count"][i] = e, s, l, len(SETS[mapset[i]])
        fail = grids[i] == 2
        nf = max(fail.sum(), 1)
        for t in SETS[gset[i]]:
            p, g = mb[i, t] & fail, M[i, t]
            iou.append((p & g).sum() / max((p | g).sum(), 1))
            sherr.append(abs(p.sum() - g.sum()) / nf)
    D["count"] = A["count"]  # the count answer itself does not come from the executor

    cnt = y["count"]
    for name, X in (("A heads (submitted)", A), ("A heads, no prior correction", {**A, **A_raw}),
                    ("B heads | true set", B), ("C exact rules on masks | true set", C),
                    ("D exact rules on masks | MAP set", D)):
        row = {k: bal(X[k], y[k]) for k in FIELDS}
        row["by_count"] = {str(c): {k: float((X[k][cnt == c] == y[k][cnt == c]).mean()) for k in FIELDS}
                           for c in range(4)}
        R[name] = row
    # true share near a bin boundary
    j = np.minimum(y["largest"], 7)
    nf = np.maximum((grids == 2).sum((1, 2)), 1)
    share_true = np.where(y["largest"] < 8, area[np.arange(a.n), j], 0.0)
    near = np.min(np.abs(share_true[:, None] - np.asarray(SHARE_BINS)[None]), 1) < 0.02
    errA = A["share"] != y["share"]
    R["mask"] = {"iou_mean": float(np.mean(iou)), "iou_median": float(np.median(iou)),
                 "area_share_abs_err_mean": float(np.mean(sherr)),
                 "set_accuracy_MAP": float((mapset == gset).mean()),
                 "set_accuracy_by_count": {str(c): float((mapset[cnt == c] == gset[cnt == c]).mean()) for c in range(4)},
                 "share_errors_within_0.02_of_a_bin_edge": float(near[errA].mean()) if errA.any() else 0.0,
                 "wafers_within_0.02_of_a_bin_edge": float(near.mean())}
    # per-type edge accuracy on present types
    et = b["edge_t"].numpy() > 0.5
    R["edge_per_type_acc_heads"] = float(((P["edgep"] > 0.5) == et)[pres].mean())

    print(f"\n[diag] held-out simulated wafers, n={a.n}, count mix {np.bincount(cnt, minlength=4) / a.n}")
    print(f"{'':38s} {'Q1 count':>9s} {'Q3 edge':>9s} {'Q4 share':>9s} {'Q5 largest':>10s}")
    for name in [k for k in R if k[0] in "ABCD"]:
        r = R[name]
        print(f"{name:38s} {r['count']:9.4f} {r['edge']:9.4f} {r['share']:9.4f} {r['largest']:10.4f}")
    print("\n[diag] plain accuracy by true defect count (edge / share):")
    for name in [k for k in R if k[0] in "ABCD"]:
        bc = R[name]["by_count"]
        print(f"  {name:38s} " + "  ".join(f"{c}: {bc[c]['edge']:.3f}/{bc[c]['share']:.3f}" for c in "0123"))
    m = R["mask"]
    print(f"\n[diag] masks: IoU mean {m['iou_mean']:.3f} median {m['iou_median']:.3f}; |area share error| "
          f"{m['area_share_abs_err_mean']:.3f}; MAP set accuracy {m['set_accuracy_MAP']:.3f} by count "
          + " ".join(f"{c}:{v:.3f}" for c, v in m["set_accuracy_by_count"].items()))
    print(f"[diag] share-bin errors within 0.02 of a bin edge: {100 * m['share_errors_within_0.02_of_a_bin_edge']:.1f}% "
          f"(all wafers: {100 * m['wafers_within_0.02_of_a_bin_edge']:.1f}%); per-type edge accuracy of the heads "
          f"{R['edge_per_type_acc_heads']:.3f}")
    # which sets are confused: per-type misses / false alarms, top-k recall, most common (true -> predicted) pairs
    pp = S[mapset]
    print("\n[diag] per-type presence errors of the MAP set (miss = present but not predicted):")
    conf = {}
    for t, name in enumerate(TYPES):
        miss = float((~pp[pres[:, t], t]).mean()) if pres[:, t].any() else 0.0
        fa = float(pp[~pres[:, t], t].mean())
        conf[name] = {"n_present": int(pres[:, t].sum()), "miss": miss, "false_alarm": fa}
        print(f"  {name:10s} present {pres[:, t].sum():5d}  miss {100 * miss:5.1f}%  false alarm {100 * fa:5.1f}%")
    order = np.argsort(-P["sets"], 1)
    topk = {k: float((order[:, :k] == gset[:, None]).any(1).mean()) for k in (1, 2, 3, 5)}
    print("[diag] true set within the top-k of the set posterior: " + "  ".join(f"top-{k} {v:.3f}" for k, v in topk.items()))
    pairs = {}
    for g, p in zip(gset, mapset):
        if g != p:
            gs, ps_ = set(SETS[g]), set(SETS[p])
            key = "missed " + "+".join(TYPES[i] for i in sorted(gs - ps_)) + " | added " + "+".join(TYPES[i] for i in sorted(ps_ - gs))
            pairs[key] = pairs.get(key, 0) + 1
    top = sorted(pairs.items(), key=lambda kv: -kv[1])[:15]
    print(f"[diag] most common set errors ({int((gset != mapset).sum())} wrong sets of {a.n}):")
    for k, v in top:
        print(f"  {v:4d}  {k}")
    R["confusion"] = {"per_type": conf, "topk": topk, "set_errors": dict(top)}
    out = a.out or os.path.join(os.path.dirname(a.runs[0].rstrip("/\\")), "diag")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "diagnose.json"), "w") as f:
        json.dump(R, f, indent=1)
    print(f"[diag] done in {time.time() - t0:.0f}s -> {out}/diagnose.json")


if __name__ == "__main__":
    main()
