"""Leak-free protocol. Finds the WM-811K wafers that the LABELLED competition wafers (train + examples) were
built from and removes them from the training pool. Test images are never read here.

pools written to runs/comp2/split.npz (index arrays into wm811k.npz):
  train    used to generate training wafers
  simval   wafers never used in training (sources of labelled wafers + random whole lots): generates the simulated
           validation set used for checkpoint selection and decision priors
The 520 real labelled wafers are then only used for reporting.
"""
import argparse, json, os
import _bootstrap  # noqa: F401
import numpy as np
import torch
from prism.comp import rules as RL
from prism.comp2 import rules as R2
from prism.comp.data import load_split
from prism.constants import TYPES
from prism.geometry import D4, apply_grid, apply_torch

ap = argparse.ArgumentParser()
ap.add_argument("--wm", default="external/wm811k/wm811k.npz")
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="runs/comp2")
ap.add_argument("--extra_lots", type=float, default=0.03)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
sheet = RL.load_cause_sheet(os.path.join(a.data, "cause_reference_sheet.csv"))
W = load_split(a.data, "train") + load_split(a.data, "examples")
L = [w.label(sheet) for w in W]
z = np.load(a.wm, allow_pickle=True)
grids, label, lot = z["grids"], z["label"], z["lot"]
none_i, def_i = np.nonzero(label == "none")[0], np.nonzero(label != "none")[0]
ok_dim = np.array([max(g.shape) <= 52 for g in grids])      # no source or background is larger
none_i, def_i = none_i[ok_dim[none_i]], def_i[ok_dim[def_i]]

# backgrounds: same on-die mask, failing dies a subset; keep the largest (ties kept)
by = {}
for i, w in enumerate(W):
    for t in D4:
        g = apply_grid(w.grid, t)
        by.setdefault((g > 0).tobytes(), []).append((i, g == 2))
best = {}
for k in none_i:
    r = RL.resize40(grids[k])
    f = r == 2
    for i, c in by.get((r > 0).tobytes(), []):
        if not (f & ~c).any():
            n = int(f.sum())
            if n > best.get(i, (-1, []))[0]:
                best[i] = (n, [k])
            elif n == best[i][0]:
                best[i][1].append(k)
bg = set(int(k) for n, ks in best.values() for k in ks[:20])
print(f"[split] backgrounds found for {len(best)}/{len(W)} labelled wafers")

# defect sources: extracted pattern (clipped to the dies) fully inside the failing dies
R = np.stack([R2.native_pattern40(grids[k], str(label[k])) for k in def_i])
P = torch.from_numpy(R).to(dev).float()
cls = np.array([TYPES.index(str(label[k])) for k in def_i])
src, n_exact, n_fallback, dec = set(), 0, 0, {}


def covers(res, C, depth, limit=400):
    """all index tuples (<= depth) of rows of C whose union covers every die of res (branch on the rarest die)."""
    out = []
    nodes = [0]

    def rec(r, d, chosen):
        nodes[0] += 1
        if len(out) >= limit or nodes[0] > 20000:
            return
        if not r.any():
            out.append(tuple(chosen)); return
        if d == 0:
            return
        cnt = C[:, r].sum(0)
        k = int(np.argmin(cnt))
        if cnt[k] == 0:
            return
        px = np.nonzero(r)[0][k]
        for j in np.nonzero(C[:, px])[0]:
            rec(r & ~C[j], d - 1, chosen + [j])
    rec(res, depth, [])
    return out


for i, (w, l) in enumerate(zip(W, L)):
    if i % 50 == 0:
        print('[split] wafer', i, flush=True)
    if l["count"] == 0 or i not in best:
        continue
    on = torch.from_numpy(w.grid > 0).to(dev).float().flatten()
    fl = torch.from_numpy(w.grid == 2).to(dev).float().flatten()
    fails = (w.grid == 2).flatten()
    bgm = np.zeros_like(fails)
    g40 = RL.resize40(grids[best[i][1][0]])
    for t in D4:                               # orientation in which the background is a subset
        m = apply_grid(g40, t)
        if ((m > 0) == (w.grid > 0)).all() and not ((m == 2).flatten() & ~fails).any():
            bgm = (m == 2).flatten(); break
    resid = torch.from_numpy((fails & ~bgm).astype(np.float32)).to(dev)
    rows, ids = [], []
    won, wfl = w.grid > 0, w.grid == 2
    absent = [TYPES.index(t) for t, v in l["present"].items() if v == 0]
    np_tol = torch.from_numpy(np.where(np.isin(cls, [TYPES.index(t) for t in RL.KEEP_ALL]), 0.5, 21.5)).to(dev)
    for t in D4:
        v = apply_torch(P, t).reshape(len(P), -1)
        tot, hitn = v @ on, v @ fl
        # pieces under 8 dies may be dropped by the clip filter, so allow some misses, then check exactly
        ok = (tot - hitn < np_tol) & (hitn >= 8)
        if l["count"] == 1:
            ok &= v @ resid > resid.sum() - 0.5      # one pattern must explain everything
        ok &= ~(torch.from_numpy(np.isin(cls, absent)).to(dev))
        h = torch.nonzero(ok).flatten().cpu().numpy()
        for j in h:
            c = str(label[def_i[j]])
            m = R2.place(apply_grid(R[j], t), c, won)
            if m.any() and not (m & ~wfl).any():
                rows.append(m.ravel()); ids.append(int(j))
    C, ids = np.array(rows).reshape(len(rows), 1600), np.array(ids, int)
    cv = covers(fails & ~bgm, C, l["count"]) if len(C) else []
    cv = [c for c in cv if len(set(cls[ids[list(c)]])) == len(c)]
    if cv:
        n_exact += 1
        dec[w.image_id] = [[(int(def_i[ids[j]]), C[j].reshape(40, 40)) for j in c] for c in cv[:30]]
        if len(cv) > 30:   # ambiguous: keep the covers with the largest patterns
            cv = sorted(cv, key=lambda c: -min(C[j].sum() for j in c))[:30]
        src |= {int(def_i[ids[j]]) for c in cv for j in c}
    else:
        n_fallback += 1
        for c in set(cls[ids].tolist()):
            cc = np.nonzero(cls[ids] == c)[0]
            src |= {int(def_i[ids[j]]) for j in cc[np.argsort(-C[cc].sum(1))][:2]}
print(f"[split] exact decompositions {n_exact}, fallback {n_fallback}")
from collections import Counter
for k in (1, 2, 3):
    print(f"[split] {k}-type: exact", sum(L[i]["count"] == k and W[i].image_id in dec for i in range(len(W))), "of",
          sum(l["count"] == k for l in L))
q3 = q4 = q5 = n = 0
combos = Counter()
for w, l in zip(W, L):
    cs = dec.get(w.image_id, [])
    best_c = [r for r in (R2.labels(w.grid > 0, w.grid == 2, {str(label[j]): mm for j, mm in c}) for c in cs)]
    if not best_c:
        continue
    n += 1
    q3 += any(r["edge"] == l["edge"] for r in best_c); q4 += any(r["share_bin"] == l["share_bin"] for r in best_c)
    both = [r for r in best_c if r["edge"] == l["edge"] and r["share_bin"] == l["share_bin"]]
    if l["count"] > 1 and both and all((b["present"] == both[0]["present"]).all() for b in both):
        combos["+".join(t for t, p in zip(TYPES, both[0]["present"]) if p)] += 1
print(f"[rules] on {n} decomposed wafers: Q3 {q3 / n:.4f}  Q4 {q4 / n:.4f}")
print("[rules] unambiguous multi-type combinations:", dict(combos.most_common()))
m = np.zeros(len(label), bool)
m[sorted(bg)] = True
m[sorted(src)] = True
rng = np.random.default_rng(0)
lots = sorted(set(lot))
m |= np.isin(lot, rng.choice(lots, int(a.extra_lots * len(lots)), replace=False))
keep_cls = {t: (int(((label == t) & ~m).sum()), int(((label == t) & m).sum())) for t in ["none"] + TYPES}
print("[split] class: (train pool, held out)", keep_cls)
np.savez_compressed(os.path.join(a.out, "split.npz"), train=np.nonzero(~m)[0], simval=np.nonzero(m)[0])
json.dump({"n_exact": n_exact, "n_fallback": n_fallback, "bg": len(bg), "src": len(src), "per_class": keep_cls},
          open(os.path.join(a.out, "split.json"), "w"), indent=1)
