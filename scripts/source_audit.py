"""Leakage audit: which WM-811K wafers were the defect sources of the certified wafers, and are they in the clean
training split (runs/comp2/split.npz 'train') or in the held-out set ('simval')? Reads no labels and changes no
prediction; it only tells how much a network trained on a given pool could have memorised.

  python scripts/source_audit.py --split test --cert runs/comp2/retrieval_test_all.npz --unlab external/wm811k/unlab40.npz
"""
import argparse
import json

import _bootstrap  # noqa: F401
import numpy as np

from prism.comp.data import load_split
from prism.comp2.gen import MAX_DIM
from retrieve import KEYS, Library, explain, facts

ap = argparse.ArgumentParser()
ap.add_argument("--wm", default="external/wm811k/wm811k.npz")
ap.add_argument("--root", default="data")
ap.add_argument("--split", nargs="+", default=["test"])
ap.add_argument("--cert", required=True, help="certified ids (npz from retrieve.py / merge_retrieval.py)")
ap.add_argument("--unlab", default=None)
ap.add_argument("--pool", default="runs/comp2/split.npz")
ap.add_argument("--out", default=None)
a = ap.parse_args()
L = Library(a.wm, MAX_DIM, a.unlab)                         # same library as retrieve.py
z = np.load(a.pool)
train, held = set(z["train"].tolist()), set(z["simval"].tolist())
cert = set(str(i) for i in np.load(a.cert)["ids"])
W = [w for s in a.split for w in load_split(a.root, s) if w.image_id in cert]
passes = [dict(), dict(top=20000, tol=0.3, max_nodes=100000), dict(top=200000, tol=0.0, max_nodes=1000000)]
rows = []
for n, w in enumerate(W):
    for kw in passes:
        S = explain(L, w.grid, with_src=True, **kw)
        if S:
            break
    F = [facts(w.grid, m) for m, _ in S]
    agree = bool(F) and all(all(f[k] == F[0][k] for k in KEYS) for f in F)
    src = sorted({i for _, s in S for i in s})
    on, f = (w.grid > 0), (w.grid == 2).ravel()
    r = L.N.get(np.packbits(on.ravel()).tobytes())
    rows_bg = np.unpackbits(L.F[r[0]:r[1]], 1)[:, :f.size].astype(bool) if r else np.zeros((0, f.size), bool)
    bg = set()
    for m, _ in S:                                             # every labelled normal view that completes this explanation
        u = np.zeros_like(f)
        for q in m.values():
            u |= q.ravel()
        res = f & ~u
        hit = ~(rows_bg & ~f).any(1) & ~(res & ~rows_bg).any(1)
        bg |= {int(L.GI[j]) for j in L.src[r[0]:r[1]][hit] if j < L.n_lab}
    rows.append({"id": w.image_id, "agree": agree, "src": src, "bg": sorted(bg),
                 "all_held": bool(src) and all(i in held for i in src),
                 "any_held": any(i in held for i in src), "all_train": bool(src) and all(i in train for i in src)})
    if (n + 1) % 100 == 0:
        print(f"[audit] {n + 1}/{len(W)}", flush=True)
R = [r for r in rows if r["src"]]
nsrc = sorted({i for r in R for i in r["src"]})
summary = {"wafers": len(rows), "with_pattern_sources": len(R),
           "all_sources_held_out": sum(r["all_held"] for r in R), "some_source_held_out": sum(r["any_held"] for r in R),
           "all_sources_in_clean_train": sum(r["all_train"] for r in R),
           "distinct_sources": len(nsrc), "distinct_in_held_out": sum(i in held for i in nsrc),
           "distinct_in_clean_train": sum(i in train for i in nsrc), "held_out_set_size": len(held),
           "background_sources": len({i for r in rows for i in r["bg"]}),
           "background_sources_in_clean_train": len({i for r in rows for i in r["bg"]} & train)}
print("[audit]", json.dumps(summary))
if a.out:
    json.dump({"summary": summary, "rows": rows}, open(a.out, "w"), indent=0)
