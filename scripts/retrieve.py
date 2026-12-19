"""Verified source retrieval ("inverse generator"): explain each wafer EXACTLY as
    D4(resize40(normal)) OR place(D4(resize40(pattern_1)), ...)      (prism/comp2/rules.py, the host's process)
using only the public WM-811K pool (allowed external data, rule 5). A wafer is 'solved' only if the reconstruction
equals the image die for die and every exact explanation found gives the same answers; otherwise it is left to the
network. No test labels, no training on test images.

  python scripts/retrieve.py --split train examples        # coverage / accuracy on the 520 labelled wafers
  python scripts/retrieve.py --split test --out runs/comp2/retrieval_test.npz
"""
import argparse
import itertools
import os
import time

import _bootstrap  # noqa: F401
import numpy as np
import torch

from prism.comp.data import load_split
from prism.comp.rules import KEEP_ALL, resize40
from prism.comp2.gen import MAX_DIM, MIN_AREA, SETS, SET_ID, SOLO, Generator
from prism.comp2.rules import labels, native_pattern, place
from prism.constants import TYPES
from prism.geometry import D4, apply_grid


class Library:
    def __init__(self, wm, pat_max=10**6, unlab=None, keep=None, bg_max=MAX_DIM):
        t0 = time.time()
        z = np.load(wm, allow_pickle=True)
        grids, lab = z["grids"], z["label"]
        ok = np.array([max(g.shape) <= bg_max for g in grids])
        if keep is not None:                                   # restrict the library to these WM-811K indices
            m = np.zeros(len(grids), bool); m[keep] = True; ok &= m
        else:
            m = np.ones(len(grids), bool)
        # patterns: every labelled source x 8 views, as 40x40 bool (before clipping to the target wafer)
        P, PT, PI = [], [], []
        okp = np.array([max(g.shape) <= pat_max for g in grids]) & m
        for i in np.nonzero(okp & (lab != "none"))[0]:
            t = str(lab[i])
            if t not in TYPES:
                continue
            p = resize40(native_pattern(grids[i], t))
            seen = set()
            for d in D4:
                q = apply_grid(p, d)
                k = q.tobytes()
                if k in seen:
                    continue
                seen.add(k)
                P.append(q); PT.append(TYPES.index(t)); PI.append(i)
        self.P = np.stack(P).astype(bool)
        self.PT, self.PI = np.array(PT), np.array(PI)
        # backgrounds: every D4 view of every labelled-normal (and optionally unlabelled) wafer, grouped by its 'on'
        # mask (adding patterns never changes it); fail masks bit-packed
        self.GI = np.nonzero(ok & (lab == "none"))[0]               # WM-811K index of each labelled normal background
        G = [resize40(grids[i]) for i in self.GI]
        G = np.stack(G).astype(np.uint8)
        self.n_lab = len(G)
        del P, z, grids                                            # free the raw WM-811K arrays early
        if unlab:
            G = np.concatenate([G, np.load(unlab)["grids"]])
        # same arrays as stacking every D4 view and sorting, built in place in chunks (peak RAM ~4.3 GB instead of
        # ~7 GB with the unlabelled backgrounds, so it fits an 8 GB container)
        n, nb, CH = len(G), (G.shape[1] * G.shape[2] + 7) // 8, 65536
        on = np.empty((len(D4) * n, nb), np.uint8)
        fl = np.empty((len(D4) * n, nb), np.uint8)
        for v, d in enumerate(D4):
            for a in range(0, n, CH):
                h = apply_grid(G[a:a + CH], d).reshape(min(CH, n - a), -1)
                on[v * n + a:v * n + a + len(h)] = np.packbits(h > 0, 1)
                fl[v * n + a:v * n + a + len(h)] = np.packbits(h == 2, 1)
        del G, h
        self.src = np.tile(np.arange(n), len(D4))
        _, inv = np.unique(on.view(np.dtype((np.void, on.shape[1]))).ravel(), return_inverse=True)
        inv = inv.ravel()
        o = np.argsort(inv, kind="stable")
        self.F, self.src = fl[o], self.src[o]
        del fl
        cuts = np.r_[0, np.nonzero(np.diff(inv[o]))[0] + 1, len(o)]
        self.N = {on[o[a]].tobytes(): (a, b) for a, b in zip(cuts[:-1], cuts[1:])}
        del on, o, inv
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.A = torch.from_numpy(self.P.reshape(len(self.P), -1)).to(self.dev, torch.float16)
        print(f"[lib] {len(self.P)} pattern views, {len(self.F)} background views "
              f"({len(self.N)} wafer outlines) in {time.time() - t0:.0f}s", flush=True)


def candidates(L, on, fail, tol=0.5, top=1500):
    o = torch.from_numpy(on.ravel()).to(L.dev, torch.float16)
    f = torch.from_numpy(fail.ravel()).to(L.dev, torch.float16)
    s_on, s_in = (L.A @ o).float(), (L.A @ f).float()
    ok = (s_on >= MIN_AREA) & (s_in >= tol * s_on)
    idx = torch.nonzero(ok).squeeze(1)
    key = (s_on[idx] - s_in[idx]) * 64 - s_in[idx]            # nearly contained first, then larger
    idx = idx[torch.argsort(key)][:top].cpu().numpy()
    out, seen = [], set()
    for j in idx:
        t = TYPES[L.PT[j]]
        m = place(L.P[j], t, on)
        k = (int(L.PT[j]), m.tobytes())
        if m.sum() >= MIN_AREA and not (m & ~fail).any() and k not in seen:
            seen.add(k)
            out.append((int(L.PT[j]), m, int(j)))
    return out


def explain(L, grid, max_sol=40, max_nodes=20000, top=1500, tol=0.5, with_src=False):
    """All exact explanations (type set, masks) found for one 40x40 grid: fail == bg OR m1 OR ... (<= 3 patterns),
    bg a normal-wafer view with the same outline. Branches on the most constrained uncovered die."""
    on, fail = grid > 0, grid == 2
    r = L.N.get(np.packbits(on.ravel()).tobytes())
    if r is None:
        return []
    f = fail.ravel()
    B = np.unique(np.unpackbits(L.F[r[0]:r[1]], 1)[:, :f.size].astype(bool), axis=0)
    B = B[~(B & ~f).any(1)]                                    # backgrounds whose failing dies all fail here
    if not len(B):
        return []
    Bu = B.astype(np.float32)

    def bg_ok(res):                                            # some background contains every remaining die
        n = res.sum()
        return n == 0 or bool(((Bu @ res.astype(np.float32)) >= n - 0.5).any())

    C = candidates(L, on, fail, tol, top)
    CM = np.stack([m.ravel() for _, m, _ in C]) if C else np.zeros((0, f.size), bool)
    ncand = CM.sum(0)
    nbg = B.sum(0)
    sols, keys, nodes = [], set(), [0]

    def dfs(chosen, u):
        nodes[0] += 1
        if len(sols) >= max_sol or nodes[0] > max_nodes:
            return
        res = f & ~u
        if bg_ok(res):
            types = [C[c][0] for c in chosen]
            if len(types) <= 1 or not any(TYPES[t] in SOLO for t in types):
                masks = {TYPES[C[c][0]]: C[c][1] for c in chosen}
                k = "|".join(sorted(f"{t}:{hash(m.tobytes())}" for t, m in masks.items()))
                if Generator.visible(masks) and k not in keys:
                    keys.add(k); sols.append((masks, [int(L.PI[C[c][2]]) for c in chosen]) if with_src else masks)
            return
        if len(chosen) == 3:
            return
        d = np.nonzero(res & (ncand > 0))[0]
        if not len(d):
            return
        d = d[np.lexsort((ncand[d], nbg[d]))[0]]               # die least explained by backgrounds, fewest options
        used = {C[c][0] for c in chosen}
        for c in np.nonzero(CM[:, d])[0]:
            if C[c][0] not in used:
                dfs(chosen + [c], u | CM[c])

    dfs([], np.zeros_like(f))
    return sols


def facts(grid, masks):
    on, fail = grid > 0, grid == 2
    lab = labels(on, fail, masks)
    lab["set"] = SET_ID[tuple(sorted(TYPES.index(t) for t in masks))]
    return lab


def onehot(lab):
    P = {"count": np.eye(4)[lab["count"]], "edge": np.eye(3)[lab["edge"]], "share": np.eye(4)[lab["share_bin"]],
         "sets": np.eye(len(SETS))[lab["set"]], "largest": np.eye(9)[lab["largest"]],
         "presence": lab["present"].astype(np.float32)}
    return {k: v.astype(np.float32) for k, v in P.items()}


KEYS = ("count", "edge", "share_bin", "set", "largest")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", default="external/wm811k/wm811k.npz")
    ap.add_argument("--root", default="data")
    ap.add_argument("--split", nargs="+", default=["train", "examples"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--unlab", default=None, help="npz from scripts/extract_unlabelled.py (extra backgrounds)")
    ap.add_argument("--bg_max", type=int, default=MAX_DIM, help="largest normal source wafer side for backgrounds")
    ap.add_argument("--only", default=None, help="npz from an earlier --out: skip the wafers it already solved")
    ap.add_argument("--retry_top", type=int, default=0, help="second pass on unexplained wafers with this many candidates")
    ap.add_argument("--pat_max", type=int, default=MAX_DIM, help="largest source wafer side for patterns")
    ap.add_argument("--top", type=int, default=1500, help="first pass: candidate patterns checked exactly")
    ap.add_argument("--tol", type=float, default=0.5, help="first pass: prefilter, share of a candidate's dies failing")
    ap.add_argument("--max_nodes", type=int, default=20000, help="first pass: search nodes per wafer")
    a = ap.parse_args()
    L = Library(a.wm, a.pat_max, a.unlab, bg_max=a.bg_max)
    W = [w for s in a.split for w in load_split(a.root, s)]
    if a.only:
        done = set(str(i) for i in np.load(a.only)["ids"])
        W = [w for w in W if w.image_id not in done]
    t0 = time.time()
    res, nsol = {}, {}
    for n, w in enumerate(W):
        S = explain(L, w.grid, top=a.top, tol=a.tol, max_nodes=a.max_nodes)
        F = [facts(w.grid, m) for m in S]
        nsol[w.image_id] = len(S)
        if F and all(all(f[k] == F[0][k] for k in KEYS) for f in F):
            res[w.image_id] = F[0]
        if (n + 1) % 100 == 0:
            print(f"[retrieve] {n + 1}/{len(W)} solved {len(res)} ({time.time() - t0:.0f}s)", flush=True)
    if a.retry_top:                                            # second pass, wider search, unexplained wafers only
        t0 = time.time()
        for w in W:
            if nsol[w.image_id] == 0:
                S = explain(L, w.grid, top=a.retry_top, tol=0.3, max_nodes=100000)
                F = [facts(w.grid, m) for m in S]
                nsol[w.image_id] = len(S)
                if F and all(all(f[k] == F[0][k] for k in KEYS) for f in F):
                    res[w.image_id] = F[0]
        print(f"[retrieve] after wide retry: solved {len(res)}/{len(W)} ({time.time() - t0:.0f}s)", flush=True)
    amb = sum(1 for w in W if nsol[w.image_id] and w.image_id not in res)
    print(f"[retrieve] solved {len(res)}/{len(W)}; no exact explanation {sum(v == 0 for v in nsol.values())}; "
          f"conflicting explanations {amb}")
    if any(w.qs.get("Q1") and w.qs["Q1"].answer for w in W):
        from prism.comp2.engine import decide, SimVal  # noqa
        from prism.comp.rules import load_cause_sheet
        sheet = load_cause_sheet(os.path.join(a.root, "cause_reference_sheet.csv"))
        pri = {"count": np.ones(4), "edge": np.ones(3), "share": np.ones(4), "sheet": sheet}
        hit = {q: [0, 0] for q in ("Q1", "Q2", "Q3", "Q4", "Q5")}
        for w in W:
            if w.image_id not in res:
                continue
            d = decide(w.qs, onehot(res[w.image_id]), pri)
            for q, Q in w.qs.items():
                if Q.answer:
                    hit[q][0] += d[q] == Q.answer; hit[q][1] += 1
        print("[retrieve] accuracy on solved wafers: " + " ".join(f"{q}={a_/max(b, 1):.4f} ({b})" for q, (a_, b) in hit.items()))
    if a.out:
        ids = sorted(res)
        np.savez(a.out, ids=np.array(ids), **{k: np.array([res[i][k] for i in ids]) for k in KEYS},
                 present=np.array([res[i]["present"] for i in ids]))
        print(f"[retrieve] -> {a.out}")


if __name__ == "__main__":
    main()
