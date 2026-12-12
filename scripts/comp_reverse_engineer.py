"""Recover how the competition wafers were generated, using TRAIN wafers only.

1. backgrounds: each train wafer with 0 or 1 defect type is matched to a WM-811K 'none' wafer
   (centre-sampled nearest resize to 40x40 + one of 8 rotations/flips) whose failing dies are a
   subset of the wafer's failing dies;
2. sources: for 1-type wafers, the WM-811K defect wafer (resized, any D4) whose failing dies cover the
   extra failing dies with the fewest leftovers;
3. extraction rule: agreement of Q3 / Q4 labels computed from candidate rules with the official answers;
4. writes background statistics (wafer size, background failure rate) used to re-weight the generator.

python scripts/comp_reverse_engineer.py --data data --wm external/wm811k/wm811k.npz --out runs/comp/reverse
"""
import argparse
import json
import os
import pickle
from collections import Counter

import _bootstrap  # noqa: F401
import numpy as np

from prism.comp import rules as RL
from prism.comp.data import load_split
from prism.geometry import D4, apply_grid, invert_grid

FF_EDGES = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.22, 0.27, 0.33]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--wm", default="external/wm811k/wm811k.npz")
    ap.add_argument("--out", default="runs/comp/reverse")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sheet = RL.load_cause_sheet(os.path.join(a.data, "cause_reference_sheet.csv"))
    wafers = load_split(a.data, "train")
    lab = {w.image_id: w.label(sheet) for w in wafers}
    G = {w.image_id: w.grid.astype(np.uint8) for w in wafers}
    d = np.load(a.wm, allow_pickle=True)
    grids, labels = d["grids"], d["label"]

    # ---- 1. backgrounds -------------------------------------------------------------------
    cand = [w.image_id for w in wafers if lab[w.image_id]["count"] in (0, 1)]
    byon = {}
    for i in cand:
        for t in D4:
            byon.setdefault((apply_grid(G[i], t) > 0).tobytes(), []).append((i, t))
    bg = {}
    for k in np.nonzero(labels == "none")[0]:
        r = RL.resize40(grids[k])
        for i, t in byon.get((r > 0).tobytes(), []):
            c = apply_grid(G[i], t) == 2
            f = r == 2
            if not (f & ~c).any() and f.sum() > bg.get(i, (-1,))[0]:
                bg[i] = (int(f.sum()), int(k), t)
    n0 = sum(lab[i]["count"] == 0 for i in cand)
    exact0 = sum(1 for i, (s, k, t) in bg.items() if lab[i]["count"] == 0 and
                 (apply_grid(G[i], t) == RL.resize40(grids[k])).all())
    print(f"[bg] matched {len(bg)}/{len(cand)} wafers; exact copies among normals: {exact0}/{n0}")

    # ---- 2. sources for 1-type wafers ---------------------------------------------------------
    didx = np.nonzero(labels != "none")[0]
    pc = np.array([bin(x).count("1") for x in range(256)], dtype=np.int32)
    F = {t: np.packbits(np.stack([apply_grid(RL.resize40(grids[k]), t) == 2 for k in didx]).reshape(len(didx), -1), axis=1)
         for t in D4}
    src = {}
    for i, (s, k, tb) in bg.items():
        if lab[i]["count"] != 1:
            continue
        comp = apply_grid(G[i], tb)
        cf, on = comp == 2, comp > 0
        bf = RL.resize40(grids[k]) == 2
        R, C, O = np.packbits((cf & ~bf).ravel()), np.packbits(cf.ravel()), np.packbits(on.ravel())
        best = None
        for t in D4:
            miss = pc[np.bitwise_and(R, ~F[t])].sum(1)
            extra = pc[np.bitwise_and(np.bitwise_and(F[t], O), ~C)].sum(1)
            j = int(np.argmin(miss * 1000 + extra))
            sc = miss[j] * 1000 + extra[j]
            if best is None or sc < best[0]:
                best = (int(sc), int(miss[j]), int(didx[j]), t)
        src[i] = best
    ok = [i for i, b in src.items() if b[1] == 0]
    agree_cls = np.mean([str(labels[src[i][2]]) == (next((t for t, v in lab[i]["present"].items() if v), None) or str(labels[src[i][2]]))
                         for i in ok])
    print(f"[src] covered sources for {len(ok)}/{len(src)} one-type wafers; class agrees with Q2: {agree_cls:.3f}")

    # ---- 3. extraction rule vs official Q3 / Q4 ----------------------------------------------
    res = {}
    for cc in (6, 8, 10, 12, 15):
        a3, a4 = [], []
        for i in ok:
            s, k, tb = bg[i]
            _, _, j, t = src[i]
            cls = str(labels[j])
            comp = G[i]
            fail = comp == 2
            Fo = invert_grid(apply_grid(RL.resize40(grids[j]), t) == 2, tb)
            P = RL.extract_pattern(Fo, cls, cc) & fail
            out = RL.answers_from_latent(comp, {cls: P})
            a4.append(out["share_bin"] == lab[i]["share_bin"])
            a3.append(out["edge"] == lab[i]["edge"])
        res[cc] = (float(np.mean(a3)), float(np.mean(a4)))
        print(f"[rule] cc_min={cc:2d}: Q3 agreement {res[cc][0]:.3f}  Q4 agreement {res[cc][1]:.3f}")

    # ---- 4. background statistics -----------------------------------------------------------
    on_c = Counter()
    ffs = []
    for i, (s, k, t) in bg.items():
        r = RL.resize40(grids[k])
        on_c[int((r > 0).sum())] += 1
        ffs.append((r == 2).sum() / max((r > 0).sum(), 1))
    ff_hist = np.bincount(np.digitize(ffs, FF_EDGES), minlength=len(FF_EDGES) + 1).astype(float)
    stats = {"on_hist": {k: v / sum(on_c.values()) for k, v in on_c.items()},
             "ff_edges": FF_EDGES, "ff_hist": (ff_hist / ff_hist.sum()).tolist(),
             "rule_agreement": {str(k): v for k, v in res.items()},
             "n_backgrounds": len(bg)}
    with open(os.path.join(a.out, "bg_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    with open(os.path.join(a.out, "matches.pkl"), "wb") as f:
        pickle.dump({"bg": bg, "src": src}, f)
    print("[save]", os.path.join(a.out, "bg_stats.json"))


if __name__ == "__main__":
    main()
