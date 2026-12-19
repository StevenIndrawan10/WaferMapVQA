"""Tiny synthetic look-alike of WM38-VQA / WM811K-VQA, ONLY for smoke-testing the code end to end.
(Real experiments must use the official release; numbers on this toy set mean nothing.)

python scripts/make_toy_dataset.py --out data_toy --n38 600 --n811 600
"""
import argparse
import json
import math
import os
import random

import _bootstrap  # noqa: F401
import numpy as np
from PIL import Image

from prism.constants import DIRS8, TYPES
from prism.data.decode import render_wm38, render_wm811
from prism.geometry import angle_to_dir
from prism.measure.q4text import Q4Templates
from prism.measure.tools import ToolParams, compute_facts

STEM = {"Center": "Center Zone", "Donut": "Inner Ring", "Edge-Loc": "Edge Zone ({d})", "Edge-Ring": "Edge Ring",
        "Loc": "Local Zone ({d})", "Near-full": "Whole Wafer", "Random": "Scattered", "Scratch": "Linear Track ({d})"}
CAUSE = {t: f"cause phrase number {i} for {t.lower()} problems" for i, t in enumerate(TYPES)}
GLOSS = {t: f"gloss of {t}" for t in TYPES}
COMBOS = [["Center", "Loc"], ["Center", "Scratch"], ["Donut", "Loc"], ["Donut", "Scratch"], ["Edge-Loc", "Loc"],
          ["Edge-Ring", "Scratch"], ["Loc", "Scratch"], ["Center", "Loc", "Scratch"], ["Donut", "Loc", "Scratch"],
          ["Center", "Edge-Loc", "Loc", "Scratch"], ["Edge-Ring", "Loc"], ["Donut", "Edge-Loc", "Scratch"]]


def wafer(n, rng):
    yy, xx = np.mgrid[0:n, 0:n]
    c = (n - 1) / 2
    r = np.hypot(yy - c, xx - c) / (n / 2 - 0.5)
    return r <= 1.0, r, np.arctan2(c - yy, xx - c)


def pattern(t, n, rng):
    on, r, th = wafer(n, rng)
    a = rng.uniform(-math.pi, math.pi)
    d = np.angle(np.exp(1j * (th - a)))
    if t == "Center":
        m = r < rng.uniform(0.2, 0.35)
    elif t == "Donut":
        lo = rng.uniform(0.25, 0.35)
        m = (r > lo) & (r < lo + 0.25)
    elif t == "Edge-Loc":
        m = (r > 0.8) & (np.abs(d) < rng.uniform(0.4, 0.8))
    elif t == "Edge-Ring":
        m = r > 0.88
    elif t == "Loc":
        cy, cx = n / 2 - 0.5 * n / 2 * math.sin(a) * 0.55, n / 2 + 0.5 * n / 2 * math.cos(a) * 0.55
        yy, xx = np.mgrid[0:n, 0:n]
        m = np.hypot(yy - cy, xx - cx) < rng.uniform(3, 5) * n / 52
    elif t == "Near-full":
        m = rng.random((n, n)) < 0.8
    elif t == "Random":
        m = rng.random((n, n)) < 0.25
    else:  # Scratch
        yy, xx = np.mgrid[0:n, 0:n]
        c = (n - 1) / 2
        off = rng.uniform(-0.4, 0.4) * n / 2
        dist = np.abs((xx - c) * math.sin(a) - (c - yy) * math.cos(a) - off)
        along = (xx - c) * math.cos(a) + (c - yy) * math.sin(a)
        m = (dist < 0.8) & (np.abs(along) < rng.uniform(0.3, 0.6) * n / 2)
    return m & on


def direction(mask, n):
    yy, xx = np.nonzero(mask)
    c = (n - 1) / 2
    return angle_to_dir(math.degrees(math.atan2(c - yy.mean(), xx.mean() - c))) if len(yy) else "N"


def make_wm38(out, n_maps, rng, rnd):
    tm = Q4Templates()
    rows = {"train": [], "test": []}
    for k in range(n_maps):
        split = "test" if k % 6 == 0 else "train"
        u = rnd.random()
        types = [] if u < 0.1 else [rnd.choice(TYPES)] if u < 0.45 else sorted(rnd.choice(COMBOS))
        on, _, _ = wafer(52, rng)
        fail = (rng.random((52, 52)) < 0.1) & on
        dirs, areas = {}, {}
        for t in types:
            m = pattern(t, 52, rng)
            fail |= m
            dirs[t] = direction(m, 52)
            areas[t] = int(m.sum())
        grid = np.where(on, np.where(fail, 2, 1), 0).astype(np.int8)
        name = f"wm38_{k:05d}.png"
        os.makedirs(os.path.join(out, "wm38", split, "images"), exist_ok=True)
        Image.fromarray(render_wm38(grid)).save(os.path.join(out, "wm38", split, "images", name))
        img = f"{split}/images/{name}"
        q1 = "Yes" if types else "No"
        q2 = ", ".join(types) if types else "None"
        q3 = ", ".join(STEM[t].format(d=dirs[t]) for t in types) if types else "None"
        q4 = tm.render(compute_facts(grid, ToolParams()))
        rows[split] += [
            {"image": img, "question_id": "Q1", "question": "Is there any defective pattern on this wafer map?", "answer": q1},
            {"image": img, "question_id": "Q2", "question": "Which of the following defect types are present in this wafer map? (multi-select)", "answer": q2},
            {"image": img, "question_id": "Q3", "question": "Where are the defect patterns mainly located? (multi-select)", "answer": q3},
            {"image": img, "question_id": "Q4", "question": "Describe the appearance of the defects with measured facts.", "answer": q4},
        ]
        if types:
            dom = max(types, key=lambda t: areas[t])
            def opt(d, also, swap=False):
                s = f"Dominant: {d} ({GLOSS[d]}): {CAUSE[d] if not swap else CAUSE[rnd.choice(TYPES)]}."
                if also:
                    s += " Also present: " + " ".join(f"{a} ({GLOSS[a]}): {CAUSE[a]}." for a in also)
                return s
            others = [t for t in types if t != dom]
            correct = opt(dom, others)
            wrong = [opt(others[0], [dom] + others[1:]) if others else opt(rnd.choice([t for t in TYPES if t != dom]), []),
                     opt(dom, others, swap=True),
                     opt(rnd.choice([t for t in TYPES if t not in types]), types)]
            opts = wrong + [correct]
            rnd.shuffle(opts)
            letters = "ABCD"
            rows[split].append({"image": img, "question_id": "Q5",
                                "question": "Which root cause is best supported by the evidence on this map?",
                                "options": [f"({letters[i]}) {o}" for i, o in enumerate(opts)],
                                "answer": letters[opts.index(correct)]})
    for sp, rr in rows.items():
        with open(os.path.join(out, "wm38", f"{sp}.jsonl"), "w") as f:
            for r in rr:
                f.write(json.dumps(r) + "\n")


def make_wm811(out, n_maps, rng, rnd):
    classes = TYPES + ["Normal"]
    weights = [6, 1, 5, 7, 3, 0.5, 1, 1.5, 60]
    tm = Q4Templates()
    rows = {"train": [], "test": []}
    for k in range(n_maps):
        split = "test" if k % 6 == 0 else "train"
        c = rnd.choices(classes, weights=weights)[0]
        n = rnd.randint(26, 60)
        on, _, _ = wafer(n, rng)
        fail = (rng.random((n, n)) < 0.02) & on
        if c != "Normal":
            fail |= pattern(c, n, rng)
        grid = np.where(on, np.where(fail, 2, 1), 0).astype(np.int8)
        name = f"wm811_{k:05d}.png"
        os.makedirs(os.path.join(out, "wm811", split, "images"), exist_ok=True)
        Image.fromarray(render_wm811(grid)[..., 0]).save(os.path.join(out, "wm811", split, "images", name))
        img = f"{split}/images/{name}"
        facts = compute_facts(grid, ToolParams())
        d = facts["c1_where"] or "centered"

        def mc(qid, q, correct, pool):
            opts = [correct] + rnd.sample([p for p in pool if p != correct], 3)
            rnd.shuffle(opts)
            return {"image": img, "question_id": qid, "question": q, "options": opts, "answer": "ABCD"[opts.index(correct)]}
        rows[split] += [
            mc("Q1", "Is there any defect in the object?", "Yes" if c != "Normal" else "No",
               ["Yes", "No", "Cannot be determined", "Only noise"]),
            mc("Q2", "What is the type of the defect pattern on the wafer?", c, classes),
            mc("Q3", "Where is the defect mainly located on the wafer?",
               "No defect region" if c == "Normal" else f"{STEM[c].format(d=d.split()[0] if 'side' in d else 'N')}",
               ["No defect region"] + [STEM[t].format(d=x) for t in TYPES for x in DIRS8]),
            mc("Q4", "Which description matches the defects on this wafer map?",
               tm.render(facts).replace("\n", " "),
               [tm.render(compute_facts(np.where(on, np.where((rng.random((n, n)) < rnd.uniform(0.01, 0.3)) & on, 2, 1), 0).astype(np.int8), ToolParams())).replace("\n", " ") for _ in range(4)]),
            mc("Q5", "Based on the defect patterns visible on this wafer map, which root-cause is most likely?",
               CAUSE.get(c, "No process excursion is indicated."), list(CAUSE.values()) + ["No process excursion is indicated."]),
        ]
    for sp, rr in rows.items():
        with open(os.path.join(out, "wm811", f"{sp}.jsonl"), "w") as f:
            for r in rr:
                f.write(json.dumps(r) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_toy")
    ap.add_argument("--n38", type=int, default=600)
    ap.add_argument("--n811", type=int, default=600)
    a = ap.parse_args()
    rng, rnd = np.random.default_rng(0), random.Random(0)
    make_wm38(a.out, a.n38, rng, rnd)
    make_wm811(a.out, a.n811, rng, rnd)
    print("toy dataset written to", a.out)


if __name__ == "__main__":
    main()
