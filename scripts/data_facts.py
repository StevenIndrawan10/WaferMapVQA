"""Data statistics quoted in the report (Section III): python scripts/data_facts.py runs/ablation/data_facts.json"""
import json
import sys

import _bootstrap  # noqa: F401
import numpy as np

from prism.comp.data import load_split

wafers = load_split("data", "train") + load_split("data", "examples")
label = np.load("external/wm811k/wm811k.npz", allow_pickle=True)["label"]
mixed = np.load("external/mixedwm38/Wafer_Map_Datasets.npz")["arr_1"]
types = np.zeros(4, int)
truth = {}
for w in wafers:
    q = w.qs["Q1"]
    types[int(q.options[q.answer])] += 1
    for k, Q in w.qs.items():
        truth.setdefault(k, []).append(Q.answer)
const = {}
for L in "ABCD":
    ba = {k: np.mean([a == L for a in np.unique(v)]) for k, v in truth.items()}
    const[L] = (sum(ba[f"Q{i}"] for i in range(1, 5)) / 4 + 0.1 * ba["Q5"]) / 1.1
kinds = np.unique(mixed, axis=0).sum(1).astype(int)
facts = {"answered_wafers": len(wafers), "answered_questions": sum(len(w.qs) for w in wafers),
         "answered_by_types": types.tolist(), "constant_letter": const,
         "constant_letter_score": max(const.values()),
         "wm811k_labelled": len(label), "wm811k_normal": int((label == "none").sum()),
         "wm811k_defect": int((label != "none").sum()), "mixed_wafers": len(mixed), "mixed_labels": len(kinds),
         "mixed_labels_by_types": np.bincount(kinds, minlength=5).tolist()}
print(json.dumps(facts, indent=1, default=float))
with open(sys.argv[1], "w") as f:
    json.dump(facts, f, indent=1, default=float)
