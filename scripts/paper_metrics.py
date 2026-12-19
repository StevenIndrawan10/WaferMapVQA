"""Score our models with the metrics of Lin, Hwang & Lai, "A Multimodal Vision-Language Framework for Yield-Oriented
and Explainable Wafer Defect Reasoning" (ASMC 2026), on the 520 labelled competition wafers (train + examples):

  * question-level accuracy (overall and per question)      paper Table III
  * 5/5-correct and 0/5-correct wafer rates                  paper Table IV
  * fatal misses FM (defective wafer answered "0 types" in Q1) and false alarms FA (normal wafer answered >= 1)
  * plus the competition metric (balanced accuracy) and a logical-consistency rate of the five predicted answers
    (no labels needed, so it is also reported on the test predictions; this only checks our own outputs)

python scripts/paper_metrics.py --gen1 runs/comp/w96            # first-generation run (0.843 on Kaggle)
python scripts/paper_metrics.py --gen2 runs/comp3/sp_s0 ...     # one or more second/third-generation runs (ensemble)
Writes <out>/paper_metrics.json.
"""
import argparse
import json
import os

import _bootstrap  # noqa: F401
import numpy as np
import torch
import yaml

from prism.comp.answer import Answerer, competition_score
from prism.comp.data import load_split
from prism.comp.rules import NONE_Q2, load_cause_sheet

DATA = "data"


def consistent(qs, ans):
    """True if the five chosen answers can all be true for one wafer."""
    t = {q: qs[q].options.get(ans[q], "") for q in ans}
    n = {"0": 0, "1": 1, "2": 2, "3": 3}.get(t.get("Q1"), None)
    if n is None:
        return True
    ok = True
    if "Q3" in t:
        e = {"0": 0, "1": 1, "2 or more": 2}[t["Q3"]]
        ok &= e <= n
    if "Q2" in t:
        ok &= (t["Q2"] == NONE_Q2) or n >= 1
    if n == 0:
        ok &= t.get("Q2", NONE_Q2) == NONE_Q2 and t.get("Q4", "Less than 38%") == "Less than 38%"
        ok &= t.get("Q5", "None of these apply").startswith("None of these apply")
    elif "Q5" in t:
        ok &= not t["Q5"].startswith("None of these apply")
    return bool(ok)


def metrics(wafers, ans):
    qs = ("Q1", "Q2", "Q3", "Q4", "Q5")
    hit = {q: [ans[w.image_id][q] == w.qs[q].answer for w in wafers if q in w.qs and w.qs[q].answer] for q in qs}
    per_wafer = [sum(ans[w.image_id][q] == w.qs[q].answer for q in qs) for w in wafers]
    defect = [w.qs["Q1"].answer_text != "0" for w in wafers]
    said0 = [w.qs["Q1"].options[ans[w.image_id]["Q1"]] == "0" for w in wafers]
    fm = sum(d and s for d, s in zip(defect, said0))
    fa = sum((not d) and (not s) for d, s in zip(defect, said0))
    score, per = competition_score(wafers, ans)
    return {
        "wafers": len(wafers),
        "question_accuracy_overall": float(np.mean(sum(hit.values(), []))),
        "question_accuracy": {q: float(np.mean(v)) for q, v in hit.items()},
        "rate_5of5": float(np.mean([c == 5 for c in per_wafer])),
        "rate_0of5": float(np.mean([c == 0 for c in per_wafer])),
        "FM": int(fm), "FM_rate": fm / max(sum(defect), 1), "defective_wafers": int(sum(defect)),
        "FA": int(fa), "FA_rate": fa / max(len(defect) - sum(defect), 1), "normal_wafers": int(len(defect) - sum(defect)),
        "competition_score": score, "balanced_accuracy": per,
        "consistency": float(np.mean([consistent(w.qs, ans[w.image_id]) for w in wafers])),
    }


def gen1_answers(run_dir, wafers, sheet):
    from prism.comp.train import load_model, predict
    model, ck = load_model(os.path.join(run_dir, "best.pt"))
    with open(os.path.join(run_dir, "decision.json")) as f:
        dec = json.load(f)
    A = Answerer(sheet)
    A.bias = {k: np.asarray(v) for k, v in dec["bias" if dec["use_tuned_bias"] else "default_bias"].items()}
    P = predict(model, [w.grid for w in wafers], tta=True)
    return {w.image_id: A.answer(w.qs, p) for w, p in zip(wafers, P)}


def gen2_answers(run_dirs, wafers, sheet):
    from prism.comp2 import engine as E
    L = [E.load(os.path.join(d, "best.pt")) for d in run_dirs]
    sv = E.SimVal(L[0][1]["cfg"])
    priors = {**sv.priors, "sheet": sheet}
    P = E.posterior([m for m, _ in L], [w.grid for w in wafers])
    return {w.image_id: E.decide(w.qs, {k: v[i] for k, v in P.items()}, priors) for i, w in enumerate(wafers)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen1", help="first-generation run folder (best.pt + decision.json)")
    ap.add_argument("--gen2", nargs="*", help="second/third-generation run folders (ensemble)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    sheet = load_cause_sheet(os.path.join(DATA, "cause_reference_sheet.csv"))
    real = load_split(DATA, "train") + load_split(DATA, "examples")
    test = load_split(DATA, "test")
    if a.gen1:
        get = lambda ws: gen1_answers(a.gen1, ws, sheet)
        out = a.out or a.gen1
    else:
        get = lambda ws: gen2_answers(a.gen2, ws, sheet)
        out = a.out or a.gen2[0]
    with torch.no_grad():
        r = metrics(real, get(real))
        ta = get(test)
    r["test_consistency"] = float(np.mean([consistent(w.qs, ta[w.image_id]) for w in test]))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "paper_metrics.json"), "w") as f:
        json.dump(r, f, indent=1)
    print(f"[paper-metrics] {a.gen1 or a.gen2} on {r['wafers']} labelled wafers")
    print(f"  question accuracy {100 * r['question_accuracy_overall']:.2f}%  " +
          " ".join(f"{q}={100 * v:.2f}" for q, v in r["question_accuracy"].items()))
    print(f"  5/5 {r['rate_5of5']:.4f}   0/5 {r['rate_0of5']:.4f}   FM {r['FM']}/{r['defective_wafers']} "
          f"({100 * r['FM_rate']:.1f}%)   FA {r['FA']}/{r['normal_wafers']} ({100 * r['FA_rate']:.1f}%)")
    print(f"  competition score {r['competition_score']:.4f}   consistent answers: real {100 * r['consistency']:.1f}% "
          f"test {100 * r['test_consistency']:.1f}%")


if __name__ == "__main__":
    main()
