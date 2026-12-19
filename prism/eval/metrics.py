"""Metrics. Re-implements the scoring described in the spec (slides 27-33) so dev numbers are
comparable with the official evaluation, plus fairness-oriented breakdowns (per-class recall, miss
rate, false-alarm rate, macro scores, unseen-combination split, bootstrap confidence intervals)."""
from collections import Counter, defaultdict
from typing import Dict, List

import numpy as np

from ..constants import NORMAL, Q4_FIELDS, WM811_CLASSES
from ..data.answers import norm_item, parse_list, parse_type_list, parse_yes_no
from ..data.targets import targets as get_targets, wm811_class
from ..measure.q4text import fields_from_parsed, parse_q4


def set_f1(pred, gt) -> float:
    P = {norm_item(x) for x in pred}
    G = {norm_item(x) for x in gt}
    if not P and not G:
        return 1.0
    tp = len(P & G)
    return 2 * tp / max(len(P) + len(G), 1)


def cluster_f1(pred3, gt3) -> float:
    P, G = Counter(map(tuple, pred3)), Counter(map(tuple, gt3))
    if not P and not G:
        return 1.0
    tp = sum((P & G).values())
    return 2 * tp / max(sum(P.values()) + sum(G.values()), 1)


def q4_scores(pred_text: str, gt_text: str) -> Dict[str, float]:
    pf = fields_from_parsed(parse_q4(pred_text))
    gf = fields_from_parsed(parse_q4(gt_text))
    out = {}
    for f in Q4_FIELDS:
        if gf.get(f) is None:
            continue
        out[f] = float(str(pf.get(f)) == str(gf[f]))
    out["cluster_f1"] = cluster_f1(pf["clusters3"], gf["clusters3"])
    return out


def bootstrap_ci(values, n=1000, seed=0):
    v = np.asarray(values, dtype=np.float64)
    if len(v) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _summ(vals, ci=True):
    if not vals:
        return None
    m = float(np.mean(vals))
    if ci:
        lo, hi = bootstrap_ci(vals)
        return {"mean": round(m, 4), "ci95": [round(lo, 4), round(hi, 4)], "n": len(vals)}
    return round(m, 4)


def evaluate_wm38(samples, answers: Dict[str, Dict[str, str]]) -> Dict:
    per = defaultdict(list)
    by_k = defaultdict(lambda: defaultdict(list))
    q4f = defaultdict(list)
    for s in samples:
        a = answers.get(s.uid)
        if a is None:
            continue
        gt_types = parse_type_list(s.qa["q2"].answer) if "q2" in s.qa and s.qa["q2"].answer else None
        k = len(gt_types) if gt_types is not None else -1
        for qid, qa in s.qa.items():
            if qa.answer is None or qid not in a:
                continue
            pa = a[qid] or ""
            if qid == "q1":
                v = float(parse_yes_no(pa) == parse_yes_no(qa.answer))
                per["q1_acc"].append(v)
            elif qid == "q2":
                v = set_f1(parse_type_list(pa), gt_types or [])
                per["q2_set_f1"].append(v)
                per["q2_exact"].append(float(set(parse_type_list(pa)) == set(gt_types or [])))
            elif qid == "q3":
                v = set_f1(parse_list(pa), parse_list(qa.answer))
                per["q3_set_f1"].append(v)
                per["q3_exact"].append(float({norm_item(x) for x in parse_list(pa)} ==
                                             {norm_item(x) for x in parse_list(qa.answer)}))
            elif qid == "q4":
                sc = q4_scores(pa, qa.answer)
                for f, x in sc.items():
                    q4f[f].append(x)
                v = float(np.mean([x for f, x in sc.items() if f != "cluster_f1"])) if sc else 0.0
                per["q4_field_acc"].append(v)
            elif qid == "q5":
                v = float(pa.strip()[:1].upper() == qa.answer.strip()[:1].upper())
                per["q5_acc"].append(v)
            else:
                continue
            by_k[f"{k}_types"][qid].append(v)
    res = {k: _summ(v) for k, v in per.items()}
    res["q4_fields"] = {f: _summ(v, ci=False) for f, v in q4f.items()}
    res["by_num_types"] = {k: {q: _summ(v, ci=False) for q, v in d.items()} for k, d in sorted(by_k.items())}
    return res


def evaluate_wm811(samples, answers: Dict[str, Dict[str, str]]) -> Dict:
    per = defaultdict(list)
    per_class = defaultdict(lambda: defaultdict(list))
    pred_cls, gt_cls = [], []
    for s in samples:
        a = answers.get(s.uid)
        if a is None:
            continue
        c = wm811_class(s)
        for qid, qa in s.qa.items():
            if qa.answer is None or qid not in a:
                continue
            v = float((a[qid] or "").strip()[:1].upper() == qa.answer.strip()[:1].upper())
            per[f"{qid}_acc"].append(v)
            if c is not None:
                per_class[WM811_CLASSES[c]][qid].append(v)
        if c is not None and "_pred_class" in a:
            pred_cls.append(a["_pred_class"])
            gt_cls.append(WM811_CLASSES[c])
    res = {k: _summ(v) for k, v in per.items()}
    res["all_q_acc"] = _summ([x for v in per.values() for x in v])
    res["per_class_acc"] = {c: {q: _summ(v, ci=False) for q, v in d.items()} for c, d in sorted(per_class.items())}
    if gt_cls:
        gt, pr = np.array(gt_cls), np.array(pred_cls)
        rec = {c: float((pr[gt == c] == c).mean()) for c in WM811_CLASSES if (gt == c).any()}
        prec = {c: float((gt[pr == c] == c).mean()) if (pr == c).any() else 0.0 for c in WM811_CLASSES}
        f1 = {c: 2 * prec[c] * rec[c] / max(prec[c] + rec[c], 1e-9) for c in rec}
        defect = gt != NORMAL
        res["classification"] = {
            "accuracy": round(float((gt == pr).mean()), 4),
            "macro_recall": round(float(np.mean(list(rec.values()))), 4),
            "macro_f1": round(float(np.mean(list(f1.values()))), 4),
            "per_class_recall": {c: round(v, 4) for c, v in rec.items()},
            "miss_rate": round(float((pr[defect] == NORMAL).mean()), 4) if defect.any() else None,
            "false_alarm_rate": round(float((pr[~defect] != NORMAL).mean()), 4) if (~defect).any() else None,
        }
    return res


def evaluate(samples, answers):
    out = {}
    for ds in ("wm38", "wm811"):
        ss = [s for s in samples if s.dataset == ds]
        if ss:
            out[ds] = evaluate_wm38(ss, answers) if ds == "wm38" else evaluate_wm811(ss, answers)
    return out
