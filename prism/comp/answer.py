"""Turn per-wafer probabilities into letters, and the competition metric.

probs per wafer: presence[8] (sigmoid), count[4], edge[3], share[4], largest[9] (8 types + none).
Q1/Q3/Q4 use fixed option orders, so the score is balanced accuracy over classes: we add a
per-class bias (default: minus the log training prior = likelihood decision) that can be tuned on
validation. Q2 and Q5 options are matched by text.
"""
import math
from collections import defaultdict
from typing import Dict, List

import numpy as np

from ..constants import TYPES
from .rules import COUNT_TEXT, EDGE_TEXT, NONE_Q2, SHARE_TEXT, q5_answer_given_largest

EPS = 1e-6


def _pick(options, texts, logp):
    """options {L: text}; texts = list of class texts; logp per class -> best letter."""
    best, bs = None, -1e18
    for L, t in options.items():
        t = t.strip()
        if t in texts:
            s = logp[texts.index(t)]
            if s > bs:
                best, bs = L, s
    return best or sorted(options)[0]


class Answerer:
    def __init__(self, sheet, train_priors=None):
        self.sheet = sheet
        self.bias = {"count": np.zeros(4), "edge": np.zeros(3), "share": np.zeros(4)}
        if train_priors:
            for k, p in train_priors.items():
                self.bias[k] = -np.log(np.asarray(p) + EPS)
        self.q2_w = 1.0

    def answer(self, qs: Dict, P: Dict) -> Dict[str, str]:
        out = {}
        if "Q1" in qs:
            out["Q1"] = _pick(qs["Q1"].options, COUNT_TEXT, np.log(P["count"] + EPS) + self.bias["count"])
        if "Q3" in qs:
            out["Q3"] = _pick(qs["Q3"].options, EDGE_TEXT, np.log(P["edge"] + EPS) + self.bias["edge"])
        if "Q4" in qs:
            out["Q4"] = _pick(qs["Q4"].options, SHARE_TEXT, np.log(P["share"] + EPS) + self.bias["share"])
        if "Q2" in qs:
            out["Q2"] = self.q2(qs["Q2"].options, P)
        if "Q5" in qs:
            out["Q5"] = self.q5(qs["Q5"].options, P)
        return out

    def q2(self, options, P):
        p = np.clip(P["presence"], EPS, 1 - EPS)
        listed = {L: t for L, t in options.items() if t in TYPES}
        scores = {}
        for L, t in options.items():
            if t in TYPES:
                s = math.log(p[TYPES.index(t)]) + sum(math.log(1 - p[TYPES.index(u)]) for u in listed.values() if u != t)
            else:  # none of these three
                s = sum(math.log(1 - p[TYPES.index(u)]) for u in listed.values())
            scores[L] = s
        return max(scores, key=scores.get)

    def q5(self, options, P):
        pl = P["largest"]
        score = defaultdict(float)
        for j, T in enumerate(TYPES + [None]):
            ans = q5_answer_given_largest(options, T, self.sheet)
            for L in ans:
                score[L] += pl[j] / len(ans)
        return max(score, key=score.get) if score else sorted(options)[0]


def balanced_accuracy(pairs):
    """pairs: [(pred_letter, true_letter)] -> mean over true letters of per-letter accuracy."""
    by = defaultdict(list)
    for p, t in pairs:
        by[t].append(p == t)
    return float(np.mean([np.mean(v) for v in by.values()])) if by else float("nan")


def competition_score(wafers, answers: Dict[str, Dict[str, str]]):
    per = {}
    for q in ("Q1", "Q2", "Q3", "Q4", "Q5"):
        pairs = [(answers[w.image_id][q], w.qs[q].answer) for w in wafers
                 if q in w.qs and w.qs[q].answer and w.image_id in answers]
        per[q] = balanced_accuracy(pairs)
    score = (np.mean([per[q] for q in ("Q1", "Q2", "Q3", "Q4")]) + 0.1 * per["Q5"]) / 1.1
    return float(score), per


def tune_bias(answerer, wafers, probs, field, qtype, texts, grid=np.linspace(-2, 2, 21), rounds=2):
    """Coordinate search of per-class biases maximising balanced accuracy on (validation) wafers."""
    ws = [w for w in wafers if qtype in w.qs and w.qs[qtype].answer]

    def score():
        pairs = []
        for w in ws:
            lp = np.log(probs[w.image_id][field] + EPS) + answerer.bias[field]
            pairs.append((_pick(w.qs[qtype].options, texts, lp), w.qs[qtype].answer))
        return balanced_accuracy(pairs)

    best = score()
    for _ in range(rounds):
        for c in range(1, len(answerer.bias[field])):  # class 0 fixed as reference
            base = answerer.bias[field][c]
            for d in grid:
                answerer.bias[field][c] = base + d
                s = score()
                if s > best + 1e-9:
                    best, base = s, base + d
            answerer.bias[field][c] = base
    return best
