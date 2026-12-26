"""Competition metric and letter selection."""
from collections import defaultdict
from typing import Dict

import numpy as np


def balanced_accuracy(pairs):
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
