"""Learned per-field Q4 heads on top of the calibrated tools + per-field expert selection.

Three experts can answer each Q4 field: (1) the calibrated rule, (2) a gradient-boosted tree on
multi-scale tool features, (3) the perception network's fact head. The expert per field is chosen on
the validation split only (never on test).
"""
import pickle
from typing import Dict, List

import numpy as np

# directional fields are left to geometry (rules are exactly rotation-equivariant)
LEARNABLE = ["n_major", "c1_shape", "c1_zone", "edge_ring", "inner_ring", "noise", "fail_bin"]


class LearnedQ4:
    def __init__(self, seed=0):
        self.models = {}
        self.seed = seed

    def fit(self, X: np.ndarray, targets: List[Dict], fields=LEARNABLE):
        from sklearn.ensemble import HistGradientBoostingClassifier
        for f in fields:
            idx = [i for i, t in enumerate(targets) if t.get(f) is not None]
            if len(idx) < 50:
                continue
            y = np.array([str(targets[i][f]) for i in idx])
            if len(set(y)) < 2:
                continue
            m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
                                               l2_regularization=1.0, random_state=self.seed,
                                               class_weight=None)
            m.fit(X[idx], y)
            self.models[f] = m
        return self

    def predict(self, X: np.ndarray) -> List[Dict]:
        out = [dict() for _ in range(len(X))]
        for f, m in self.models.items():
            pred = m.predict(X)
            for i, p in enumerate(pred):
                out[i][f] = p
        return out

    def save(self, path):
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)


def select_experts(expert_preds: Dict[str, List[Dict]], targets: List[Dict], fields) -> Dict[str, str]:
    """expert_preds: {expert_name: [ {field: value} per map ]}. Returns field -> best expert (val acc)."""
    choice, table = {}, {}
    for f in fields:
        best, best_acc = None, -1
        for name, preds in expert_preds.items():
            h = t = 0
            for p, g in zip(preds, targets):
                if g.get(f) is None or f not in p:
                    continue
                h += str(p[f]) == str(g[f])
                t += 1
            if t == 0:
                continue
            acc = h / t
            table.setdefault(f, {})[name] = round(acc, 4)
            if acc > best_acc + 1e-9:
                best, best_acc = name, acc
        if best:
            choice[f] = best
    return choice, table
