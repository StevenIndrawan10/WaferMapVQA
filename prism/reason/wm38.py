"""WM38 reasoner: Q1, Q2, Q3 and Q5 from perception outputs (+ measured geometry).

Everything that is "learned" here is fitted on training answers; every decision threshold / mode is
selected on the validation split only.
"""
import math
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional

import numpy as np

from ..constants import NUM_TYPES, TYPES
from ..data.answers import norm_item, parse_cause_option
from ..geometry import angle_to_dir, wafer_frame
from .textutil import jaccard, norm_text

_DIR_IN_PAREN = re.compile(r"\((NE|NW|SE|SW|N|E|S|W)\)")


def _stem(item: str):
    return _DIR_IN_PAREN.sub("({dir})", item)


def mask_direction(mask: np.ndarray, grid: np.ndarray, centered_thr=0.12):
    on = grid > 0
    cy, cx, R = wafer_frame(on)
    w = mask * (grid == 2)
    if w.sum() < 1e-6:
        w = mask
    if w.sum() < 1e-6:
        return None
    yy, xx = np.mgrid[0:grid.shape[0], 0:grid.shape[1]]
    mx = float((w * (xx - cx)).sum() / w.sum()) / R
    my = float((w * (cy - yy)).sum() / w.sum()) / R
    if math.hypot(mx, my) < centered_thr:
        return None
    return angle_to_dir(math.degrees(math.atan2(my, mx)))


class Dominance:
    """P(a dominant over b) = sigmoid(s_a - s_b + g * (log mass_a - log mass_b))."""

    def __init__(self):
        self.s = np.zeros(NUM_TYPES)
        self.g = 0.0
        self.fitted = False

    def fit(self, pairs, use_mass=True, iters=2000, lr=0.1, l2=1e-2):
        # pairs: [(dom_type, other_type, mass_dom, mass_other)]
        if not pairs:
            return self
        A = np.zeros((len(pairs), NUM_TYPES + 1))
        for i, (a, b, ma, mb) in enumerate(pairs):
            A[i, TYPES.index(a)] += 1
            A[i, TYPES.index(b)] -= 1
            if use_mass and ma is not None and mb is not None:
                A[i, -1] = math.log(ma + 1) - math.log(mb + 1)
        w = np.zeros(NUM_TYPES + 1)
        for _ in range(iters):
            z = A @ w
            p = 1 / (1 + np.exp(-z))
            grad = -A.T @ (1 - p) / len(A) + l2 * w
            w -= lr * grad
        self.s, self.g = w[:NUM_TYPES], w[-1]
        self.fitted = True
        z = A @ w
        self.train_acc = float((z > 0).mean())
        return self

    def logp_dominant(self, cand: str, others: List[str], mass: Dict[str, float]):
        if cand not in TYPES:
            return -5.0
        lp = 0.0
        for o in others:
            if o not in TYPES:
                continue
            z = self.s[TYPES.index(cand)] - self.s[TYPES.index(o)]
            if mass:
                z += self.g * (math.log(mass.get(cand, 0) + 1) - math.log(mass.get(o, 0) + 1))
            lp += -math.log1p(math.exp(-z))
        return lp


class WM38Reasoner:
    def __init__(self):
        self.thr = np.full(NUM_TYPES, 0.5)
        self.type_rank = {t: i for i, t in enumerate(TYPES)}
        self.stems = {}
        self.normal_q3 = None
        self.q3_mode = "template"
        self.loc_thr = 0.5
        self.canon_cause = {}
        self.dom = Dominance()
        self.q5_w = {"set": 1.0, "dom": 1.0, "cause": 4.0}
        self.mask_thr = 0.5
        self.centered_thr = 0.12

    # ------------------------------------------------------------------ fitting on TRAIN answers
    def fit(self, train_items: List[Dict], train_summaries: Optional[List[Dict]] = None):
        pos = defaultdict(list)
        stems = defaultdict(Counter)
        normal_q3 = Counter()
        normal_q2 = Counter()
        causes = defaultdict(Counter)
        pairs = []
        for k, it in enumerate(train_items):
            t = it["targets"]
            types = t.get("types")
            if types:
                for i, ty in enumerate(types):
                    pos[ty].append(i / max(len(types) - 1, 1))
            q3 = t.get("q3")
            if q3 is not None and types is not None:
                if len(types) == 1:
                    for s in q3:
                        stems[types[0]][_stem(s)] += 1
                elif len(types) == 0:
                    normal_q3[", ".join(q3)] += 1
            if types is not None and len(types) == 0 and it.get("q2_raw"):
                normal_q2[it["q2_raw"].strip()] += 1
            q5 = t.get("q5")
            if q5 and q5.get("dominant"):
                for ty, c in q5["causes"].items():
                    causes[ty][norm_text(c)] += 1
                mass = (train_summaries[k] or {}).get("type_mass") if train_summaries else None
                for o in q5["also"]:
                    pairs.append((q5["dominant"], o, mass.get(q5["dominant"]) if mass else None,
                                  mass.get(o) if mass else None))
        if pos:
            self.type_rank = {t: float(np.mean(pos[t])) if pos[t] else 0.5 + i / 100 for i, t in enumerate(TYPES)}
            # alphabetical order is used if training answers are sorted that way
        self.stems = {t: c.most_common(1)[0][0] for t, c in stems.items()}
        self.normal_q3 = normal_q3.most_common(1)[0][0] if normal_q3 else None
        self.normal_q2 = normal_q2.most_common(1)[0][0] if normal_q2 else "None"
        self.canon_cause = {t: c.most_common(1)[0][0] for t, c in causes.items()}
        self.dom.fit(pairs, use_mass=train_summaries is not None)
        return self

    def order_types(self, types):
        return sorted(types, key=lambda t: (self.type_rank.get(t, 9), TYPES.index(t)))

    # ------------------------------------------------------------------ answering
    def q2_types(self, type_probs: np.ndarray) -> List[str]:
        sel = [TYPES[i] for i in range(NUM_TYPES) if type_probs[i] >= self.thr[i]]
        return self.order_types(sel)

    def q1(self, types):
        return "Yes" if types else "No"

    def q3_template(self, types, pred, grid):
        out = []
        for t in types:
            st = self.stems.get(t)
            if st is None:
                continue
            if "{dir}" in st:
                d = None
                c = (pred.get("type_centroid") or {}).get(t)
                if c is not None:
                    d = angle_to_dir(math.degrees(math.atan2(c[1], c[0])))
                elif "masks" in pred:
                    d = mask_direction(pred["masks"][TYPES.index(t)].astype(np.float32), grid, 0.0)
                if d is None:
                    d = mask_direction((grid == 2).astype(float), grid, 0.0) or "N"
                st = st.replace("{dir}", d)
            if st not in out:
                out.append(st)
        return out

    def q3_head(self, pred, vocab):
        if vocab is None or "loc_probs" not in pred:
            return []
        p = np.nan_to_num(pred["loc_probs"], nan=0.0)
        return [vocab.items[i] for i in np.argsort(-p) if p[i] >= self.loc_thr]

    def q3(self, types, pred, grid, vocab, mode=None):
        mode = mode or self.q3_mode
        if not types and self.normal_q3 is not None:
            return self.normal_q3.split(", ")
        if mode == "template":
            return self.q3_template(types, pred, grid)
        if mode == "head":
            return self.q3_head(pred, vocab)
        # hybrid: template stems, but direction / extra items voted by the head
        tmpl = self.q3_template(types, pred, grid)
        head = self.q3_head(pred, vocab)
        if not head:
            return tmpl
        out = []
        for s in tmpl:
            st = _stem(s)
            alts = [h for h in head if _stem(h) == st]
            out.append(alts[0] if alts else s)
        return out

    def q5(self, qa, type_probs: np.ndarray, mass: Dict[str, float]):
        if not qa or not qa.options:
            return None, {}
        p = np.clip(type_probs, 1e-4, 1 - 1e-4)
        scores = {}
        for letter, text in qa.options.items():
            o = parse_cause_option(text)
            s = set(([o["dominant"]] if o["dominant"] else []) + o["also"])
            s = {t for t in s if t in TYPES}
            set_ll = sum(math.log(p[i]) if TYPES[i] in s else math.log(1 - p[i]) for i in range(NUM_TYPES))
            dom_ll = self.dom.logp_dominant(o["dominant"], o["also"], mass) if o["dominant"] else 0.0
            cause = 0.0
            for ty, c in o["causes"].items():
                ref = self.canon_cause.get(ty)
                if ref is not None:
                    cause += math.log(max(jaccard(norm_text(c), ref), 1e-3))
            scores[letter] = self.q5_w["set"] * set_ll + self.q5_w["dom"] * dom_ll + self.q5_w["cause"] * cause
        best = max(scores, key=scores.get)
        return best, scores

    # ------------------------------------------------------------------ tuning on VAL
    def tune(self, val_items, val_preds, vocab=None, metric_fns=None):
        """Per-type thresholds (max per-type F1), Q3 mode and Q5 weights, all on validation maps."""
        Y = np.array([it["multihot"] for it in val_items])
        P = np.array([pr["type_probs_raw"] for pr in val_preds])
        for i in range(NUM_TYPES):
            best = (-1, 0.5)
            for th in np.linspace(0.05, 0.95, 37):
                pr = P[:, i] >= th
                tp = (pr & (Y[:, i] > 0)).sum()
                f1 = 2 * tp / max(pr.sum() + (Y[:, i] > 0).sum(), 1)
                if f1 > best[0] + 1e-9:
                    best = (f1, th)
            self.thr[i] = best[1]
        report = {"thresholds": {t: round(float(x), 3) for t, x in zip(TYPES, self.thr)}}
        if metric_fns:
            set_f1 = metric_fns["set_f1"]
            res = {}
            for mode in ("template", "head", "hybrid"):
                for lt in ((0.3, 0.4, 0.5, 0.6) if mode != "template" else (0.5,)):
                    self.loc_thr = lt
                    sc = []
                    for it, pr, in zip(val_items, val_preds):
                        if it["targets"].get("q3") is None:
                            continue
                        types = self.q2_types(pr["type_probs_raw"])
                        sc.append(set_f1(self.q3(types, pr, it["grid"], vocab, mode), it["targets"]["q3"]))
                    if sc:
                        res[(mode, lt)] = float(np.mean(sc))
            if res:
                (self.q3_mode, self.loc_thr), best = max(res.items(), key=lambda kv: kv[1])
                report["q3"] = {f"{m}@{t}": round(v, 4) for (m, t), v in res.items()}
                report["q3_choice"] = [self.q3_mode, self.loc_thr]
        return report
