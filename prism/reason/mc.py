"""Evidence-conditioned multiple-choice ranker (all WM811 questions; also usable for WM38 Q5).

For every option we build a feature vector that compares the option text with the evidence:
  * class association: sum_c p(c | map) * P(option correct | option text, class c), with the table
    learned from training questions (options are drawn from per-class phrase pools);
  * class keyword: probability of the class the option names;
  * Q4-style descriptions are parsed with the Q4 parser and compared with the *measured* facts
    (die count, failing %, cluster count / sizes / zone / shape / direction, polar profile, noise);
  * compass words vs. measured defect direction.
A listwise softmax regression (one weight vector per question id) is fitted on training questions
using out-of-fold perception outputs, and checked on validation.
"""
import math
import re
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np

from ..constants import NORMAL, WM811_CLASSES
from ..data.answers import find_types
from ..measure.q4text import parse_q4
from .textutil import dir_tokens, jaccard, norm_text

FEATURES = ["assoc", "assoc_seen", "kw", "kw_normal", "yes", "no", "N_match", "pct_close", "pct_absdiff",
            "nmaj_match", "c1_dies_close", "c1_zone", "c1_shape", "c1_where", "edge_match", "inner_match",
            "noise_match", "dir_match", "dir_mismatch", "len"]


_NONNEG = [FEATURES.index(k) for k in ("assoc", "kw", "yes", "no", "N_match", "pct_close", "pct_absdiff",
                                       "nmaj_match", "c1_dies_close", "c1_zone", "c1_shape", "c1_where",
                                       "edge_match", "inner_match", "noise_match", "dir_match")]
_NONPOS = [FEATURES.index(k) for k in ("dir_mismatch", "kw_normal")]


def _yes(t):
    return bool(re.match(r"^\s*(yes|there is|defect(ive)? (is )?present)", t.lower()))


def _no(t):
    return bool(re.match(r"^\s*(no\b|there is no|none|normal|defect[- ]free)", t.lower()))


class OptionRanker:
    def __init__(self, n_cls=len(WM811_CLASSES), alpha=1.0):
        self.n_cls = n_cls
        self.alpha = alpha
        self.correct = {}
        self.appear = {}
        self.w = {}
        self.seen_texts = {}

    # ----------------------------------------------------------- association tables (train only)
    def fit_tables(self, samples, classes: List[Optional[int]]):
        for s, c in zip(samples, classes):
            if c is None:
                continue
            for qid, qa in s.qa.items():
                if not qa.options or qa.answer is None:
                    continue
                for L, txt in qa.options.items():
                    key = (qid, norm_text(txt))
                    self.appear.setdefault(key, np.zeros(self.n_cls))
                    self.correct.setdefault(key, np.zeros(self.n_cls))
                    self.appear[key][c] += 1
                    self.seen_texts.setdefault(qid, set()).add(norm_text(txt))
                    if L == qa.answer:
                        self.correct[key][c] += 1
        return self

    def _assoc(self, qid, txt, class_probs, loo=None):
        """loo=(class, is_correct): leave this very question out of the table (used on train)."""
        key = (qid, norm_text(txt))
        seen = key in self.appear
        if seen and loo is not None:
            c, ok = loo
            app = self.appear[key].copy()
            cor = self.correct[key].copy()
            app[c] -= 1
            cor[c] -= 1 if ok else 0
            if app.sum() <= 0:
                return 0.0, 0.0
            pc = (cor + self.alpha * 0.25) / (app + self.alpha)
            return float(np.dot(class_probs, pc)), 1.0
        if not seen and self.seen_texts.get(qid):
            # nearest seen option text (for small wording changes)
            best = max(self.seen_texts[qid], key=lambda s: jaccard(s, key[1]))
            if jaccard(best, key[1]) >= 0.6:
                key, seen = (qid, best), True
        if not seen:
            return 0.0, 0.0
        a = self.alpha
        pc = (self.correct[key] + a * 0.25) / (self.appear[key] + a)
        return float(np.dot(class_probs, pc)), 1.0

    # ----------------------------------------------------------- features
    def features(self, qid, txt, ev: Dict, loo=None) -> np.ndarray:
        cp = ev["class_probs"]  # np.array over WM811_CLASSES
        f = dict.fromkeys(FEATURES, 0.0)
        f["assoc"], f["assoc_seen"] = self._assoc(qid, txt, cp, loo)
        names = [n for n in find_types(txt) if n in WM811_CLASSES]
        if names:
            f["kw"] = math.log(max(cp[WM811_CLASSES.index(names[0])], 1e-4))
        f["kw_normal"] = math.log(max(cp[WM811_CLASSES.index(NORMAL)], 1e-4))
        if _yes(txt):
            f["yes"] = math.log(max(1 - cp[WM811_CLASSES.index(NORMAL)], 1e-4))
        if _no(txt):
            f["no"] = math.log(max(cp[WM811_CLASSES.index(NORMAL)], 1e-4))
        facts = ev.get("facts")
        if facts is not None:
            p = parse_q4(txt)
            if p["N"] is not None:
                f["N_match"] = 1.0 if p["N"] == facts["N"] else -1.0
            if p["fail_pct"] is not None:
                d = abs(p["fail_pct"] - facts["fail_pct"])
                f["pct_close"] = 1.0 if d < 0.6 else -1.0
                f["pct_absdiff"] = -math.log1p(d)
            if p["n_major_raw"] is not None:
                f["nmaj_match"] = 1.0 if min(p["n_major_raw"], 4) == min(facts["n_major_raw"], 4) else -1.0
            if p["clusters"]:
                c = p["clusters"][0]
                mc = facts["clusters"][0] if facts["clusters"] else None
                if mc is not None:
                    if c.get("dies") is not None:
                        f["c1_dies_close"] = -math.log1p(abs(c["dies"] - mc.n) / max(mc.n, 1) * 10)
                    f["c1_zone"] = 1.0 if c.get("zone") == mc.zone else -1.0
                    f["c1_shape"] = 1.0 if c.get("shape") == mc.shape else -1.0
                    f["c1_where"] = 1.0 if c.get("where") == mc.where else -1.0
            if p["edge_count"] is not None:
                f["edge_match"] = -abs(p["edge_count"] - facts["edge_count"]) / 4.0
            if p["inner_count"] is not None:
                f["inner_match"] = -abs(p["inner_count"] - facts["inner_count"]) / 4.0
            if p["noise"] is not None:
                f["noise_match"] = 1.0 if p["noise"] == facts["noise"] else -1.0
        dirs = dir_tokens(txt)
        md = ev.get("direction")
        if dirs and md:
            f["dir_match"] = 1.0 if md in dirs else 0.0
            f["dir_mismatch"] = 0.0 if md in dirs else 1.0
        f["len"] = len(txt) / 200.0
        return np.array([f[k] for k in FEATURES], dtype=np.float64)

    # ----------------------------------------------------------- listwise regression
    def fit_weights(self, groups: Dict[str, List], l2=1e-2, iters=1500, lr=0.2):
        """groups[qid] = [(F [n_opt, d], correct_index)]."""
        for qid, data in groups.items():
            if not data:
                continue
            d = data[0][0].shape[1]
            w = np.zeros(d)
            w[FEATURES.index("assoc")] = 3.0
            for _ in range(iters):
                g = l2 * w
                for F, y in data:
                    z = F @ w
                    z -= z.max()
                    p = np.exp(z) / np.exp(z).sum()
                    g += (F.T @ p - F[y]) / len(data)
                w -= lr * g
                # sign constraints: evidence agreement can only raise an option's score
                w[_NONNEG] = np.maximum(w[_NONNEG], 0.0)
                w[_NONPOS] = np.minimum(w[_NONPOS], 0.0)
            self.w[qid] = w
        return self

    def default_w(self):
        w = np.zeros(len(FEATURES))
        for k, v in {"assoc": 3.0, "kw": 1.0, "yes": 1.0, "no": 1.0, "N_match": 3.0, "pct_close": 2.0,
                     "pct_absdiff": 1.0, "nmaj_match": 1.0, "c1_dies_close": 1.0, "c1_zone": 0.5, "c1_shape": 0.5,
                     "c1_where": 0.5, "edge_match": 0.5, "inner_match": 0.5, "noise_match": 0.5,
                     "dir_match": 1.0, "dir_mismatch": -1.0}.items():
            w[FEATURES.index(k)] = v
        return w

    def rank(self, qid, options: Dict[str, str], ev: Dict, loo_class=None, answer=None):
        letters = sorted(options)
        F = np.stack([self.features(qid, options[L], ev,
                                    None if loo_class is None else (loo_class, L == answer)) for L in letters])
        w = self.w.get(qid, self.default_w())
        s = F @ w
        return letters[int(np.argmax(s))], dict(zip(letters, s.tolist())), F
