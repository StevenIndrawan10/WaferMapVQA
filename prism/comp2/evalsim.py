"""Per-wafer answers and scores on a simulated set (engine.SimVal), shared by scripts/by_count.py and the baselines.

P is a posterior dict as returned by engine.posterior: 'count' [n,4], 'edge' [n,3], 'share' [n,4], 'largest' [n,9],
and either 'sets' [n,44] (SetProgramNet) or 'presence' [n,8] (networks with independent per-type outputs).
Decision rules are the ones of the final system: argmax P(y|x)/P(y) for Q1, Q3, Q4 (balanced accuracy), the most
likely option for Q2, the most likely largest type for Q5."""
import numpy as np

from .engine import bal
from .gen import SETS

S = np.array([[t in q for t in range(8)] for q in SETS])


def answers(P, sv):
    pred = {k: (P[k] / sv.priors[k]).argmax(1) for k in ("count", "edge", "share")}
    q2 = []
    for i, (sel, _) in enumerate(sv.q2):
        if "sets" in P:
            hit = S[:, sel]
            sc = [P["sets"][i][(hit.sum(1) == 1) & hit[:, j]].sum() for j in range(3)] + [P["sets"][i][hit.sum(1) == 0].sum()]
        else:
            p = np.clip(P["presence"][i][sel], 1e-6, 1 - 1e-6)
            sc = [p[j] * np.prod(np.delete(1 - p, j)) for j in range(3)] + [np.prod(1 - p)]
        q2.append(int(np.argmax(sc)))
    pred["q2"] = np.array(q2)
    pred["largest"] = P["largest"].argmax(1)
    return pred


def report(P, sv):
    """Competition score (balanced accuracy per question) and plain accuracy by number of defect types."""
    a = answers(P, sv)
    y = {"count": sv.y["count"], "edge": sv.y["edge"], "share": sv.y["share"],
         "q2": np.array([x for _, x in sv.q2]), "largest": sv.largest}
    ba = {"Q1": bal(a["count"], y["count"]), "Q2": bal(a["q2"], y["q2"]), "Q3": bal(a["edge"], y["edge"]),
          "Q4": bal(a["share"], y["share"]), "Q5": bal(a["largest"], y["largest"])}
    score = ((ba["Q1"] + ba["Q2"] + ba["Q3"] + ba["Q4"]) / 4 + 0.1 * ba["Q5"]) / 1.1
    ok = np.stack([a[k] == y[k] for k in ("count", "q2", "edge", "share", "largest")], 1)   # [n, 5]
    n = sv.y["count"]
    by = {str(c): {"n": int((n == c).sum()), "mean5": float(ok[n == c].mean()),
                   "per_q": ok[n == c].mean(0).tolist()} for c in range(4)}
    by["all"] = {"n": len(n), "mean5": float(ok.mean()), "per_q": ok.mean(0).tolist()}
    return {"score": score, "ba": ba, "by_count": by}
