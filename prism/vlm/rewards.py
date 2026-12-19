"""Verifiable rewards for GRPO: per-question correctness + format + evidence consistency."""
import re

from ..constants import TYPES
from ..data.answers import parse_list, parse_type_list, parse_yes_no
from ..eval.metrics import q4_scores, set_f1


def _letter(s):
    m = re.match(r"^\s*\(?([A-H])\)?\s*\.?\s*$", s or "")
    return m.group(1) if m else None


def format_ok(dataset, qid, text, options=None):
    t = (text or "").strip()
    if options:
        return _letter(t) is not None
    if qid == "q1":
        return parse_yes_no(t) is not None and len(t) <= 4
    if qid in ("q2", "q3"):
        return 0 < len(t) < 300 and "\n" not in t
    return len(t) > 0


def correctness(dataset, qid, text, gt, options=None):
    t = (text or "").strip()
    if options:
        return float(_letter(t) == (gt or "").strip()[:1])
    if qid == "q1":
        return float(parse_yes_no(t) == parse_yes_no(gt))
    if qid == "q2":
        return set_f1(parse_type_list(t), parse_type_list(gt))
    if qid == "q3":
        return set_f1(parse_list(t), parse_list(gt))
    if qid == "q4":
        sc = q4_scores(t, gt)
        return sum(sc.values()) / max(len(sc), 1)
    return float(t.lower() == (gt or "").strip().lower())


def contradiction(dataset, qid, text, card, options=None, lo=0.03, hi=0.97):
    """Penalty when the answer contradicts very confident evidence (keeps the VLM grounded)."""
    if not card or "type_probs" not in card:
        return 0.0
    tp = card["type_probs"]
    pen = 0.0
    if dataset == "wm38" and qid in ("q1", "q2"):
        said = set(parse_type_list(text)) if qid == "q2" else None
        if qid == "q2":
            for t in TYPES:
                p = tp.get(t, 0.5)
                if t in said and p < lo:
                    pen += 1
                if t not in said and p > hi:
                    pen += 1
        else:
            anyp = max(tp.get(t, 0) for t in TYPES)
            yn = parse_yes_no(text)
            if (yn == 1 and anyp < lo) or (yn == 0 and anyp > hi):
                pen += 1
    return min(pen, 2.0)


def reward(rec, completion, w_format=0.1, w_contra=0.25):
    d, q, opts = rec["dataset"], rec["qid"], rec.get("options")
    r = correctness(d, q, completion, rec["answer"], opts)
    r += w_format * (1.0 if format_ok(d, q, completion, opts) else -1.0)
    r -= w_contra * contradiction(d, q, completion, rec.get("card"), opts)
    return r
