"""Build VLM records (image + evidence card + question) and answer-equivariant augmented views.

Training cards come from OUT-OF-FOLD perception outputs, so the VLM sees evidence with realistic
errors and learns when to trust it (instead of copying a card that is always right on train).
"""
import json
import random
from typing import Dict, List

import numpy as np
from PIL import Image

from ..data.decode import decode_cached, render_wm38, render_wm811
from ..geometry import D4, IDENTITY, apply_grid, map_text


def render(grid, dataset, target=416):
    if dataset == "wm38":
        cell = max(1, target // max(grid.shape))
        return Image.fromarray(render_wm38(grid, cell))
    scale = max(1, target // max(grid.shape))
    return Image.fromarray(render_wm811(grid, scale))


def transform_record(rec: Dict, t) -> Dict:
    if t == IDENTITY:
        return rec
    r = dict(rec)
    r["view"] = list(t)
    if r.get("options"):
        r["options"] = {k: map_text(v, t) for k, v in r["options"].items()}
    elif r.get("answer"):
        r["answer"] = map_text(r["answer"], t)
    if r.get("card") is not None:
        r["card"] = json.loads(map_text(json.dumps(r["card"]), t))
    return r


def build_records(system, samples, preds: Dict, include=("q1", "q2", "q3", "q5"), wm811_all=True,
                  views_per_record=1, seed=0, with_card=True) -> List[Dict]:
    rnd = random.Random(seed)
    out = []
    for s in samples:
        p = preds.get(s.uid)
        if p is None:
            continue
        grid = np.array(decode_cached(s.image, s.dataset))
        card = system.card(s, p, grid) if with_card else None
        for qid, qa in s.qa.items():
            if s.dataset == "wm38" and qid not in include:
                continue
            rec = {"uid": s.uid, "dataset": s.dataset, "qid": qid, "image": s.image, "view": [0, 0],
                   "question": qa.question, "options": qa.options or None, "answer": qa.answer, "card": card}
            out.append(rec)
            if views_per_record > 0 and s.split == "train":
                for t in rnd.sample([v for v in D4 if v != IDENTITY], views_per_record):
                    out.append(transform_record(rec, t))
    return out


def record_image(rec):
    g = np.array(decode_cached(rec["image"], rec["dataset"]))
    g = apply_grid(g, tuple(rec.get("view", (0, 0))))
    return render(g, rec["dataset"])
