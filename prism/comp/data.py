"""Competition data: per-wafer questions, decoded 40x40 grids and partial labels."""
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import csv

import numpy as np
from PIL import Image

from ..constants import TYPES
from ..data.decode import decode_color
from .rules import COUNT_TEXT, EDGE_TEXT, NONE_Q2, SHARE_TEXT

LETTERS = "ABCD"


@dataclass
class Question:
    row_id: int
    qtype: str
    options: Dict[str, str]
    answer: Optional[str] = None

    @property
    def answer_text(self):
        return self.options.get(self.answer) if self.answer else None


@dataclass
class Wafer:
    image_id: str
    split: str
    grid: np.ndarray
    qs: Dict[str, Question] = field(default_factory=dict)

    # ---- partial labels read off the answers (train / examples) ---------------------------
    def label(self, sheet=None) -> Dict:
        lab = {"count": None, "edge": None, "share_bin": None, "present": {}, "largest_cands": None}
        q = self.qs
        if "Q1" in q and q["Q1"].answer:
            lab["count"] = COUNT_TEXT.index(q["Q1"].answer_text.strip())
        if "Q3" in q and q["Q3"].answer:
            lab["edge"] = EDGE_TEXT.index(q["Q3"].answer_text.strip())
        if "Q4" in q and q["Q4"].answer:
            lab["share_bin"] = SHARE_TEXT.index(q["Q4"].answer_text.strip())
        if "Q2" in q and q["Q2"].answer:
            listed = [t for t in q["Q2"].options.values() if t in TYPES]
            ans = q["Q2"].answer_text
            for t in listed:
                lab["present"][t] = int(t == ans)  # the other listed types are absent
        if "Q5" in q and q["Q5"].answer and sheet is not None:
            from .rules import q5_answer_given_largest
            cands = [None] + TYPES
            lab["largest_cands"] = [c for c in cands
                                    if q["Q5"].answer in q5_answer_given_largest(q["Q5"].options, c, sheet)]
        return lab


def _grid(path):
    return decode_color(np.asarray(Image.open(path).convert("RGB")), 40).astype(np.int8)


def load_split(root: str, name: str) -> List[Wafer]:
    wafers: Dict[str, Wafer] = {}
    with open(os.path.join(root, f"{name}.csv"), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            iid = r["image_id"]
            w = wafers.get(iid)
            if w is None:
                w = wafers[iid] = Wafer(iid, name, _grid(os.path.join(root, "images", f"{iid}.png")))
            opts = {L: r[L].strip() for L in LETTERS if r.get(L) not in (None, "")}
            ans = (r.get("answer") or "").strip() or None
            w.qs[r["qtype"]] = Question(int(r["row_id"]), r["qtype"], opts, ans)
    return list(wafers.values())
