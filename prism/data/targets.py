"""Sample -> structured supervision targets (all derived from the provided training answers only)."""
from typing import Dict, Optional

import numpy as np

from ..constants import NORMAL, TYPES, WM811_CLASSES
from ..measure.q4text import fields_from_parsed, parse_q4
from .answers import (find_types, norm_item, option_class, parse_cause_option, parse_list, parse_type_list,
                      parse_yes_no, types_to_multihot)
from .loader import Sample


def wm38_targets(s: Sample) -> Dict:
    t = {"types": None, "multihot": None, "defect": None, "q3": None, "q4": None, "q4_fields": None,
         "q5": None}
    q = s.qa
    if "q2" in q and q["q2"].answer is not None:
        t["types"] = parse_type_list(q["q2"].answer)
        t["multihot"] = types_to_multihot(t["types"])
    if "q1" in q and q["q1"].answer is not None:
        t["defect"] = parse_yes_no(q["q1"].answer)
    if t["defect"] is None and t["types"] is not None:
        t["defect"] = int(len(t["types"]) > 0)
    if "q3" in q and q["q3"].answer is not None:
        t["q3"] = parse_list(q["q3"].answer)
    if "q4" in q and q["q4"].answer:
        p = parse_q4(q["q4"].answer)
        t["q4"] = p
        t["q4_fields"] = fields_from_parsed(p)
    if "q5" in q and q["q5"].answer and q["q5"].options:
        opt = q["q5"].options.get(q["q5"].answer)
        if opt:
            t["q5"] = parse_cause_option(opt)
    return t


def wm811_class(s: Sample) -> Optional[int]:
    """Class index for a WM811 map, read off the correct Q2 option (or Q1 'no defect')."""
    q2 = s.qa.get("q2")
    if q2 and q2.answer and q2.options:
        c = option_class(q2.options.get(q2.answer, ""))
        if c in WM811_CLASSES:
            return WM811_CLASSES.index(c)
    q1 = s.qa.get("q1")
    if q1 and q1.answer and q1.options:
        txt = q1.options.get(q1.answer, "")
        if parse_yes_no(txt) == 0 or NORMAL in find_types(txt):
            return WM811_CLASSES.index(NORMAL)
    return None


def wm811_targets(s: Sample) -> Dict:
    c = wm811_class(s)
    t = {"cls": c, "types": [] if c is None or c == 8 else [WM811_CLASSES[c]],
         "multihot": None if c is None else types_to_multihot([] if c == 8 else [WM811_CLASSES[c]]),
         "q4": None, "q4_fields": None}
    # the correct Q4 option describes *this* map; if it is in the measured-facts format we can use it
    # to calibrate the tools on real WM811 geometry (training split only)
    q4 = s.qa.get("q4")
    if q4 and q4.answer and q4.options:
        txt = q4.options.get(q4.answer, "")
        p = parse_q4(txt)
        if p["N"] is not None or p["edge_count"] is not None or p["clusters"]:
            t["q4"] = p
            t["q4_fields"] = fields_from_parsed(p)
    return t


def targets(s: Sample) -> Dict:
    return wm38_targets(s) if s.dataset == "wm38" else wm811_targets(s)


def strat_key(s: Sample, t: Dict) -> str:
    if s.dataset == "wm38":
        return "+".join(sorted(t["types"])) if t.get("types") is not None else "?"
    return str(t.get("cls"))
