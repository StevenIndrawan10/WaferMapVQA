"""Parse answer strings / option texts into structured targets."""
import re
from typing import Dict, List, Optional

from ..constants import NORMAL, TYPES, normalize_type

_TYPE_PATTERNS = [
    ("Edge-Loc", r"edge[\s_\-]*loc(?:al)?\b"),
    ("Edge-Ring", r"edge[\s_\-]*ring"),
    ("Near-full", r"near[\s_\-]*full"),
    ("Center", r"\bcent(?:er|re)\b(?![\s\-]*(?:to|of|-dispensed|zone))"),
    ("Donut", r"\b(?:donut|doughnut)\b"),
    ("Loc", r"(?<![\w\-])loc\b"),
    ("Random", r"\brandom\b"),
    ("Scratch", r"\bscratch\b"),
    (NORMAL, r"\bnormal\b|\bno defect|\bnone\b|\bdefect[- ]free\b|\bclean\b"),
]


def find_types(text: str) -> List[str]:
    """All defect types mentioned in a free-text string (in order of appearance)."""
    t = (text or "").lower()
    hits = []
    for name, pat in _TYPE_PATTERNS:
        for m in re.finditer(pat, t):
            hits.append((m.start(), name))
    hits.sort()
    out = []
    for _, n in hits:
        if n not in out:
            out.append(n)
    return out


def parse_type_list(ans: str) -> List[str]:
    if ans is None:
        return []
    out = []
    for part in re.split(r"[,;/]|\band\b", ans):
        t = normalize_type(part)
        if t and t != NORMAL and t not in out:
            out.append(t)
    if not out:  # free text fallback
        out = [t for t in find_types(ans) if t != NORMAL]
    return out


def types_to_multihot(types: List[str]):
    import numpy as np
    v = np.zeros(len(TYPES), dtype=np.float32)
    for t in types:
        if t in TYPES:
            v[TYPES.index(t)] = 1.0
    return v


def parse_list(ans: str) -> List[str]:
    """Comma separated list, but commas inside parentheses are kept."""
    if not ans:
        return []
    parts, depth, cur = [], 0, ""
    for ch in ans:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(depth - 1, 0)
        if ch in ",;" and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    out = []
    for p in parts:
        p = re.sub(r"\s+", " ", p).strip(" .")
        if p and p.lower() not in ("none", "n/a", "-") and p not in out:
            out.append(p)
    return out


def norm_item(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower().rstrip("."))


def parse_yes_no(ans: str) -> Optional[int]:
    if ans is None:
        return None
    a = ans.strip().lower()
    if a.startswith("yes") or a in ("y", "true", "1", "defective"):
        return 1
    if a.startswith("no") or a in ("n", "false", "0", "normal"):
        return 0
    return None


# ---------------------------------------------------------------------------------------------
# Q5 (WM38) options: "Dominant: X (gloss): cause. Also present: Y (gloss): cause."
# ---------------------------------------------------------------------------------------------

_ENTRY_START = re.compile(r"(Edge[\s_\-]*Loc|Edge[\s_\-]*Ring|Near[\s_\-]*full|Center|Centre|Donut|Loc|Random|Scratch)\s*\(",
                          re.I)


def parse_cause_option(text: str) -> Dict:
    text = re.sub(r"\s+", " ", text or "").strip()
    out = {"dominant": None, "also": [], "causes": {}, "text": text}
    m = re.search(r"dominant\s*:\s*(.*?)(?=also present\s*:|$)", text, re.I)
    dom_part = m.group(1) if m else text
    also_part = ""
    m2 = re.search(r"also present\s*:\s*(.*)$", text, re.I)
    if m2:
        also_part = m2.group(1)

    def _entries(part):
        """Split 'Name (gloss): cause. Name2 (gloss): cause' into [(type, cause), ...]."""
        res = []
        starts = [m for m in _ENTRY_START.finditer(part)]
        for i, m in enumerate(starts):
            end = starts[i + 1].start() if i + 1 < len(starts) else len(part)
            seg = part[m.start():end]
            name = normalize_type(m.group(1))
            cause = seg.split(")", 1)[1] if ")" in seg else seg
            cause = cause.lstrip(" :").strip(" .;")
            if name:
                res.append((name, cause))
        if not res:
            for n in find_types(part.split("(")[0]):
                res.append((n, part))
        return res

    d = _entries(dom_part)
    if d:
        out["dominant"] = d[0][0]
        out["causes"][d[0][0]] = d[0][1]
    for name, cause in _entries(also_part):
        if name not in out["also"] and name != out["dominant"]:
            out["also"].append(name)
            out["causes"][name] = cause
    return out


def option_class(text: str) -> Optional[str]:
    """Best guess of the class an option names (WM811 Q2-style options)."""
    t = normalize_type(text)
    if t:
        return t
    f = find_types(text)
    return f[0] if f else None
