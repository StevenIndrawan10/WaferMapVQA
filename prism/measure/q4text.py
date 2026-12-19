"""Q4 fixed-format text: parser (answer -> fields) and renderer (facts -> answer).

Reference answer (slide 29):
  About 37% of the 2061 dies fail.
  There are 3 major defect clusters.
  Cluster 1: an annular band at normalized radius 0.2-0.6, 472 dies, in the inner zone, all around.
  Cluster 2: a compact blob, 63 dies, in the middle zone, N side.
  Polar profile: failing dies dominate 0 of 16 edge sectors and 14 of 16 sectors of the best inner
  band (normalized radius 0.25-0.45).
  Background: heavy scattered failures (10.4% of dies).

`Q4Templates.fit(train_answers)` learns the exact surface phrases used by the dataset (shape stems,
number formatting, background sentences) so that rendered answers match the official format.
"""
import re
from collections import Counter, defaultdict
from typing import Dict, List

from ..constants import (DIRS8, ORIS, SHAPES, ZONES, fail_bin, n_major_label, sector_bin)

_WORDNUM = {"no": 0, "zero": 0, "one": 1, "a": 1, "single": 1, "two": 2, "three": 3, "four": 4, "five": 5}
_FLOAT = r"(\d+(?:\.\d+)?)"


def _num(s):
    s = s.lower()
    if s in _WORDNUM:
        return _WORDNUM[s]
    try:
        return float(s) if "." in s else int(s)
    except ValueError:
        return None


def _shape_of(txt):
    t = txt.lower()
    for s in ("extensive", "annular", "elongated", "arc", "compact"):
        if re.search(rf"\b{s}\b", t):
            return s
    if re.search(r"\b(streak|line|track|linear)\b", t):
        return "elongated"
    if re.search(r"\b(ring|band)\b", t):
        return "annular"
    if re.search(r"\b(blob|spot|patch)\b", t):
        return "compact"
    return None


def _where_of(txt):
    t = txt.lower()
    if "all around" in t or "all-around" in t:
        return "all around"
    if re.search(r"\bcent(er|re)d\b", t) or "at the center" in t:
        return "centered"
    m = re.search(r"\b(NE|NW|SE|SW|N|E|S|W)\s+side\b", txt)
    if m:
        return f"{m.group(1)} side"
    m = re.search(r"\b(NE|NW|SE|SW|N|E|S|W)\b(?!-)", txt)
    return f"{m.group(1)} side" if m else None


def _ori_of(txt):
    m = re.search(r"\b(NE-SW|NW-SE|E-W|N-S)\b", txt)
    if m:
        return m.group(1)
    m = re.search(r"\b(SW-NE|SE-NW|W-E|S-N)\b", txt)
    if m:
        return {"SW-NE": "NE-SW", "SE-NW": "NW-SE", "W-E": "E-W", "S-N": "N-S"}[m.group(1)]
    return "-"


def parse_cluster_line(body: str) -> Dict:
    zone = re.search(r"\bin the (\w+) zone", body, re.I)
    dies = re.search(r"(\d+)\s+dies", body)
    rad = re.search(r"radius\s+" + _FLOAT + r"\s*[-–to ]+\s*" + _FLOAT, body)
    shape = _shape_of(body.split(",")[0]) or _shape_of(body)
    z = zone.group(1).lower() if zone else None
    if z == "centre":
        z = "center"
    return {
        "shape": shape,
        "dies": int(dies.group(1)) if dies else None,
        "zone": z if z in ZONES else z,
        "where": _where_of(body.split("zone")[-1] if "zone" in body else body),
        "ori": _ori_of(body),
        "radius": (float(rad.group(1)), float(rad.group(2))) if rad else None,
        "text": body.strip(),
    }


def parse_q4(text: str) -> Dict:
    """Answer text -> {raw numbers, field values}. Missing pieces are None."""
    t = re.sub(r"[ \t]+", " ", text or "")
    out = {"fail_pct": None, "N": None, "n_major_raw": None, "clusters": [], "edge_count": None,
           "inner_count": None, "inner_band": None, "noise_pct": None, "noise": None}
    m = re.search(r"about\s+" + _FLOAT + r"\s*%\s+of\s+(?:the\s+)?(\d+)\s+dies", t, re.I)
    if m:
        out["fail_pct"], out["N"] = float(m.group(1)), int(m.group(2))
    else:
        m = re.search(_FLOAT + r"\s*%", t)
        if m:
            out["fail_pct"] = float(m.group(1))
    m = re.search(r"there (?:are|is)\s+(\w+)\s+(?:major\s+)?(?:defect\s+)?clusters?", t, re.I)
    if m:
        out["n_major_raw"] = _num(m.group(1))
    for cm in re.finditer(r"cluster\s+(\d+)\s*:\s*(.*?)(?=cluster\s+\d+\s*:|polar profile|background|$)", t,
                          re.I | re.S):
        out["clusters"].append(parse_cluster_line(cm.group(2)))
    if out["n_major_raw"] is None and out["clusters"]:
        out["n_major_raw"] = len(out["clusters"])
    m = re.search(r"(\d+)\s+of\s+16\s+edge", t, re.I)
    if m:
        out["edge_count"] = int(m.group(1))
    m = re.search(r"(\d+)\s+of\s+16\s+sectors\s+of\s+the\s+best\s+inner", t, re.I)
    if m:
        out["inner_count"] = int(m.group(1))
    m = re.search(r"best inner band\s*\((?:normalized\s+)?radius\s+" + _FLOAT + r"\s*[-–]\s*" + _FLOAT, t, re.I)
    if m:
        out["inner_band"] = (float(m.group(1)), float(m.group(2)))
    m = re.search(r"background\s*:\s*(.*)$", t, re.I | re.S)
    if m:
        b = m.group(1).lower()
        out["noise"] = "heavy" if "heavy" in b else "light" if "light" in b else \
            "none" if re.search(r"\bno\b|none|clean|negligible", b) else None
        p = re.search(_FLOAT + r"\s*%", b)
        out["noise_pct"] = float(p.group(1)) if p else None
    return out


def fields_from_parsed(p: Dict) -> Dict:
    """Parsed answer -> the 9 scored categorical fields (+ top-3 cluster tuples for cluster_f1)."""
    c1 = p["clusters"][0] if p["clusters"] else None
    f = {
        "fail_bin": fail_bin(p["fail_pct"]) if p["fail_pct"] is not None else None,
        "n_major": n_major_label(p["n_major_raw"]) if p["n_major_raw"] is not None else None,
        "c1_shape": c1["shape"] if c1 else None,
        "c1_zone": c1["zone"] if c1 else None,
        "c1_where": c1["where"] if c1 else None,
        "c1_ori": c1["ori"] if c1 else None,
        "edge_ring": sector_bin(p["edge_count"]) if p["edge_count"] is not None else None,
        "inner_ring": sector_bin(p["inner_count"]) if p["inner_count"] is not None else None,
        "noise": p["noise"],
        "clusters3": [(c["shape"], c["zone"], c["where"]) for c in p["clusters"][:3]],
    }
    return f


def rendered_fields(facts: Dict, templates=None, override=None) -> Dict:
    """Fields exactly as a scorer would read them from our rendered text (rounding included)."""
    t = templates or Q4Templates()
    return fields_from_parsed(parse_q4(t.render(facts, override)))


def fields_from_facts(facts: Dict) -> Dict:
    f = {k: facts.get(k) for k in ("fail_bin", "n_major", "c1_shape", "c1_zone", "c1_where", "c1_ori",
                                   "edge_ring", "inner_ring", "noise")}
    f["clusters3"] = [(c.shape, c.zone, c.where) for c in facts["clusters"][:3]]
    return f


# ---------------------------------------------------------------------------------------------
# Renderer with learned surface templates
# ---------------------------------------------------------------------------------------------

_DEFAULT_STEMS = {
    "compact": "a compact blob",
    "elongated": "an elongated streak along {ori}",
    "annular": "an annular band at normalized radius {r0}-{r1}",
    "arc": "an arc at normalized radius {r0}-{r1}",
    "extensive": "an extensive region",
}
_DEFAULT_NOISE = {
    "none": "Background: no scattered failures ({pct}% of dies).",
    "light": "Background: light scattered failures ({pct}% of dies).",
    "heavy": "Background: heavy scattered failures ({pct}% of dies).",
}


def _abstract_stem(stem: str) -> str:
    s = re.sub(r"(radius\s+)" + _FLOAT + r"\s*[-–]\s*" + _FLOAT, r"\1{r0}-{r1}", stem)
    s = re.sub(r"\b(NE-SW|NW-SE|E-W|N-S)\b", "{ori}", s)
    return s


_FAIL_RANGES = {"<1": (0.0, 0.9), "1-5": (1.0, 4.9), "5-15": (5.0, 14.9), "15-40": (15.0, 39.9), ">=40": (40.0, 100.0)}
_SECTOR_RANGES = {"0-2": (0, 2), "3-5": (3, 5), "6-9": (6, 9), "10-13": (10, 13), "14-16": (14, 16)}


def _snap(v, rng):
    return min(max(v, rng[0]), rng[1])


def _fmt_pct(v: float, decimals: int) -> str:
    if decimals <= 0:
        return str(int(round(v)))
    return f"{v:.{decimals}f}"


class Q4Templates:
    def __init__(self):
        self.stems = dict(_DEFAULT_STEMS)
        self.noise = dict(_DEFAULT_NOISE)
        self.pct_decimals = {b: 0 for b in ("<1", "1-5", "5-15", "15-40", ">=40")}
        self.noise_decimals = 1
        self.radius_decimals = 1
        self.count_sentence = {0: "There are no major defect clusters.", 1: "There is 1 major defect cluster.",
                               "many": "There are {k} major defect clusters."}
        self.where_fmt = {}

    # -- learning ------------------------------------------------------------------------------
    def fit(self, answers: List[str]):
        stems = defaultdict(Counter)
        noise = defaultdict(Counter)
        dec = defaultdict(Counter)
        ndec, rdec = Counter(), Counter()
        counts = defaultdict(Counter)
        for a in answers:
            if not a:
                continue
            p = parse_q4(a)
            m = re.search(r"about\s+(\d+(?:\.(\d+))?)\s*%", a, re.I)
            if m and p["fail_pct"] is not None:
                dec[fail_bin(p["fail_pct"])][len(m.group(2) or "")] += 1
            for line in re.split(r"(?<=\.)\s+(?=[A-Z])|\n", a):
                line = line.strip()
                cm = re.match(r"cluster\s+\d+\s*:\s*(.*)", line, re.I)
                if cm:
                    stem = cm.group(1).split(",")[0].strip()
                    shp = _shape_of(stem)
                    if shp:
                        stems[shp][_abstract_stem(stem)] += 1
                    rm = re.search(r"radius\s+\d+(?:\.(\d+))?", stem)
                    if rm:
                        rdec[len(rm.group(1) or "")] += 1
                bm = re.match(r"background\s*:.*", line, re.I)
                if bm and p["noise"]:
                    pm = re.search(r"(\d+(?:\.(\d+))?)\s*%", line)
                    if pm:
                        ndec[len(pm.group(2) or "")] += 1
                    noise[p["noise"]][re.sub(r"\d+(?:\.\d+)?(?=\s*%)", "{pct}", line)] += 1
                km = re.match(r"there (?:are|is)\s+(\w+)\s+.*cluster", line, re.I)
                if km:
                    k = _num(km.group(1))
                    key = k if k in (0, 1) else "many"
                    counts[key][re.sub(r"\b\d+\b", "{k}", line) if key == "many" else line] += 1
        for s, c in stems.items():
            self.stems[s] = c.most_common(1)[0][0]
        for n, c in noise.items():
            self.noise[n] = c.most_common(1)[0][0]
        for b, c in dec.items():
            self.pct_decimals[b] = c.most_common(1)[0][0]
        if ndec:
            self.noise_decimals = ndec.most_common(1)[0][0]
        if rdec:
            self.radius_decimals = rdec.most_common(1)[0][0]
        for k, c in counts.items():
            self.count_sentence[k] = c.most_common(1)[0][0]
        return self

    def to_dict(self):
        return {k: v for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, d):
        t = cls()
        t.__dict__.update(d)
        t.pct_decimals = dict(t.pct_decimals)
        t.count_sentence = {(int(k) if str(k).isdigit() else k): v for k, v in t.count_sentence.items()}
        return t

    # -- rendering -----------------------------------------------------------------------------
    def render(self, facts: Dict, field_override: Dict = None, max_clusters: int = 3) -> str:
        """facts from tools.compute_facts; field_override lets learned heads replace a field value."""
        fo = field_override or {}
        pct = facts["fail_pct"]
        if fo.get("fail_bin") and fo["fail_bin"] != fail_bin(pct):
            pct = _snap(pct, _FAIL_RANGES[fo["fail_bin"]])
        edge_c, inner_c = facts["edge_count"], facts["inner_count"]
        if fo.get("edge_ring") and fo["edge_ring"] != sector_bin(edge_c):
            edge_c = int(_snap(edge_c, _SECTOR_RANGES[fo["edge_ring"]]))
        if fo.get("inner_ring") and fo["inner_ring"] != sector_bin(inner_c):
            inner_c = int(_snap(inner_c, _SECTOR_RANGES[fo["inner_ring"]]))
        b = fail_bin(pct)
        lines = [f"About {_fmt_pct(pct, self.pct_decimals.get(b, 0))}% of the {facts['N']} dies fail."]
        k = facts["n_major_raw"]
        if "n_major" in fo and fo["n_major"] is not None:
            k_new = int(fo["n_major"])
            k = k_new if k_new < 4 else max(k, 4)
        key = k if k in (0, 1) else "many"
        lines.append(self.count_sentence[key].replace("{k}", str(k)))
        rd = self.radius_decimals
        for i, c in enumerate(facts["clusters"][:min(k, max_clusters)]):
            shape, zone, where, ori = c.shape, c.zone, c.where, c.ori
            if i == 0:
                shape = fo.get("c1_shape") or shape
                zone = fo.get("c1_zone") or zone
                where = fo.get("c1_where") or where
                ori = fo.get("c1_ori") or ori
            stem = self.stems.get(shape, _DEFAULT_STEMS.get(shape, shape))
            stem = stem.replace("{r0}", f"{c.r_lo:.{rd}f}").replace("{r1}", f"{c.r_hi:.{rd}f}")
            stem = stem.replace("{ori}", ori if ori and ori != "-" else "N-S")
            lines.append(f"Cluster {i + 1}: {stem}, {c.n} dies, in the {zone} zone, {where}.")
        lo, hi = facts["inner_band"]
        lines.append(f"Polar profile: failing dies dominate {edge_c} of 16 edge sectors and "
                     f"{inner_c} of 16 sectors of the best inner band "
                     f"(normalized radius {lo:.2f}-{hi:.2f}).")
        nz = fo.get("noise") or facts["noise"]
        lines.append(self.noise[nz].replace("{pct}", f"{100 * facts['noise_frac']:.{self.noise_decimals}f}"))
        return "\n".join(lines)
