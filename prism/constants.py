"""Label vocabularies shared by every module (taken from the course spec, slides 23-31)."""
import re

TYPES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]
NUM_TYPES = len(TYPES)
NORMAL = "Normal"
WM811_CLASSES = TYPES + [NORMAL]  # index 8 == Normal
TYPE_INDEX = {t: i for i, t in enumerate(TYPES)}

# Compass directions; image top == North (verified at runtime by scripts/check_orientation.py).
DIRS8 = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
DIR_ANGLE = {d: 90.0 - 45.0 * i for i, d in enumerate(DIRS8)}  # degrees, math convention (E=0, N=90)
ORIS = ["E-W", "NE-SW", "N-S", "NW-SE"]
ORI_ANGLE = {"E-W": 0.0, "NE-SW": 45.0, "N-S": 90.0, "NW-SE": 135.0}

# Q4 field vocabularies (slide 30)
FAIL_BINS = ["<1", "1-5", "5-15", "15-40", ">=40"]
FAIL_EDGES = [1.0, 5.0, 15.0, 40.0]
SECTOR_BINS = ["0-2", "3-5", "6-9", "10-13", "14-16"]
SECTOR_EDGES = [3, 6, 10, 14]  # count < 3 -> bin 0, ...
N_MAJOR = ["0", "1", "2", "3", "4"]
SHAPES = ["compact", "elongated", "annular", "arc", "extensive"]
ZONES = ["center", "inner", "middle", "edge"]
WHERES = ["centered", "all around"] + [f"{d} side" for d in DIRS8]
ORI_VALUES = ORIS + ["-"]
NOISE = ["none", "light", "heavy"]

Q4_FIELDS = {
    "fail_bin": FAIL_BINS,
    "n_major": N_MAJOR,
    "c1_shape": SHAPES,
    "c1_zone": ZONES,
    "c1_where": WHERES,
    "c1_ori": ORI_VALUES,
    "edge_ring": SECTOR_BINS,
    "inner_ring": SECTOR_BINS,
    "noise": NOISE,
}
# fields whose value changes under a rotation / flip of the map
DIRECTIONAL_FIELDS = {"c1_where", "c1_ori"}

_ALIASES = {
    "center": "Center", "centre": "Center",
    "donut": "Donut", "doughnut": "Donut",
    "edgeloc": "Edge-Loc", "edgelocal": "Edge-Loc",
    "edgering": "Edge-Ring",
    "loc": "Loc", "local": "Loc",
    "nearfull": "Near-full", "nearful": "Near-full",
    "random": "Random",
    "scratch": "Scratch",
    "normal": NORMAL, "none": NORMAL, "nodefect": NORMAL, "nopattern": NORMAL,
}


def normalize_type(s: str):
    """Map any spelling of a defect type to its canonical name (or None)."""
    key = re.sub(r"[^a-z]", "", str(s).lower())
    return _ALIASES.get(key)


def bin_index(value, edges):
    for i, e in enumerate(edges):
        if value < e:
            return i
    return len(edges)


def fail_bin(pct: float) -> str:
    return FAIL_BINS[bin_index(pct, FAIL_EDGES)]


def sector_bin(count: int) -> str:
    return SECTOR_BINS[bin_index(count, SECTOR_EDGES)]


def n_major_label(k: int) -> str:
    return str(min(int(k), 4))
