"""Figures 1-4 of the report -> docs/figures/report/ (Figure 4 runs the held-out network on a GPU).

python scripts/report_figures.py
"""

import json, os
import _bootstrap
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Patch

from prism.constants import TYPES
from prism.geometry import D4, apply_grid
from prism.comp2 import engine as E
from prism.comp2.evalsim import answers
from prism.comp2.gen import Pool, Generator, SETS
from prism.comp2.rules import place, labels

O = "docs/figures/report/"
os.makedirs(O, exist_ok=True)
plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "savefig.dpi": 400, "font.size": 8})
COL = {
    "Center": "#c98500",
    "Donut": "#2a78d6",
    "Edge-Loc": "#8a5a3c",
    "Edge-Ring": "#d55181",
    "Loc": "#eb6834",
    "Near-full": "#555555",
    "Random": "#1baf7a",
    "Scratch": "#008300",
}
INK = "#111111"
G1 = "#eef1f6"
BL = "#dbe7f7"
BE = "#3b6fb0"
OR = "#fde7cf"
OE = "#c7751a"
GR = "#e3f1e4"
GE = "#4b8a50"
GY = "#f2f2f2"
GEY = "#8a8a8a"
hx = lambda c: np.array(matplotlib.colors.to_rgb(c))


def rgb(grid):
    a = np.ones((40, 40, 3))
    a[grid == 1] = 0.8
    a[grid == 2] = hx("#c8281e")
    return a


def over(grid, masks, base=0.86, fail=0.62):
    a = np.ones((40, 40, 3))
    a[grid == 1] = base
    a[grid == 2] = fail if fail else base
    for t, m in masks.items():
        a[m] = hx(COL[t])
    return a


def canvas(w, h):
    f = plt.figure(figsize=(w, h))
    ax = f.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return (f, ax)


def im(ax, a, x, y, s):
    ax.imshow(a, extent=(x - s / 2, x + s / 2, y - s / 2, y + s / 2), interpolation="nearest", aspect="auto", zorder=3)


def T(ax, x, y, s, fs=7.5, **k):
    k = {"ha": "center", "va": "center", "color": INK, **k}
    return ax.text(x, y, s, fontsize=fs, zorder=6, **k)


def box(ax, x, y, w, h, s="", fc=BL, ec=BE, fs=7.5, lw=0.8, **k):
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.04", fc=fc, ec=ec, lw=lw, zorder=2
        )
    )
    if s:
        T(ax, x, y, s, fs, linespacing=1.15, **k)


def arr(ax, x0, y0, x1, y1, c="#333333", lw=0.9, ls="-", cs=None):
    ax.annotate(
        "",
        (x1, y1),
        (x0, y0),
        arrowprops=dict(
            arrowstyle="-|>,head_width=.13,head_length=.28",
            color=c,
            lw=lw,
            ls=ls,
            shrinkA=0,
            shrinkB=0,
            connectionstyle=cs,
        ),
        zorder=4,
    )


def line(ax, xs, ys, c="#333333", lw=0.9, ls="-"):
    ax.plot(xs, ys, c=c, lw=lw, ls=ls, zorder=1, solid_capstyle="round")


# one generated wafer with its parts
cfg = yaml.safe_load(open("configs/comp2_5090.yaml"))
P = Pool(cfg["wm811k"], "runs/comp2/split.npz", "simval", cfg["bg_stats"], 4000, 0)
want = ["Donut", "Edge-Ring", "Scratch"]
r = np.random.default_rng(11)
while True:
    bg = apply_grid(P.normal(r), D4[r.integers(8)])
    on = bg > 0
    M = {}
    for t in want:
        M[t] = place(apply_grid(P.defects[t][r.integers(len(P.defects[t]))], D4[r.integers(8)]), t, on)
    if min((m.sum() for m in M.values())) < 30 or not Generator.visible(M):
        continue
    if M["Donut"].sum() < 230 or M["Edge-Ring"].sum() < 70 or M["Scratch"].sum() < 32:
        continue
    fail = bg == 2
    for m in M.values():
        fail = fail | m
    lab = labels(on, fail, M)
    if lab["edge"] == 1 and 0.03 < (bg == 2).sum() / on.sum() < 0.1:
        break
grid = np.where(on, np.where(fail, 2, 1), 0)
share = ["< 38%", "38–49%", "49–64%", "≥ 64%"][lab["share_bin"]]
big = TYPES[lab["largest"]]
assert big == "Donut"
ANS = [("Q1", "3 types"), ("Q2", "Scratch"), ("Q3", "1 at the edge"), ("Q4", share), ("Q5", "Thin-film dep.")]


def dots(ax, x0, y0, dx, dy, hi=None, r=0.017, cell=0.105):
    """the 44 sets in rows of 0/1/2/3 types"""
    rows = (
        [[s for s in SETS if len(s) == 0], [s for s in SETS if len(s) == 1]]
        + [[s for s in SETS if len(s) == 2][i : i + 8] for i in (0, 8)]
        + [[s for s in SETS if len(s) == 3][i : i + 10] for i in (0, 10)]
    )
    for j, row in enumerate(rows):
        for i, s in enumerate(row):
            (x, y) = (x0 + i * dx, y0 - j * dy)
            h = hi is not None and set(s) == hi
            ax.add_patch(
                Rectangle(
                    (x - cell / 2, y - dy * 0.4),
                    cell,
                    dy * 0.8,
                    fc=OR if h else "white",
                    ec=OE if h else "#9a9a9a",
                    lw=1.2 if h else 0.4,
                    zorder=3 if h else 2,
                )
            )
            for k, t in enumerate(s):
                ax.add_patch(
                    Circle((x + (k - (len(s) - 1) / 2) * cell * 0.3, y), r * 0.8, fc=COL[TYPES[t]], ec="none", zorder=5)
                )


HI = {TYPES.index(t) for t in want}

# Fig 1
(W, H) = (6.77, 3.36)
(f, ax) = canvas(W, H)
ax.add_patch(
    FancyBboxPatch(
        (0.03, 1.72),
        W - 0.06,
        1.61,
        boxstyle="round,pad=0,rounding_size=.06",
        fc="#fbf7ef",
        ec="#d8c9a8",
        lw=0.7,
        zorder=0,
    )
)
ax.add_patch(
    FancyBboxPatch(
        (0.03, 0.03),
        W - 0.06,
        1.61,
        boxstyle="round,pad=0,rounding_size=.06",
        fc="#f4f7fb",
        ec="#b9c8dc",
        lw=0.7,
        zorder=0,
    )
)
T(ax, 0.12, 3.2, "(a) Training: wafers are generated with exact labels", 8.5, ha="left", weight="bold")
T(ax, 0.12, 1.51, "(b) Inference: only the test image is used", 8.5, ha="left", weight="bold")
for t, y in zip(want, (2.86, 2.43, 2.0)):
    im(ax, over(np.where(on, 1, 0), {t: M[t]}), 0.75, y, 0.42)
    T(ax, 0.5, y, t, 7.5, ha="right")
T(ax, 1.1, 2.43, "+", 13)
im(ax, rgb(bg), 1.52, 2.47, 0.6)
T(ax, 1.52, 2.07, "normal wafer", 7.5)
arr(ax, 1.88, 2.47, 2.1, 2.47)
im(ax, rgb(grid), 2.6, 2.47, 0.92)
T(ax, 2.6, 1.9, "generated wafer", 7.5)
arr(ax, 3.12, 2.47, 3.32, 2.47)
im(ax, over(grid, M), 3.7, 2.54, 0.68)
T(ax, 3.7, 1.98, "one mask per pattern\n+ five exact answers", 7.5, linespacing=1.1)
arr(ax, 4.1, 2.47, 4.3, 2.47)
for i, (a, b, c) in enumerate(
    [
        ("Stage A", "varied\npatterns", "100–150k steps"),
        ("Stage B", "exact\nstyle", "25k steps"),
        ("Stage C", "+ 520 real\nanswers", "4k steps"),
    ]
):
    x = 4.66 + i * 0.79
    box(ax, x, 2.47, 0.66, 0.86, "", OR if i == 2 else BL, OE if i == 2 else BE)
    T(ax, x, 2.76, a, 7.5, weight="bold")
    T(ax, x, 2.5, b, 7.2, linespacing=1.05)
    T(ax, x, 2.17, c, 6.4, color="#444444")
    if i < 2:
        arr(ax, x + 0.34, 2.47, x + 0.45, 2.47)
im(ax, rgb(grid), 0.5, 0.78, 0.74)
T(ax, 0.5, 0.27, "test wafer\n(40 × 40 dies)", 7.5, linespacing=1.1)
arr(ax, 0.9, 0.78, 1.07, 0.78)
for i, t in enumerate(D4):
    im(ax, rgb(apply_grid(grid, t)), 1.25 + i % 4 * 0.29, 0.93 - i // 4 * 0.3, 0.265)
T(ax, 1.69, 0.27, "8 rotations / flips\nin a fixed order", 7.5, linespacing=1.1)
arr(ax, 2.3, 0.78, 2.47, 0.78)
line(ax, [2.47, 2.47], [0.5, 1.06])
arr(ax, 2.47, 1.06, 2.6, 1.06)
arr(ax, 2.47, 0.5, 2.6, 0.5)
box(ax, 2.98, 1.06, 0.74, 0.36, "Network N1\n23.25 M", fs=7.2)
box(ax, 2.98, 0.5, 0.74, 0.36, "Network N2\n32.10 M", fs=7.2)
line(ax, [3.36, 3.47, 3.47], [1.06, 1.06, 0.5])
line(ax, [3.36, 3.47], [0.5, 0.5])
arr(ax, 3.47, 0.78, 3.58, 0.78)
box(ax, 3.83, 0.78, 0.48, 0.42, "average\nof 16", GY, GEY, fs=7.2)
arr(ax, 4.08, 0.78, 4.24, 0.78)
dots(ax, 4.34, 1.13, 0.112, 0.135, HI)
T(ax, 4.84, 0.27, "one probability for each\nof the 44 defect sets", 7.5, linespacing=1.1)
arr(ax, 5.47, 0.78, 5.63, 0.78)
for i, (q, s) in enumerate(ANS):
    y = 1.28 - i * 0.235
    box(ax, 6.18, y, 1.06, 0.2, "", OR, OE, lw=0.6)
    T(ax, 5.71, y, q, 7.2, ha="left", weight="bold")
    T(ax, 5.92, y, s, 7.2, ha="left")
f.savefig(O + "fig1.png")
plt.close(f)

# Fig 2 architecture
(W, LO, HI_) = (6.77, 0.0, 4.92)
(f, ax) = canvas(W, HI_)
ax.set_ylim(LO, HI_)
f.set_size_inches(W, HI_ - LO)
FB = "#2f6db5"
FO = "#c7751a"
O2 = 1.36
ya = 2.72 + O2


def link(xs, ys, c):
    ax.plot(xs, ys, c="white", lw=4, zorder=4.5, solid_capstyle="butt")
    ax.plot(
        xs[:-1] + [xs[-1]],
        ys[:-1] + [ys[-1] + 0.05],
        c=c,
        lw=1.3,
        zorder=4.6,
        solid_capstyle="butt",
        solid_joinstyle="miter",
    )
    ax.annotate(
        "",
        (xs[-1], ys[-1]),
        (xs[-1], ys[-1] + 0.12),
        arrowprops=dict(arrowstyle="-|>,head_width=.15,head_length=.3", color=c, lw=1.3, shrinkA=0, shrinkB=0),
        zorder=4.7,
    )


ax.add_patch(
    FancyBboxPatch(
        (0.02, 1.93),
        W - 0.04,
        1.05,
        boxstyle="round,pad=0,rounding_size=.05",
        fc="#fbf8f1",
        ec="#d8c9a8",
        lw=0.7,
        zorder=0,
    )
)
T(ax, 0.05, 3.53 + O2 - 0.06, "(a) Perception: rotation-equivariant U-Net", 8.5, ha="left", weight="bold")
im(ax, rgb(grid), 0.36, ya, 0.6)
T(ax, 0.36, ya - 0.45, "Input 40×40×4", 6.6)
B = [
    ("Lift", "40×40", "320", 1.0, OR, OE, 1),
    ("E1", "40×40", "320", 1.0, BL, BE, 2),
    ("E2", "20×20", "640", 0.78, BL, BE, 2),
    ("E3", "10×10", "1280", 0.58, BL, BE, 2),
    ("E4", "5×5", "1280", 0.42, BL, BE, 2),
    ("Attn", "5×5", "1280", 0.42, OR, OE, 2),
    ("D3", "10×10", "640", 0.58, GR, GE, 1),
    ("D2", "20×20", "320", 0.78, GR, GE, 1),
    ("D1", "40×40", "320", 1.0, GR, GE, 1),
    ("Pool", "40×40", "80", 1.0, GY, GEY, 1),
    ("Mask", "40×40", "8", 1.0, OR, OE, 1),
]
KN = ["5×5", "3×3", "3×3", "3×3", "3×3", "4 heads", "3×3", "3×3", "3×3", "–", "1×1"]
X = np.linspace(0.92, 5.02, len(B))
pos = {}
for x, (n, sz, ch, h, fc, ec, k), kn in zip(X, B, KN):
    for q in range(k)[::-1]:
        ax.add_patch(Rectangle((x - 0.085 + q * 0.04, ya - h / 2 + q * 0.03), 0.17, h, fc=fc, ec=ec, lw=0.8, zorder=3))
    pos[n] = (x, h)
    T(ax, x, ya - 0.63, n, 7.4, weight="bold")
    T(ax, x, ya - 0.755, sz, 6.6)
    T(ax, x, ya - 0.86, ch, 6.6)
    T(ax, x, ya - 0.965, kn, 6.6)
[
    T(ax, 0.36, ya - d, q, 6.6, color="#555555")
    for (d, q) in ((0.755, "grid size"), (0.86, "channels"), (0.965, "filter size"))
]
arr(ax, 0.67, ya, X[0] - 0.09, ya)
for i in range(len(B) - 1):
    arr(ax, X[i] + 0.09 + (0.045 if B[i][6] == 2 else 0), ya, X[i + 1] - 0.09, ya, lw=0.8)
for a, b, y in (("E1", "D1", 0.66), ("E2", "D2", 0.52), ("E3", "D3", 0.38)):
    (xa, ha) = pos[a]
    (xb, hb) = pos[b]
    line(ax, [xa, xa, xb], [ya + ha / 2 + 0.03, ya + y, ya + y], "#7a7a7a", 0.8, (0, (3, 2)))
    arr(ax, xb, ya + y, xb, ya + hb / 2 + 0.01, "#7a7a7a", 0.8)
T(ax, 3.38, ya + 0.72, "skip connections", 6.8, color="#555555")
arr(ax, X[-1] + 0.09, ya, 5.27, ya)
for i, t in enumerate(TYPES):
    x = 5.46 + i % 4 * 0.35
    y = ya + 0.26 - i // 4 * 0.52
    im(ax, over(np.where(on, 1, 0), {t: M[t]} if t in M else {}, base=0.88), x, y, 0.31)
    T(ax, x, y - 0.215, t, 5.6, color=INK)
T(ax, 5.98, ya + 0.56, "8 soft masks: 40×40×8", 7.4, weight="bold")

# (b) link
T(ax, 0.09, 2.86, "(b) Links between the parts", 8.5, ha="left", weight="bold")
box(ax, 2.3, 2.33, 2.3, 0.66, "", "white", FB, lw=1)
T(ax, 2.3, 2.55, "Link 1. Image tokens: 225 × 256", 7.6, weight="bold")
for x, s, w in (
    (1.62, "E3: 10×10\n100 tokens", 0.7),
    (2.3, "Attn: 5×5\n25 tokens", 0.58),
    (2.98, "Pool → 10×10\n100 tokens", 0.74),
):
    box(ax, x, 2.23, w - 0.05, 0.29, s, BL, BE, 6.4, 0.5)
box(ax, 5.24, 2.33, 2.8, 0.66, "", "white", FO, lw=1)
T(ax, 5.24, 2.55, "Link 2. Mask evidence, one row per type: 8 × 256", 7.6, weight="bold")
box(ax, 4.62, 2.23, 1.42, 0.29, "8 measurements per mask: 8×8\n(area, radius, edge share, …)", OR, OE, 6.4, 0.5)
T(ax, 5.415, 2.23, "+", 9)
box(ax, 6.03, 2.23, 1.1, 0.29, "image features averaged\ninside the mask: 8×80", OR, OE, 6.4, 0.5)
top = ya - 1.04
link([pos["E3"][0]] * 2, [top, 2.67], FB)
link([pos["Attn"][0]] * 2, [top, 2.67], FB)
ax.plot([pos["Pool"][0]] * 2, [top, 2.8], c=FB, lw=1.3, zorder=4.6)
link([pos["Pool"][0], 3.33, 3.33], [2.82, 2.82, 2.67], FB)
link([pos["Pool"][0]] * 2, [2.83, 2.67], FB)
link([5.98, 5.98], [ya - 0.55, 2.67], FO)

# (c) reasoning
yb = 0.82
hb = 1.06
tp = yb + hb / 2
T(ax, 3.42, 1.51, "(c) Reasoning: one distribution over defect sets", 8.5, ha="left", weight="bold")


def col(x, w, title, fc, ec):
    box(ax, x, yb, w, hb, "", fc, ec)
    T(ax, x, tp - 0.1, title, 7.2, weight="bold")


col(0.4, 0.68, "8 type queries", GY, GEY)
for i, t in enumerate(TYPES):
    ax.add_patch(Circle((0.17, 1.13 - i * 0.107), 0.026, fc=COL[t], ec="none", zorder=5))
    T(ax, 0.24, 1.13 - i * 0.107, t, 6.4, ha="left")


def ql(x, title):
    col(x, 0.84, title, BL, BE)
    for i, s in enumerate(("cross-attention", "self-attention", "feed-forward")):
        box(ax, x, 1.04 - i * 0.255, 0.74, 0.19, s, "white", FB if i == 0 else BE, 6.6, 1.2 if i == 0 else 0.5)


ql(1.34, "Query layer ×2")
ql(2.8, "Query layer ×1")
ax.add_patch(Circle((2.07, yb), 0.1, fc="white", ec=FO, lw=1.1, zorder=5))
T(ax, 2.07, yb, "+", 10)
link([1.34, 1.34], [2.0, tp + 0.01], FB)
link([2.8, 2.8], [2.0, tp + 0.01], FB)
link([4.1, 4.1, 2.07, 2.07], [2.0, 1.7, 1.7, yb + 0.11], FO)
T(ax, 0.09, 1.7, "Link 1 is read by\ncross-attention", 6.8, ha="left", color=FB, linespacing=1.05, weight="bold")
T(ax, 2.86, 1.79, "Link 2 is added to the queries", 6.5, color=FO, ha="left", weight="bold")
col(3.93, 1.08, "Output scores", OR, OE)
for i, (a, b, z) in enumerate(
    [
        ("$u_t$", "type present", "8"),
        ("$v_{st}$", "pair of types", "28"),
        ("$c_k$", "number of types", "4"),
        ("$e_t$", "edge zone", "8"),
        ("$s_t$", "size", "8"),
        ("$b_t$", "share range", "8×4"),
    ]
):
    T(ax, 3.49, 1.13 - i * 0.138, a, 7.4)
    T(ax, 3.61, 1.13 - i * 0.138, b, 6.4, ha="left")
    T(ax, 4.43, 1.13 - i * 0.138, z, 6.6, ha="right", weight="bold")
col(5.16, 0.98, "44 defect sets", OR, OE)
dots(ax, 4.755, 1.12, 0.09, 0.124, HI, r=0.013, cell=0.081)
T(ax, 5.16, 0.345, "softmax: 44 values", 6.6)
for i, s in enumerate(("Q1 how many", "Q2 which one", "Q3 edge zone", "Q4 largest share", "Q5 not a cause")):
    box(ax, 6.27, 1.25 - i * 0.215, 0.84, 0.18, s, GR, GE, 6.6, 0.6)
for a, b in ((0.74, 0.92), (1.76, 1.96), (2.18, 2.38), (3.22, 3.38), (5.65, 5.84)):
    arr(ax, a, yb, b, yb)
arr(ax, 4.47, yb, 4.66, yb)
T(ax, 4.568, yb + 0.09, "$u,v,c$", 6.4)
for x in (0.4, 1.34, 2.8):
    T(ax, x, 0.21, "8 × 256", 6.8, weight="bold")
line(ax, [3.93, 3.93, 6.27], [yb - hb / 2, 0.17, 0.17])
arr(ax, 6.27, 0.17, 6.27, 0.295)
T(ax, 5.1, 0.09, "$e_t$, $s_t$, $b_t$ are combined with the set probabilities for Q3–Q5", 6.8)
f.savefig(O + "fig2.png")
plt.close(f)

# Fig 3 by count
J = json.load(open("runs/ablation/by_count_setA.json"))
V = json.load(open("runs/baseline/vit_tiny/result.json"))
bc = lambda k: [J[k]["by_count"][str(c)]["mean5"] for c in range(4)]
vit = [V["d4"]["by_count"][str(c)]["mean5"] for c in range(4)]
R = json.load(open("runs/baseline/resnet18/result.json"))["d4"]["by_count"]
res = [R[str(c)]["mean5"] for c in range(4)]
vlm = json.load(open("runs/vlm/gen/eval_grpo.json"))["setA"]["acc_by_count"]
vlm = [vlm[str(c)] for c in range(4)]
ser = [
    ("SetProgramNet + fine-tuning", bc("nt_s51_ft|canon8"), "#c7751a", "o"),
    ("ResNet-18", res, "#2a78d6", "s"),
    ("ViT-Tiny", vit, "#008300", "^"),
    ("VLM (SFT + GRPO)", vlm, "#6b6b6b", "D"),
]
f = plt.figure(figsize=(3.25, 2.05))
ax = f.add_axes([0.125, 0.15, 0.86, 0.64])
for n, v, c, m in ser:
    ax.plot(range(4), v, color=c, marker=m, ms=4.5, lw=1.5, label=n, mec="white", mew=0.6)
for c in range(4):
    ax.text(c, ser[0][1][c] + 0.022, f"{ser[0][1][c]:.3f}", ha="center", fontsize=7, color=INK)
ax.text(2, ser[3][1][2] - 0.05, f"{vlm[2]:.3f}", ha="center", fontsize=7)
ax.text(3, ser[3][1][3] - 0.05, f"{vlm[3]:.3f}", ha="center", fontsize=7)
ax.set_ylim(0.5, 1.06)
ax.set_xlim(-0.25, 3.25)
ax.set_xticks(range(4))
ax.set_xticklabels(["0", "1", "2", "3"])
ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
ax.set_xlabel("number of defect types on the wafer", fontsize=8, labelpad=2)
ax.set_ylabel("mean accuracy, Q1–Q5", fontsize=8, labelpad=2)
ax.grid(axis="y", color="#e4e4e4", lw=0.6)
ax.set_axisbelow(True)
ax.tick_params(labelsize=7.5, length=2)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
f.legend(
    *ax.get_legend_handles_labels(),
    loc="upper center",
    ncol=2,
    frameon=False,
    fontsize=7.2,
    bbox_to_anchor=(0.54, 1.01),
    columnspacing=1,
    handlelength=1.6,
    labelspacing=0.25,
)
f.savefig(O + "fig3.png")
plt.close(f)

# Fig 4 qualitative
cfg = {**yaml.safe_load(open("configs/comp2_5090.yaml")), "split": "runs/comp2/split.npz"}
sv = E.SimVal(cfg, 600, 777, "simval")
pool = Pool(cfg["wm811k"], cfg["split"], "simval", cfg["bg_stats"], 20000, 777)
b = Generator(pool, cfg.get("count_probs", (0.08, 0.22, 0.22, 0.48)), seed=777).batch(600)
assert (b["grid"].numpy() == sv.grids).all()
m = E.load("runs/comp2/nt_s51_ft/best.pt")[0].eval()
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    o = [m(torch.from_numpy(sv.grids[i : i + 16].astype(np.int64)).cuda()) for i in range(0, 600, 16)]
o = {k: torch.cat([x[k].float() for x in o]) for k in o[0]}
q = {k: v.cpu().numpy() for (k, v) in m.marginals(o).items()}
a = answers(q, sv)
z = dict(
    grid=sv.grids,
    true=b["masks"].numpy(),
    pred=(torch.sigmoid(o["masks"]) > 0.5).cpu().numpy(),
    sets=q["sets"],
    set_true=b["set"].numpy(),
    y=np.stack([sv.y["count"], [w for (_, w) in sv.q2], sv.y["edge"], sv.y["share"], sv.largest], 1),
    a=np.stack([a["count"], a["q2"], a["edge"], a["share"], a["largest"]], 1),
)
ps = z["sets"].argmax(1)
ok = (z["y"] == z["a"]).all(1) & (ps == z["set_true"])
n = z["y"][:, 0]
nm = lambda k: " + ".join((TYPES[t] for t in SETS[k])) or "none"
pick = [11, 9, 1, 7]
(f, ax) = canvas(3.25, 3.0)
f.set_size_inches(3.25, 3.13)
ax.set_ylim(0.17, 3.3)
for j, i in enumerate(pick):
    x = 0.62 + j * 0.76
    g = z["grid"][i]
    tm = {TYPES[t]: z["true"][i][t] for t in SETS[z["set_true"][i]]}
    pm = {TYPES[t]: z["pred"][i][t] & (g == 2) for t in SETS[ps[i]]}
    im(ax, rgb(g), x, 2.76, 0.7)
    im(ax, over(g, tm), x, 2.0, 0.7)
    im(ax, over(g, pm), x, 1.24, 0.7)
    good = z["y"][i] == z["a"][i]
    T(ax, x, 3.2, f"({'abcd'[j]})", 8, weight="bold")
    for q in range(5):
        T(ax, x - 0.28 + q * 0.14, 0.74, f"Q{q + 1}", 6.2)
        T(
            ax,
            x - 0.28 + q * 0.14,
            0.62,
            "✓" if good[q] else "✗",
            7.5,
            color="#1d7a2a" if good[q] else "#c8281e",
            family="DejaVu Sans",
            weight="bold",
        )
for y, s in ((2.76, "input"), (2.0, "true\npatterns"), (1.24, "predicted\npatterns"), (0.68, "answers")):
    ax.text(0.13, y, s, rotation=90, fontsize=7.2 if y > 0.8 else 6.4, ha="center", va="center", linespacing=1)
used = [
    t for t in TYPES if any((TYPES.index(t) in SETS[z["set_true"][i]] or TYPES.index(t) in SETS[ps[i]] for i in pick))
]
f.legend(
    handles=[Patch(color=COL[t], label=t) for t in used],
    loc="lower center",
    ncol=min(6, len(used)) if len(used) < 4 else 3,
    frameon=False,
    fontsize=7.2,
    handlelength=0.9,
    handleheight=0.8,
    columnspacing=1.2,
    labelspacing=0.3,
    bbox_to_anchor=(0.53, 0),
)
f.savefig(O + "fig4.png")
plt.close(f)
print(pick, [nm(z["set_true"][i]) + " -> " + nm(ps[i]) for i in pick])
