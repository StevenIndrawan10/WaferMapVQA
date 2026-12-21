"""Detailed pipeline figures (3 slides). Run from the gh_repo root:
python pipeline_figs.py OUT_DIR WM811K_NPZ CKPT EX_PKL [data|net|reason ...]"""
import pickle, sys
sys.path.insert(0, ".")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
import numpy as np

from prism.constants import TYPES
from prism.geometry import D4, apply_grid
from prism.comp.rules import resize40
from prism.comp2.rules import native_pattern, place, labels
from prism.comp2.gen import SETS, MIN_AREA, Generator

OUT, WM, CKPT, EXP = sys.argv[1:5]
CREAM, MUTED, LAV, ORANGE, RED, GREEN, DARK = "#F3EBDD", "#B4B8C6", "#8C93C8", "#F2A93B", "#E8735A", "#7DCB8B", "#3A3F47"
BLUE = "#6FB7F0"
plt.rcParams.update({"font.family": ["Segoe UI", "Segoe UI Symbol", "DejaVu Sans"], "font.size": 14, "text.color": CREAM})
TC = dict(zip(TYPES, [ORANGE, BLUE, GREEN, "#E7A1D0", "#F6E27A", "#C9A27E", "#9FE2E0", RED]))
SHORT = dict(zip(TYPES, ["C", "D", "EL", "ER", "L", "NF", "R", "S"]))


def save(fig, name):
    fig.savefig(f"{OUT}/{name}", transparent=True, dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(name)


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    return fig, ax


def box(ax, x, y, w, h, fc, ec=None, r=0.012, lw=0, alpha=1, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec or fc, lw=lw,
                                alpha=alpha, ls=ls))


def arrow(ax, a, b, c=MUTED, lw=2.2, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>,head_length=7,head_width=4", color=c, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def wafer_rgba(grid, masks=None, cols=None, dim=False):
    img = np.zeros(grid.shape + (4,))
    img[grid == 1] = (0.55, 0.55, 0.55, 1)
    img[grid == 2] = (0.84, 0.05, 0.05, 1)
    if masks is not None:
        img[grid >= 1] = (0.42, 0.44, 0.48, 1)
        for m, c in zip(masks, cols):
            img[m & (grid == 2)] = matplotlib.colors.to_rgba(c)
    return img


def mask_rgba(m, c, on=None):
    img = np.zeros(m.shape + (4,))
    if on is not None:
        img[on] = (0.42, 0.44, 0.48, 0.55)
    img[m] = matplotlib.colors.to_rgba(c)
    return img


def show(fig, rect, img):
    a = fig.add_axes(rect)
    a.imshow(img, interpolation="nearest")
    a.axis("off")
    return a


def cite(ax, x, y, s, ha="center", size=11.5):
    ax.text(x, y, s, ha=ha, va="top", fontsize=size, color=MUTED, style="italic", linespacing=1.25)


def ours(ax, x, y, s, ha="center", size=12.5):
    ax.text(x, y, s, ha=ha, va="top", fontsize=size, color=ORANGE, weight="bold", linespacing=1.25)


def step(ax, x, y, n, s, ha="center"):
    ax.text(x, y, f"{n}  {s}", ha=ha, va="center", fontsize=15.5, color=CREAM, weight="bold")


# ---------------------------------------------------------------------------------------------- 1. data
def data():
    z = np.load(WM, allow_pickle=True)
    grids, lab = z["grids"], z["label"]
    rng = np.random.default_rng(7)
    want = ["Donut", "Edge-Loc", "Scratch"]
    small = np.array([i for i in range(len(lab)) if max(grids[i].shape) <= 52])

    LIM = {"Donut": (90, 260), "Edge-Loc": (35, 120), "Scratch": (30, 90)}

    def clean(t):  # a source whose labelled pattern is clear: most failing dies belong to the pattern
        c = rng.choice(small[lab[small] == t], 300, replace=False)
        sc = [(native_pattern(grids[i], t).sum() / max((grids[i] == 2).sum(), 1), i) for i in c
              if LIM[t][0] <= resize40(native_pattern(grids[i], t)).sum() <= LIM[t][1]]
        return int(max(sc)[1])

    src = [clean(t) for t in want]
    cut = [resize40(native_pattern(grids[i], t)) for i, t in zip(src, want)]
    nrm_pool = small[lab[small] == "none"]
    for _ in range(2000):
        nrm = int(rng.choice(nrm_pool))
        bg = resize40(grids[nrm]).astype(np.int8)
        on = bg > 0
        if (bg == 2).sum() > 70:
            continue
        tr = [int(rng.integers(8)) for _ in want]
        rot = [apply_grid(c, D4[k]) for c, k in zip(cut, tr)]
        masks = {t: place(r, t, on) for r, t in zip(rot, want)}
        if min(m.sum() for m in masks.values()) < MIN_AREA or not Generator.visible(masks):
            continue
        fail = bg == 2
        for m in masks.values():
            fail = fail | m
        grid = np.where(on, np.where(fail, 2, 1), 0).astype(np.int8)
        L = labels(on, fail, masks)
        best = (grid, L, masks, bg, tr, rot)
        if 0.3 < max(L["area"]) < 0.75:
            break
    grid, L, masks, bg, tr, rot = best
    fig, ax = canvas(16, 7.4)
    rows = [0.64, 0.40, 0.16]
    sz = 0.18
    wsz = sz * 7.4 / 16
    X = [0.0, 0.135, 0.27]
    for x, n, t in ((X[0], "①", "Labelled maps"), (X[1], "②", "Cut the defect"), (X[2], "③", "Rotate / flip")):
        step(ax, x + wsz / 2, 0.93, n, t)
    for k, (i, t) in enumerate(zip(src, want)):
        y = rows[k]
        g = grids[i]
        show(fig, [X[0], y, wsz, sz], wafer_rgba(g))
        ax.text(X[0] + wsz + 0.006, y + sz * 0.5, t, ha="left", va="center", fontsize=12.5, color=TC[t], weight="bold",
                rotation=90)
        show(fig, [X[1], y, wsz, sz], mask_rgba(cut[k], TC[t], resize40(g) > 0))
        show(fig, [X[2], y, wsz, sz], mask_rgba(rot[k], TC[t], resize40(g) > 0))
        arrow(ax, (X[0] + wsz + 0.022, y + sz / 2), (X[1] - 0.006, y + sz / 2))
        arrow(ax, (X[1] + wsz + 0.006, y + sz / 2), (X[2] - 0.006, y + sz / 2))
        names = ["0°", "90°", "180°", "270°", "flip", "flip + 90°", "flip + 180°", "flip + 270°"]
        ax.text(X[2] + wsz / 2, y - 0.008, names[tr[k]], ha="center", va="top", fontsize=11, color=MUTED)
    ax.text(X[1] + wsz / 2, 0.085, "keep 8-connected clusters\n≥ 4 dies, ≥ 15 % of largest", ha="center", va="top",
            fontsize=10.5, color=MUTED)
    ax.text(X[2] + wsz / 2, 0.085, "random element of D4\n(8 choices)", ha="center", va="top", fontsize=10.5,
            color=MUTED)
    # union node, normal wafer above it
    ux, uy = 0.505, 0.47
    bs = 0.22
    bw = bs * 7.4 / 16
    step(ax, ux, 0.93, "④", "+ a normal wafer")
    show(fig, [ux - bw / 2, 0.64, bw, bs], wafer_rgba(bg))
    ax.text(ux + bw / 2 + 0.006, 0.75, "real 'none'\nwafer", ha="left", va="center", fontsize=11, color=MUTED)
    arrow(ax, (ux, 0.635), (ux, uy + 0.045))
    ax.add_patch(Circle((ux, uy), 0.04 * 7.4 / 16 * 2 * 0.5, fc=ORANGE, ec="none"))
    ax.text(ux, uy, "∪", ha="center", va="center", fontsize=22, color=DARK, weight="bold")
    for k in range(3):
        y = rows[k] + sz / 2
        arrow(ax, (X[2] + wsz + 0.008, y), (ux - 0.02, uy + (0.012 - 0.012 * k)), c="#9aa0ad", lw=1.6)
    ax.text(ux, uy - 0.05, "failing dies\nOR together", ha="center", va="top", fontsize=11, color=MUTED)
    # composite
    cx = 0.585
    cs = 0.42
    cw = cs * 7.4 / 16
    step(ax, cx + cw / 2, 0.93, "⑤", "Training wafer")
    arrow(ax, (ux + 0.022, uy), (cx - 0.004, uy))
    show(fig, [cx, uy - cs / 2, cw, cs], wafer_rgba(grid))
    ax.text(cx + cw / 2, uy - cs / 2 - 0.015, "clip to the wafer, drop pieces < 8 dies,\nresample if a type is hidden",
            ha="center", va="top", fontsize=11, color=MUTED, linespacing=1.25)
    # exact labels
    lx = 0.83
    ms = 0.26
    mw = ms * 7.4 / 16
    step(ax, lx + 0.085, 0.93, "⑥", "Exact labels, free")
    arrow(ax, (cx + cw + 0.004, uy + 0.12), (lx - 0.004, 0.72))
    show(fig, [lx, 0.6, mw, ms], wafer_rgba(grid, [masks[t] for t in want], [TC[t] for t in want]))
    ax.text(lx + mw + 0.006, 0.73, "mask of\nevery\ntype", ha="left", va="center", fontsize=11, color=MUTED)
    from prism.comp.rules import SHARE_BINS
    j = TYPES[L["largest"]]
    sb = ["< %d %%" % (100 * SHARE_BINS[0])] + [f"{int(100 * a)}–{int(100 * b)} %" for a, b in
                                                zip(SHARE_BINS[:-1], SHARE_BINS[1:])] + ["≥ %d %%" % (100 * SHARE_BINS[-1])]
    ans = [("Q1", f"{L['count']} types"), ("Q2", " · ".join(want)), ("Q3", f"{L['edge']} at the edge"),
           ("Q4", f"{j} covers {sb[L['share_bin']]}"), ("Q5", f"causes of {j}")]
    arrow(ax, (cx + cw + 0.004, uy - 0.08), (lx - 0.004, 0.36))
    for k, (q, s_) in enumerate(ans):
        yy = 0.52 - k * 0.062
        ax.text(lx, yy, q, fontsize=12.5, color=ORANGE, weight="bold", va="center")
        ax.text(lx + 0.03, yy, s_, fontsize=12, color=CREAM, va="center")
    ax.text(0.0, 0.0, "Built on: WM-811K (Wu et al., IEEE TSM 2015) · Cut-Paste-Learn (Dwibedi et al., ICCV 2017) · "
                      "Copy-Paste (Ghiasi et al., CVPR 2021)", fontsize=12, color=MUTED, style="italic")
    ax.text(1.0, 0.0, "Ours: the exact rules, recovered from the labelled wafers", ha="right", fontsize=12.5,
            color=ORANGE, weight="bold")
    save(fig, "p1_generator.png")


# ---------------------------------------------------------------------------------------------- 2. network
def load_n1():
    import torch
    from prism.comp2 import engine
    m, ck = engine.load(CKPT)
    return m, ck, torch


def net():
    EX = pickle.load(open(EXP, "rb"))
    grid = EX[6][0]
    m, ck, torch = load_n1()
    with torch.no_grad():
        o = m(torch.as_tensor(grid[None]).long().to(next(m.parameters()).device))
    pm = (torch.sigmoid(o["masks"][0]).cpu().numpy() > 0.5) & (grid == 2)[None]
    np.save(f"{OUT}/_n1_masks.npy", pm)
    f = 40  # N1's width (labels only)
    fig, ax = canvas(16, 8.2)
    LV = {40: 0.74, 20: 0.565, 10: 0.415, 5: 0.29}
    H = {40: 0.25, 20: 0.17, 10: 0.115, 5: 0.075}
    W = {1: 0.026, 2: 0.036, 4: 0.046}
    geo = {}

    def blk(key, x, res, mult, name, col=LAV, n=2, w=None, inner=None, sub=True):
        w = w or W[mult]
        y0 = LV[res] - H[res] / 2
        for k in range(n):
            box(ax, x + k * 0.006, y0 - k * 0.006, w, H[res], col, ec=DARK, lw=1.2, r=0.004)
        fx, fy = x + (n - 1) * 0.006, y0 - (n - 1) * 0.006  # front slab
        if inner:
            ax.text(fx + w / 2, fy + H[res] / 2, inner, ha="center", va="center", fontsize=10.5, color=DARK,
                    rotation=90, linespacing=1.1)
            ax.text(fx + w / 2, LV[res] + H[res] / 2 + 0.012, name, ha="center", va="bottom", fontsize=13,
                    color=CREAM, weight="bold")
        else:
            ax.text(fx + w / 2, fy + H[res] - 0.006, name, ha="center", va="top", fontsize=12.5, color=DARK,
                    weight="bold")
        if sub:
            ax.text(fx + w / 2, fy - 0.008, f"{res}×{res}\n{mult * f * 8} ch", ha="center", va="top", fontsize=10.5,
                    color=MUTED, linespacing=1.1)
        geo[key] = (x, fx + w, y0, fy, LV[res] + H[res] / 2)  # left, right, top-slab bottom, front bottom, top
        return fx + w

    iw = 0.25 * 8.2 / 16
    show(fig, [0.0, LV[40] - 0.125, iw, 0.25], wafer_rgba(grid))
    ax.text(iw / 2, LV[40] + 0.14, "Input 40×40", ha="center", fontsize=13.5, weight="bold")
    ax.text(iw / 2, LV[40] - 0.135, "4 channels: off · pass · fail\n+ radius (the only coordinate)", ha="center",
            va="top", fontsize=10.5, color=MUTED)
    arrow(ax, (iw + 0.004, LV[40]), (0.148, LV[40]))
    r = blk("lift", 0.15, 40, 1, "Lift", col=ORANGE, n=1, w=0.02, inner="p4m conv 5×5", sub=False)
    arrow(ax, (r + 0.002, LV[40]), (0.197, LV[40]))
    blk("e1", 0.2, 40, 1, "E1")
    blk("e2", 0.27, 20, 2, "E2")
    blk("e3", 0.345, 10, 4, "E3")
    r = blk("e4", 0.425, 5, 4, "E4")
    arrow(ax, (r + 0.002, LV[5]), (0.484, LV[5]))
    r = blk("att", 0.487, 5, 4, "Attention", col=ORANGE, n=1, w=0.05, inner=None, sub=False)
    ax.text(0.512, LV[5] - H[5] / 2 - 0.008, "2 layers over\n5×5×8 tokens,\nno positions", ha="center", va="top",
            fontsize=10.5, color=MUTED, linespacing=1.1)
    blk("d3", 0.575, 10, 2, "D3", n=1)
    blk("d2", 0.645, 20, 1, "D2", n=1)
    r = blk("d1", 0.71, 40, 1, "D1", n=1)
    arrow(ax, (r + 0.002, LV[40]), (0.757, LV[40]))
    r = blk("pool", 0.76, 40, 1, "Pool", col=ORANGE, n=1, w=0.022, inner="mean + max over\nthe 8 orientations",
            sub=False)
    arrow(ax, (r + 0.002, LV[40]), (0.802, LV[40]))
    r = blk("mask", 0.805, 40, 1, "Mask", n=1, w=0.022, inner="1×1 conv\n+ fail map", sub=False)
    # down (max-pool) and up (upsample) arrows: from the side of one block to the next
    for a_, b_ in (("e1", "e2"), ("e2", "e3"), ("e3", "e4")):
        A, B = geo[a_], geo[b_]
        arrow(ax, (A[1] + 0.003, A[3] + 0.02), (B[0] - 0.004, B[4] - 0.02), c=RED, lw=2.4)
    for a_, b_ in (("att", "d3"), ("d3", "d2"), ("d2", "d1")):
        A, B = geo[a_], geo[b_]
        arrow(ax, (A[1] + 0.003, A[4] - 0.02), (B[0] - 0.004, B[3] + 0.02), c=GREEN, lw=2.4)
    for a_, b_, res in (("e1", "d1", 40), ("e2", "d2", 20), ("e3", "d3", 10)):
        arrow(ax, (geo[a_][1] + 0.004, LV[res] + 0.03), (geo[b_][0] - 0.004, LV[res] + 0.03), c=CREAM, ls="--",
              lw=1.4)
    ax.text((geo["e1"][1] + geo["d1"][0]) / 2, LV[40] + 0.042, "skip connections (concatenate)", ha="center",
            fontsize=11, color=CREAM)
    # 8 predicted masks
    on = grid > 0
    s = 0.072
    sw = s * 8.2 / 16
    x0 = r + 0.022
    arrow(ax, (r + 0.002, LV[40]), (x0 - 0.003, LV[40]))
    for k, t in enumerate(TYPES):
        rr, c = divmod(k, 4)
        xx, yy = x0 + c * (sw + 0.003), LV[40] + 0.03 - rr * (s + 0.04)
        show(fig, [xx, yy, sw, s], mask_rgba(pm[k], TC[t], on))
        ax.text(xx + sw / 2, yy - 0.004, t, ha="center", va="top", fontsize=9.5,
                color=TC[t] if pm[k].sum() else MUTED, weight="bold" if pm[k].sum() else "normal")
    ax.text(x0 + 2 * sw + 0.005, LV[40] + 0.13, "8 type masks", ha="center", fontsize=13, weight="bold")
    # legend
    ax.text(0.0, 0.40, "→ max-pool 2×2", color=RED, fontsize=12, weight="bold")
    ax.text(0.0, 0.36, "→ upsample 2×", color=GREEN, fontsize=12, weight="bold")
    ax.text(0.0, 0.32, "orange = ours", color=ORANGE, fontsize=12, weight="bold")
    ax.text(0.0, 0.28, "E2, E3: 2nd block dilated (2)", color=MUTED, fontsize=11)
    # inset 1: residual block
    y0 = 0.035
    box(ax, 0.0, y0, 0.58, 0.16, DARK, r=0.012)
    ax.text(0.012, y0 + 0.135, "Each lavender slab = one residual block (rotation/flip-equivariant)", fontsize=12.5,
            weight="bold")
    chain = ["p4m conv\n3×3", "GroupNorm\n+ SiLU", "p4m conv\n3×3", "GroupNorm", "SE gate", "+ skip\n→ SiLU"]
    for k, s_ in enumerate(chain):
        xx = 0.012 + k * 0.094
        box(ax, xx, y0 + 0.02, 0.078, 0.085, LAV if k != 4 else "#a3a8d6", r=0.008)
        ax.text(xx + 0.039, y0 + 0.062, s_, ha="center", va="center", fontsize=11, color=DARK, linespacing=1.1)
        if k < 5:
            arrow(ax, (xx + 0.079, y0 + 0.062), (xx + 0.093, y0 + 0.062), lw=1.6)
    box(ax, 0.6, y0, 0.4, 0.16, DARK, r=0.012)
    ax.text(0.612, y0 + 0.135, "p4m conv: one learned kernel used in all 8 orientations", fontsize=12.5, weight="bold")
    K = np.array([[1, 1, 0], [1, 0, 0], [1, 0, 0]], np.int8)
    for k, tt in enumerate(D4):
        kk = apply_grid(K, tt).astype(bool)
        img = np.zeros((3, 3, 4)); img[...] = matplotlib.colors.to_rgba("#5d6270")
        img[kk] = matplotlib.colors.to_rgba(ORANGE)
        a = fig.add_axes([0.615 + k * 0.047, y0 + 0.025, 0.04 * 8.2 / 16 * 2.1, 0.085])
        a.imshow(img, interpolation="nearest"); a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_color(DARK)
    ax.text(0.0, -0.005, "Built on: U-Net (Ronneberger et al., MICCAI 2015) · group-equivariant CNN, p4m "
                         "(Cohen & Welling, ICML 2016) · ResNet (He et al., CVPR 2016) · SE (Hu et al., CVPR 2018) · "
                         "Transformer (Vaswani et al., NeurIPS 2017)", fontsize=11.5, color=MUTED, style="italic", va="top")
    ax.text(1.0, 0.985, "N1: 40 fields × 8 orientations = 320 / 640 / 1280 channels (23 M)  ·  N2: 48 fields (32 M)",
            ha="right", va="top", fontsize=12, color=MUTED)
    save(fig, "p2_unet.png")


# ---------------------------------------------------------------------------------------------- 3. reasoning
def reason():
    EX = pickle.load(open(EXP, "rb"))
    grid, M, truth, P = EX[6]
    pm = np.load(f"{OUT}/_n1_masks.npy")
    fig, ax = canvas(16, 7.6)
    # (a) type queries
    ax.text(0.0, 0.96, "①  8 type queries read the network", fontsize=15.5, weight="bold", va="top")
    for k, t in enumerate(TYPES):
        yy = 0.83 - k * 0.075
        ax.add_patch(Circle((0.025, yy), 0.016 * 7.6 / 16 * 2, fc=TC[t], ec="none"))
        ax.text(0.025, yy, SHORT[t], ha="center", va="center", fontsize=9.5, color=DARK, weight="bold")
    box(ax, 0.055, 0.5, 0.15, 0.33, LAV, r=0.01)
    ax.text(0.13, 0.665, "cross-attention\nto E4, E3, D1\nfeatures\n+ self-attention\n(2 + 1 layers)", ha="center",
            va="center", fontsize=11.5, color=DARK, linespacing=1.2)
    box(ax, 0.055, 0.25, 0.15, 0.22, ORANGE, r=0.01)
    ax.text(0.13, 0.36, "+ evidence read\nfrom each mask:\narea, radius mean/sd,\nshare beyond 0.75 R,\ncentre offset",
            ha="center", va="center", fontsize=10.5, color=DARK, linespacing=1.15)
    cite(ax, 0.13, 0.225, "object queries:\nDETR (Carion et al.,\nECCV 2020)")
    arrow(ax, (0.21, 0.55), (0.245, 0.55))
    # (b) per-type outputs
    ax.text(0.25, 0.96, "②  Scores per type", fontsize=15.5, weight="bold", va="top")
    outs = [(r"$u_t$", "is type t present?"), (r"$v_{st}$", "do s and t co-occur?"), (r"$c_k$", "prior for k types"),
            (r"$e_t$", "is t at the edge?"), (r"size$_t$", "is t the largest?"), (r"share$_t$", "its share bin")]
    for k, (a, b) in enumerate(outs):
        yy = 0.83 - k * 0.088
        box(ax, 0.25, yy - 0.032, 0.175, 0.064, DARK, r=0.008)
        ax.text(0.26, yy, a, fontsize=13, color=ORANGE, weight="bold", va="center")
        ax.text(0.31, yy, b, fontsize=11, color=CREAM, va="center")
    arrow(ax, (0.43, 0.55), (0.465, 0.55))
    # (c) set program
    ax.text(0.47, 0.96, "③  Exact posterior over all 44 sets", fontsize=15.5, weight="bold", va="top")
    box(ax, 0.47, 0.70, 0.25, 0.17, ORANGE, r=0.01)
    ax.text(0.595, 0.785, r"score$(S)=\sum_{t\in S} u_t+\sum_{s<t\in S} v_{st}+c_{|S|}$", ha="center", va="center", fontsize=17, color=DARK)
    ax.text(0.595, 0.675, "S ∈ { none · 8 singles · 15 pairs · 20 triples }  →  softmax", ha="center", va="top",
            fontsize=11, color=CREAM)
    p = P["sets"]
    o = np.argsort(-p)[:5]
    for k, i in enumerate(o):
        yy = 0.585 - k * 0.075
        name = " + ".join(TYPES[t] for t in SETS[i]) or "none"
        ax.add_patch(Rectangle((0.47, yy - 0.028), 0.2 * max(p[i], 0.008), 0.04, color=ORANGE if k == 0 else LAV))
        ax.text(0.47, yy + 0.016, name, fontsize=10.5, color=CREAM, va="bottom")
        ax.text(0.475 + 0.2 * max(p[i], 0.008), yy - 0.008, f"{p[i]:.2f}", fontsize=11, color=CREAM, va="center")
    ax.text(0.47, 0.2, "an unseen triple still gets a score:\nits parts were all learned", fontsize=11, color=MUTED,
            va="top")
    cite(ax, 0.595, 0.12, "probabilistic program executed exactly;\nneuro-symbolic VQA (Yi et al., NeurIPS 2018)")
    arrow(ax, (0.725, 0.55), (0.76, 0.55))
    # (d) answers
    ax.text(0.765, 0.96, "④  Answers = sums of P(S)", fontsize=15.5, weight="bold", va="top")
    c = P["count"]; e = P["edge"]; L = P["largest"]
    j = int(np.argmax(L[:8]))
    ans = [("Q1", r"$\Sigma_{|S|=k}\ P(S)$", f"P(3) = {c[3]:.2f}"),
           ("Q2", r"$\Sigma\ P(S)$ over sets with the option", ""),
           ("Q3", r"Poisson-binomial of $e_t,\ t\in S$", f"P(≥2) = {e[2]:.2f}"),
           ("Q4", r"$\Sigma_{S,t}\ P(S)\,P(L{=}t|S)\,P(\mathrm{bin}|t)$", ""),
           ("Q5", "largest type → its causes", f"{TYPES[j]} {L[j]:.2f}")]
    for k, (q, a, v) in enumerate(ans):
        yy = 0.84 - k * 0.088
        ax.text(0.765, yy, q, fontsize=13, color=ORANGE, weight="bold", va="center")
        ax.text(0.795, yy + 0.012, a, fontsize=11, color=CREAM, va="center")
        ax.text(0.795, yy - 0.024, v, fontsize=10.5, color=MUTED, va="center")
    box(ax, 0.765, 0.2, 0.235, 0.17, LAV, r=0.01)
    ax.text(0.8825, 0.285, "average 2 networks × 8 views\n(canonical order: rotation-proof)\n"
                           "answer = argmax P(a) / prior(a)", ha="center", va="center", fontsize=11.5, color=DARK,
            linespacing=1.3)
    cite(ax, 0.8825, 0.18, "prior correction (Saerens et al., 2002) ·\nensembles (Lakshminarayanan et al., 2017)")
    ax.text(0.0, 0.035, "Ours: one joint posterior → the 5 answers can never contradict each other; "
                        "decision rule matched to balanced accuracy", fontsize=13, color=ORANGE, weight="bold")
    save(fig, "p3_reasoning.png")


if __name__ == "__main__":
    for fn in sys.argv[5:]:
        globals()[fn]()
