"""Figures for the report, from files shipped in this repository (no test images: the competition data may not be
redistributed). Run from the repository root:  python scripts/make_figures.py   -> docs/figures/*.png

  fig_generator.png      wafers rendered by the inverse generator from public WM-811K, with each pattern's mask
  fig_training.png       held-out simulated score during training, both networks of the final system
  fig_kaggle.png         Kaggle public score of our visual submissions
  fig_ablation.png       the final system's components on the simulated evaluation sets (runs/ablation/ablation.json)
"""
import csv
import json
import os
import sys

sys.path.insert(0, ".")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

OUT = "docs/figures"
os.makedirs(OUT, exist_ok=True)
S1, S2, S3 = "#257de0", "#f47230", "#00b894"     # categorical slots 1-3 (validated all-pairs, light surface)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), facecolor="white")
    plt.close(fig)
    print("[fig]", os.path.join(OUT, name))


def fig_generator():
    from prism.comp2.gen import Generator, Pool
    from prism.constants import TYPES
    cfg = yaml.safe_load(open("configs/comp2_5090.yaml"))
    pool = Pool(cfg["wm811k"], cfg["split"], "simval", cfg["bg_stats"], 4000, 0)
    g = Generator(pool, seed=3)
    want = [(), ("Center",), ("Edge-Ring", "Scratch"), ("Donut", "Edge-Loc", "Scratch")]
    die = ListedColormap(["#ffffff", "#d9d9d9", "#4d4d4d"])
    fig, ax = plt.subplots(2, 4, figsize=(8, 4.8))
    for j, names in enumerate(want):
        grid, M, lab = g.sample(types=[TYPES.index(n) for n in names])
        ax[0, j].imshow(grid, cmap=die, vmin=0, vmax=2, interpolation="nearest")
        ax[0, j].set_title(f"{len(names)} type{'s' if len(names) != 1 else ''}", color=INK, fontsize=9)
        rgb = np.ones((40, 40, 3))
        rgb[grid == 1] = 0.85
        rgb[grid == 2] = 0.55
        for c, n in zip((S1, S2, S3), names):
            m = M[TYPES.index(n)]
            rgb[m] = matplotlib.colors.to_rgb(c)
        ax[1, j].imshow(rgb, interpolation="nearest")
        if names:
            ax[1, j].legend(handles=[Patch(color=c, label=n) for c, n in zip((S1, S2, S3), names)], loc="upper center",
                            bbox_to_anchor=(0.5, 0.0), frameon=False, fontsize=7.5, labelcolor=INK, handlelength=1)
        else:
            ax[1, j].text(0.5, -0.06, "normal (no pattern)", transform=ax[1, j].transAxes, ha="center", va="top",
                          color=INK, fontsize=7.5)
    for a in ax.ravel():
        a.set_xticks([])
        a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
    ax[0, 0].set_ylabel("rendered wafer", color=INK)
    ax[1, 0].set_ylabel("pattern masks", color=INK)
    save(fig, "fig_generator.png")


def curve(tag):
    R = list(csv.DictReader(open(f"runs/comp2/{tag}/val_log.csv")))
    return np.array([int(r["step"]) for r in R]), np.array([float(r["sim"]) for r in R])


def fig_training():
    fig, ax = plt.subplots(figsize=(6.5, 3))
    for (a, b, c, name) in (("fz_s41", "fe_s141", S1, "N1 (23 M)"), ("fw_s61", "fw_s161", S2, "N2 (32 M)")):
        xa, ya = curve(a)
        xb, yb = curve(b)
        x = np.concatenate([xa, xa[-1] + xb]) / 1000
        y = np.concatenate([ya, yb])
        ax.plot(x, y, color=c, lw=2)
        ax.axvline(xa[-1] / 1000, color=c, lw=1, ls=":")
        ax.text(x[-1] + 2, y[-1], name, color=INK, va="center", fontsize=8.5)
    ax.set_xlabel("training step (thousands); dotted line: start of the exact continuation (stage B)")
    ax.set_ylabel("simulated score\n(monitoring set)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_ylim(0.80, 0.97)
    save(fig, "fig_training.png")


def fig_kaggle():
    rows = [("first network (gen-1)", 0.843), ("SetProgramNet, clean split", 0.903), ("full WM-811K pool", 0.924),
            ("larger network", 0.941), ("exact continuation (N1)", 0.954), ("N1, 8-view average", 0.953),
            ("N1 + N2, 8-view average (final)", 0.963)]
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [v - 0.8 for _, v in rows], left=0.8, height=0.6, color=S1)
    for yi, (n, v) in zip(y, rows):
        ax.text(v + 0.002, yi, f"{v:.3f}", va="center", color=INK, fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([n for n, _ in rows], color=INK)
    ax.set_xlim(0.8, 0.98)
    ax.set_xlabel("Kaggle public score (500 test wafers); axis starts at 0.80")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    save(fig, "fig_kaggle.png")


def fig_ablation():
    p = "runs/ablation/ablation.json"
    res = json.load(open(p))
    rows = [("N1, one view", "fe_s141_ft|single"), ("N1, 8 views", "fe_s141_ft|canon8"),
            ("N2, 8 views", "fw_s161_ft|canon8"), ("N1 + N2, one view", "fe_s141_ft+fw_s161_ft|single"),
            ("N1 + N2, 8 views (final)", "fe_s141_ft+fw_s161_ft|canon8")]
    rows = [(n, k) for n, k in rows if k in res]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    y = np.arange(len(rows))[::-1]
    for off, (setname, lab, c) in zip((0.18, -0.18), (("held-out sources", "set A", S1), ("training sources", "set B", S2))):
        v = [res[k][setname]["score"] for _, k in rows]
        ax.barh(y + off, [x - 0.94 for x in v], left=0.94, height=0.32, color=c, label=lab,
                edgecolor="white", linewidth=1)
        for yi, x in zip(y + off, v):
            ax.text(x + 0.0004, yi, f"{x:.4f}", va="center", color=INK, fontsize=7.5)
    ax.set_yticks(y)
    ax.set_yticklabels([n for n, _ in rows], color=INK)
    ax.set_xlim(0.94, 0.97)
    ax.set_xlabel("simulated score, 4,096 wafers per set (docs/ABLATIONS.md); axis starts at 0.94")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    save(fig, "fig_ablation.png")


if __name__ == "__main__":
    for f in (fig_training, fig_kaggle, fig_ablation, fig_generator):
        f()
