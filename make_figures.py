# -*- coding: utf-8 -*-
"""make_figures.py  讀 results/*.json，畫出報告的四張圖（存到 figures）"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

import sketching as sk

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
INK, SUB, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.6,
    "xtick.labelsize": 7.2, "ytick.labelsize": 7.2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": SUB, "text.color": INK,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "mathtext.fontset": "dejavusans",
})

# 名稱、顏色、線型、marker、marker 大小、是否空心。同一方法在每張圖都用同一個顏色
STYLE = {
    "uniform":  ("Uniform sampling",      "#ec4647", "-",  "v", 4.2, False),
    "norm":     ("Norm sampling",         "#f2a600", "-",  "D", 3.6, False),
    "gaussian": ("Gaussian",              "#8c8c8c", "-",  "o", 6.4, True),
    "srht":     ("SRHT",                  "#6a4ce2", "-",  "s", 6.6, True),
    "cs":       ("CountSketch",           "#f47230", "-",  "x", 4.4, False),
    "osnap":    ("OSNAP (r=8)",           "#008a17", "-",  "^", 4.0, False),
    "ortho":    ("OrthoStack (ours)",     "#00b894", "-",  "o", 3.6, False),
    "lbsign":   ("LB-Sign (ours)",        "#257de0", "--", "o", 4.6, True),
    "lbsamp":   ("LB-Samp (ours)",        "#257de0", "-",  "o", 4.2, False),
}


def load(name):
    with open(os.path.join(HERE, "results", name + ".json")) as f:
        return json.load(f)


def out(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ---------------------------------------------------------------- 圖一：S 長什麼樣子
def fig_patterns(n=32, c=8):
    rng = np.random.default_rng(4)
    w = np.arange(1, n + 1) ** -1.5                      # 由重到輕，方便看 LB 怎麼分桶
    h = sk.lb_buckets(w / w.sum(), c)
    items = [
        ("Uniform\nsampling", sk.sampling(n, c, rng)),
        ("Gaussian", sk.gaussian(n, c, rng)),
        ("SRHT", sk.srht(n, c, rng)),
        ("Count-\nSketch", sk.countsketch(n, c, rng)),
        ("OSNAP\n(r=2)", sk.osnap(n, c, rng, 2)),
        ("OrthoStack\n(ours, r=2)", sk.orthostack(n, c, rng, 2)),
        ("LB-Sign\n(ours)", sk.lb_sign(n, c, rng, h)),
        ("LB-Samp\n(ours)", sk.lb_samp(n, c, rng, h, w)),
    ]
    cmap = LinearSegmentedColormap.from_list("d", ["#dc3c3d", "#f0f0f0", "#257de0"])
    fig, axes = plt.subplots(1, len(items), figsize=(6.3, 2.75))
    for ax, (title, S) in zip(axes, items):
        S = S.toarray() if sp.issparse(S) else S
        v = np.abs(S).max()
        ax.pcolormesh(S[::-1], cmap=cmap, vmin=-v, vmax=v, edgecolors="white", linewidth=0.5)
        ax.set_title(title, fontsize=7.4, pad=4)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("n = 32 rows", fontsize=7.4)
    axes[0].set_xlabel("c = 8", fontsize=7.4)
    fig.subplots_adjust(wspace=0.28)
    out(fig, "patterns")


# ---------------------------------------------------------------- 圖二：不偏
def fig_unbiased():
    d = load("unbiased")
    x = np.array(d["marks"])
    ours, ctrl = ["ortho", "lbsign", "lbsamp"], ["no_rescale", "no_sign"]
    fig, ax = plt.subplots(figsize=(4.4, 2.75))
    for k, y in d.items():
        if k in ("marks", "n", "c") or k in ours or k in ctrl:
            continue
        ax.plot(x, y, color="#a8a8a8", lw=1.1)
    for k in ours:
        ax.plot(x, d[k], color="#257de0", lw=1.7)
    for k, lab in zip(ctrl, ["no rescaling", "no random signs"]):
        ax.plot(x, d[k], color="#ec4647", lw=1.7)
        ax.text(x[-1] * 1.12, d[k][-1], lab, va="center", fontsize=7.6)
    ref = d["rademacher"][0] * np.sqrt(x[0] / x) * 0.55
    ax.plot(x, ref, color=SUB, lw=1.2, ls=(0, (5, 3)))
    ax.text(x[2], ref[2] * 0.72, r"slope $-1/2$", ha="right", fontsize=7.6, color=SUB)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of trials T")
    ax.set_ylabel(r"$\Vert \overline{SS^T} - I_n\Vert_F\ /\ \Vert I_n\Vert_F$")
    ax.legend([Line2D([], [], color="#a8a8a8", lw=1.3), Line2D([], [], color="#257de0", lw=1.7),
               Line2D([], [], color="#ec4647", lw=1.7)],
              ["10 existing methods", "OrthoStack, LB-Sign, LB-Samp (ours)", "biased controls"],
              frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=3,
              columnspacing=1.2, handlelength=1.6)
    out(fig, "unbiased")


# ---------------------------------------------------------------- 圖三：誤差 vs c
def fig_sweep():
    names = [("flat", "(a) flat"), ("heavy", "(b) heavy-tailed"), ("cancer", "(c) breast cancer data")]
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.75))
    keys = ["uniform", "norm", "gaussian", "srht", "cs", "ortho", "lbsign", "lbsamp"]
    for ax, (nm, title) in zip(axes, names):
        d = load("sweep_" + nm)
        c = np.array(d["c"])
        for k in keys:
            _, col, ls, mk, ms, hollow = STYLE[k]
            ax.plot(c, d["th"][k], color=col, lw=1.3, ls=ls, zorder=2)
            ax.plot(c, d["sim"][k], color=col, ls="none", marker=mk, ms=ms, zorder=3, mew=1.1,
                    mfc="none" if hollow else col, mec=col)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_title(title, loc="left")
        ax.set_xlabel("sketch size c")
        ax.xaxis.set_major_locator(FixedLocator([16, 64, 256, 1024] if nm != "cancer" else c))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        if nm == "heavy":
            ax.text(30, 0.42, r"$\sim c^{-1/2}$", fontsize=7.6, color=SUB)
            ax.text(95, 0.0036, r"$\sim c^{-1.1}$", fontsize=7.6, color=SUB, ha="right")
        else:
            ax.set_ylim(0.015, 0.45)
            ax.yaxis.set_major_locator(FixedLocator([0.02, 0.05, 0.1, 0.2, 0.4]))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0].set_ylabel(r"RMSE / ($\Vert A\Vert_F\Vert B\Vert_F$)")
    hs = []
    for k in keys:
        lab, col, ls, mk, ms, hollow = STYLE[k]
        hs.append(Line2D([], [], color=col, lw=1.3, ls=ls, marker=mk, ms=ms, mew=1.1,
                         mfc="none" if hollow else col, mec=col, label=lab))
    fig.legend(handles=hs, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13),
               columnspacing=1.6, handlelength=2.4)
    fig.subplots_adjust(wspace=0.3)
    out(fig, "sweep")


# ---------------------------------------------------------------- 圖四：尾巴
def fig_tail():
    d = load("tail")
    fig, ax = plt.subplots(figsize=(4.9, 2.9))
    keys = ["norm", "gaussian", "srht", "cs", "osnap", "ortho", "lbsign", "lbsamp"]
    for k in keys:
        lab, col, ls, *_ = STYLE[k]
        eta = np.array(d[k]["eta"])
        T = len(eta)
        ax.step(np.r_[0, eta], np.r_[T, np.arange(T, 0, -1)] / T, where="post", color=col, ls=ls,
                lw=1.6, label="Leverage-score sampling" if k == "norm" else lab)
    ax.set_yscale("log")
    ax.set_xlim(0, 1.6)
    ax.set_ylim(1 / d["T"], 1.4)
    ax.set_xlabel(r"spectral error  $\eta=\Vert U^TSS^TU-I_d\Vert_2$")
    ax.set_ylabel(r"$P(\eta > t)$")
    ax.yaxis.set_minor_locator(NullLocator())
    ax.text(1.03, 0.27, "two carriers in one bucket:\nsingular (23%)", ha="left", va="bottom", fontsize=7.6)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), handlelength=2.2)
    out(fig, "tail")


if __name__ == "__main__":
    fig_patterns()
    for f in (fig_unbiased, fig_sweep, fig_tail):
        try:
            f()
        except FileNotFoundError as e:
            print("skip", f.__name__, e)
