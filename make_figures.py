#!/usr/bin/env python3
"""Report figures.
python make_figures.py   -> results/figures/fig{1,2}_*.{png,pdf}
  Fig 1  persona spectrum (clean share, eat ratio) for the training and held-out populations
  Fig 2  zero-shot collective return vs held-out partner angle, four learner conditions"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = "results/figures"
os.makedirs(OUT, exist_ok=True)
TH = np.arange(9) * 11.25
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.6})


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def xaxis(ax):
    ax.set_xticks(TH[::2]); ax.set_xticklabels([f"{t:g}°" for t in TH[::2]]); ax.set_xlim(-5, 95)
    ax.set_xlabel("SVO angle θ")


# ---- Fig 1: persona spectrum -------------------------------------------------------------------
pops = [("Population 0 (training partners)", "results/personas/population0", BLUE, "-", "o"),
        ("Population 2 (held-out partners)", "results/personas/population2", AQUA, "-", "^")]
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.4))
for lab, d, c, ls, m in pops:
    p = pd.read_csv(f"{d}/per_persona.csv")
    axs[0].plot(p.theta, p.clean_share, ls=ls, marker=m, ms=4, color=c, label=lab)
    axs[1].plot(p.theta, p.eat_ratio, ls=ls, marker=m, ms=4, color=c)
axs[0].set_ylabel("Clean share"); axs[1].set_ylabel("Eat ratio")
axs[0].set_title("(a) Share of the team's cleaning", loc="left"); axs[1].set_title("(b) Own eating / own events", loc="left")
for a in axs:
    xaxis(a); a.set_ylim(0, 1)
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.2))
save(fig, "fig1_personas")

# ---- Fig 2: collective return vs partner angle, four conditions -----------------------------------
COND = [("random", "Random", BLUE), ("fixed90", "Fixed-90°", AQUA), ("fixed45", "Fixed-45°", ORANGE), ("fixed0", "Fixed-0°", GREY)]
d = pd.concat([pd.read_csv(f"results/zeroshot/{c}/summary.csv") for c, _, _ in COND])
ps = d.groupby(["condition", "seed", "k"]).coll.mean().unstack()          # (condition, seed) x k
fig, ax = plt.subplots(figsize=(5.4, 2.9))
for c, lab, col in COND:
    m = ps.loc[c].values
    if len(m) > 1:
        ax.fill_between(TH, m.min(0), m.max(0), color=col, alpha=0.16, lw=0)
    ax.plot(TH, m.mean(0), color=col, marker="o", ms=3.5, label=lab + ("" if len(m) > 1 else " (1 seed)"))
xaxis(ax); ax.set_ylabel("Collective return per episode"); ax.set_ylim(0, 1000)
fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.12),
           fontsize=7.5, handlelength=1.5, columnspacing=1)
save(fig, "fig2_heldout_return")

