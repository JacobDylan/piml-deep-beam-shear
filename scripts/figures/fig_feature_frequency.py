"""Figure: number of runs (of 11) containing each selected feature at each training level, per configuration.

usage: python3 fig_feature_frequency.py term_occurrences.csv out.png
Terms are the combined ('merged') forms; fc/(a/d)^2 is counted with fc/(a/d).
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import apply_style, COLORS

SRC, OUT = sys.argv[1], sys.argv[2]
apply_style()
O = pd.read_csv(SRC)
O = O[O.merged_nv >= 2].copy()
O["feat"] = O.merged.replace({"fc/a_d^2": "fc/a_d"})
feats = [("d/a_d", r"$x_1 = d/(a/d)$", COLORS["x1"]),
         ("fc/a_d", r"$x_2 = f^{\prime}_c/(a/d)$", COLORS["x2"]),
         ("d·pw/ag", r"$x_3 = d\,\rho_w/a_g$", COLORS["x3"])]
runs = [("S22", "2/2, shear"), ("S33", "3/3, shear"), ("SF22", "2/2, incl. flex."), ("SF33", "3/3, incl. flex.")]
levels = sorted(O.ptrain.unique())
M = O.drop_duplicates(["run", "seed", "ptrain", "feat"])

fig, axes = plt.subplots(3, 1, figsize=(6.6, 5.6), sharex=True)
for ax, (f, lab, c) in zip(axes, feats):
    grid = np.array([[len(M[(M.run == r) & (M.ptrain == lv) & (M.feat == f)]) for lv in levels] for r, _ in runs])
    cmap = LinearSegmentedColormap.from_list("f", ["#FFFFFF", c])
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=8, aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid[i, j]
            ax.text(j, i, str(v) if v else "–", ha="center", va="center", fontsize=9,
                    color="white" if v >= 5 else COLORS["text"])
        present = (grid[i] > 0).sum()
        ax.text(len(levels) - 0.35, i, f"{present}/7", ha="left", va="center", fontsize=8.5, color=COLORS["text"])
    ax.set_yticks(range(len(runs)), [r[1] for r in runs], fontsize=9)
    ax.set_title(lab, loc="left", fontsize=10.5)
    ax.set_xticks(range(len(levels)), [f"{l*100:g}" for l in levels])
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, len(levels)), minor=True)
    ax.set_yticks(np.arange(-.5, len(runs)), minor=True)
    ax.grid(which="minor", color="white", lw=2, ls="-")
    ax.grid(which="major", visible=False)
axes[0].text(len(levels) - 0.35, -0.85, "levels", ha="left", va="center", fontsize=8.5)
axes[-1].set_xlabel("Training data, % of development pool")
fig.tight_layout()
fig.savefig(OUT, dpi=300)
