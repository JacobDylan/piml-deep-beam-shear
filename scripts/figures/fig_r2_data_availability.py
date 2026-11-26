"""Figure 4: median R2 per training-data level, PIML-GEP vs. baseline GEP (no injected physics).

usage: python3 fig_r2_data_availability.py perf_piml.csv perf_nophysics.csv out.png
Rows: shear failures only / including flexural failures. Columns: training + validation studies / held-out test studies.
Lines: PIML (blue) and no physics (orange); 2 genes, head 2 (solid, filled) and 3/3 (dashed, open).
For the no-physics runs only the best solution of each run (rank 1) is used.
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import apply_style, style_axes, COLORS

PP, PB, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
apply_style()
P = pd.read_csv(PP)
B = pd.read_csv(PB)
levels = sorted(P.ptrain.unique())
x = np.arange(len(levels))
rows = [("Shear failures", 438, [("S22", P, "PIML-GEP 2/2", COLORS["piml"], "o", "-"),
                                 ("S33", P, "PIML-GEP 3/3", COLORS["piml"], "s", "--"),
                                 ("B22", B, "No physics 2/2", COLORS["baseline"], "o", "-"),
                                 ("B33", B, "No physics 3/3", COLORS["baseline"], "s", "--")]),
        ("Including flexural failures", 495, [("SF22", P, "PIML-GEP 2/2", COLORS["piml"], "o", "-"),
                                              ("SF33", P, "PIML-GEP 3/3", COLORS["piml"], "s", "--"),
                                              ("BF22", B, "No physics 2/2", COLORS["baseline"], "o", "-"),
                                              ("BF33", B, "No physics 3/3", COLORS["baseline"], "s", "--")])]
cols = [("trainval_r2", "training + validation studies"), ("test_r2", "held-out test studies")]

fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.9), sharey=True)
letters = iter("abcd")
for i, (rlab, npool, series) in enumerate(rows):
    for j, (col, clab) in enumerate(cols):
        ax = axes[i, j]
        for run, D, lab, c, m, ls in series:
            med = D[D.run == run].groupby("ptrain")[col].median().reindex(levels).values
            ax.plot(x, med, color=c, marker=m, ls=ls, lw=1.4, ms=4.5, mfc="white" if m == "s" else c, label=lab)
        ax.set_xticks(x, [f"{l*100:g}\n({round(l*npool)})" for l in levels], fontsize=8.5)
        ax.set_title(f"({next(letters)}) {rlab}: {clab}", loc="left", fontsize=9.5)
        if i == 1:
            ax.set_xlabel("Training data, % (specimens)")
        style_axes(ax)
for ax in axes[:, 0]:
    ax.set_ylabel("Median $R^2$ (11 runs)")
axes[0, 0].set_ylim(0, 1.0)
axes[0, 1].legend(loc="upper left", fontsize=7.5, frameon=False)
fig.tight_layout()
fig.savefig(OUT, dpi=300)
