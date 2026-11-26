"""Cross-validated V_pred/V_exp versus key variables (development pool), for V_c alone and both calibrated fits.

usage: python3 fig_fit_residuals.py fit_dir out.png
Points: median ratio within quintile bins of each variable (tied values kept together; a_g grouped by value, n >= 10), plotted at the bin median.
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import apply_style, style_axes, COLORS

FIT, OUT = sys.argv[1], sys.argv[2]
apply_style()
ls = pd.read_csv(f"{FIT}/dev_predictions_ls.csv")
rel = pd.read_csv(f"{FIT}/dev_predictions_rel.csv")
d = ls.copy()
d["r_vc"] = d.Vc / d.Vu
d["r_ls"] = ls.V_cv / ls.Vu
d["r_rel"] = rel.V_cv / rel.Vu
panels = [("a/d", "$a/d$"), ("fc", "$f^{\\prime}_c$ (MPa)"), ("d", "$d$ (mm)"),
          ("pw", "$\\rho_w$ (%)"), ("ag", "$a_g$ (mm)"), ("bw", "$b_w$ (mm)")]
series = [("r_vc", "ACI $V_c$ alone", COLORS["vc"], "D", ":"),
          ("r_ls", "Least-squares fit", COLORS["piml"], "o", "-"),
          ("r_rel", "Relative-error fit", COLORS["accent"], "s", "--")]

fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.8), sharey=True)
for ax, (v, lab) in zip(axes.flat, panels):
    if d[v].nunique() <= 12:                      # discrete variable (a_g): one group per value with at least 10 specimens
        keep = d[v].map(d[v].value_counts()) >= 10
        g = d[keep].groupby(d.loc[keep, v])
    else:                                         # quintiles by value; tied values stay in one bin
        g = d.groupby(pd.qcut(d[v], 5, duplicates="drop"), observed=True)
    xm = g[v].median()
    for col, name, c, m, lsty in series:
        ax.plot(xm, g[col].median(), color=c, marker=m, ls=lsty, lw=1.3, ms=4, label=name,
                mfc="white" if m == "s" else c)
    ax.axhline(1, color=COLORS["aci"], lw=0.8)
    ax.set_yscale("log")
    ax.set_yticks([0.25, 0.5, 1, 2], ["0.25", "0.5", "1", "2"])
    ax.minorticks_off()
    ax.set_ylim(0.2, 2.5)
    if v in ("d", "bw"):
        ax.set_xscale("log")
        ticks = [150, 300, 600] if v == "d" else [100, 200, 400]
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.tick_params(axis="x", which="minor", length=0)
    ax.set_xlabel(lab)
    style_axes(ax)
for ax in axes[:, 0]:
    ax.set_ylabel("Median $V_{pred}/V_{exp}$")
axes[0, 0].legend(loc="lower left", fontsize=7.5, frameon=False)
fig.tight_layout()
fig.savefig(OUT, dpi=300)
