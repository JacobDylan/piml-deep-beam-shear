"""Predicted vs measured shear strength on the 22 held-out test studies (108 specimens).

usage: python3 -I fig_test_scatter.py test_shear.xlsx fit_results.json out.png
(a) ACI Vc alone and the two calibrated forms of the equation; (b) Vc plus each fitted term alone (least-squares coefficients).
"""
import os, sys, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import apply_style, style_axes, COLORS

TEST, FIT, OUT = sys.argv[1:4]
apply_style()
plt.rcParams.update({"axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8})
t = pd.read_excel(TEST)
fit = json.load(open(FIT))
y = t.Vu.to_numpy()
vc = (0.17 * np.sqrt(t.fc) * t.bw * t.d / 1000).to_numpy()
X = np.c_[t.d / t["a/d"], t.fc / t["a/d"], t.d * t.pw / t.ag]
ls, rel = np.asarray(fit["shear"]["coef"]), np.asarray(fit["shear_rel"]["coef"])
r2 = lambda p: 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()

panels = [
    [(vc, "ACI $V_c$ alone", COLORS["vc"], "o"),
     (vc + X @ ls, "Least-squares fit", COLORS["piml"], "o"),
     (vc + X @ rel, "Relative-error fit", COLORS["accent"], "s")],
    [(vc, "ACI $V_c$ alone", COLORS["vc"], "o"),
     (vc + X[:, 0] * ls[0], "$V_c + c_1x_1$", COLORS["x1"], "^"),
     (vc + X[:, 1] * ls[1], "$V_c + c_2x_2$", COLORS["x2"], "s"),
     (vc + X[:, 2] * ls[2], "$V_c + c_3x_3$", COLORS["x3"], "D")],
]
lim = 1.05 * max(y.max(), max(p.max() for pan in panels for p, *_ in pan))
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.7))
for ax, pan, tag in zip(axes, panels, "ab"):
    ax.plot([0, lim], [0, lim], color=COLORS["text"], lw=0.9, ls="--", zorder=1)
    for p, lab, c, m in pan:
        ax.scatter(y, p, s=16, alpha=0.6, color=c, marker=m, edgecolor="none", zorder=3,
                   label=f"{lab} ($R^2 = {r2(p):.2f}$)")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Measured $V_u$ (kN)"); ax.set_ylabel("Predicted $V_u$ (kN)")
    ax.legend(loc="upper left", fontsize=7, frameon=False, handletextpad=0.3)
    ax.set_title(f"({tag})", loc="left", fontsize=9)
    style_axes(ax)
fig.tight_layout()
fig.savefig(OUT, dpi=300)
fig.savefig(OUT.replace(".png", ".pdf"))
print({lab: round(r2(p), 3) for pan in panels for p, lab, *_ in pan})
