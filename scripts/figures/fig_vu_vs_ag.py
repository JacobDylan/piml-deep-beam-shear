"""Figures: measured and normalized shear strength versus maximum aggregate size (546 shear failures).

usage: python3 -I fig_vu_vs_ag.py deep_beam_dataset.xlsx outdir
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from plot_style import apply_style, style_axes, COLORS

apply_style()

# Final dataset: 546 deep beams that failed in shear (dev + test)
df = pd.read_excel(sys.argv[1], sheet_name='deep_beams')
df = df[df['Primary_set'] == 1].reset_index(drop=True)
df['v_norm'] = (df['Vu'] * 1000) / (df['bw'] * df['d'] * np.sqrt(df['fc']))

counts = df.groupby('ag').size()
ag_vals = sorted(counts.index)


def make_figure(y_col, ylabel, out_name, is_norm, scatter_color):
    means = df.groupby('ag')[y_col].mean()
    data_top = df[y_col].max()
    yrange = data_top

    fig, ax = plt.subplots(figsize=(7.5, 5.5))

    ax.scatter(df['ag'], df[y_col], alpha=0.35, s=18,
               color=scatter_color, edgecolor="none", zorder=2)
    ax.plot(means.index, means.values, color=COLORS["mean_line"],
            marker="o", markerfacecolor="white",
            markeredgecolor=COLORS["mean_line"], markeredgewidth=1.2,
            linewidth=2, label="Mean per $a_g$", zorder=4)

    # n= labels, staggered to avoid overlap on closely spaced bins
    for i, agv in enumerate(ag_vals):
        row = i % 2
        offset = 0.06 + row * 0.055
        ax.text(agv, -offset * yrange, f"n={counts[agv]}",
                 ha="center", va="top", fontsize=8, color=COLORS["text"])

    ax.set_xlabel("Maximum Aggregate Size, $a_g$ (mm)")
    ax.set_ylabel(ylabel)
    ax.legend(loc="upper right")

    style_axes(ax)
    ax.set_axisbelow(True)
    ax.set_ylim(-0.22 * yrange, data_top * 1.05)
    yticks = ax.get_yticks()
    ax.set_yticks([t for t in yticks if t >= 0])

    fig.tight_layout()
    fig.savefig(os.path.join(sys.argv[2], f"{out_name}.png"))
    fig.savefig(os.path.join(sys.argv[2], f"{out_name}.pdf"))


make_figure("Vu", "Ultimate Shear Strength, $V_u$ (kN)", "vu_raw_vs_ag",
            is_norm=False, scatter_color=COLORS["data"])
make_figure("v_norm", r"Normalized Shear Stress, $V_u/(b_w d\sqrt{f'_c})$ (MPa$^{0.5}$)",
            "vu_norm_vs_ag", is_norm=True, scatter_color=COLORS["accent"])

print("saved")
