"""Figure 1: dataset filtering flowchart (counts from the dataset README).

usage: python3 -I fig_dataset_flowchart.py outdir
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from plot_style import apply_style, COLORS

apply_style()
fig, ax = plt.subplots(figsize=(7.0, 4.6))
ax.set_xlim(0, 10); ax.set_ylim(0, 8.2); ax.axis("off")

def box(x, y, w, h, text, edge, face="white", bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                 boxstyle="round,pad=0.04,rounding_size=0.12",
                 linewidth=1.3, edgecolor=edge, facecolor=face, zorder=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=10.5,
            fontweight="bold" if bold else "normal", color=COLORS["text"], zorder=3, linespacing=1.35)

def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14,
                 linewidth=1.3, color="#333333", zorder=1))

MX, W, H = 3.0, 4.6, 0.95
EX, EW = 7.9, 3.6
main = [
    (7.4, "Collins et al. (2008) database\nn = 1,849", False),
    (5.4, "Deep beams, a/d < 2.5\nn = 605", False),
    (3.4, "Sensitivity set\nn = 604", False),
    (1.4, "Primary set: shear failures\nn = 546 (59 source studies)", True),
]
excl = [
    (6.4, "Excluded: a/d ≥ 2.5\nn = 1,244 (56 at a/d = 2.5)"),
    (4.4, "Removed: exact duplicate\nn = 1"),
    (2.4, "Excluded: flexural failure\nn = 58"),
]
for y, t, b in main:
    box(MX, y, W, H, t, COLORS["piml"] if b else COLORS["aci"],
        face="#EAF1F8" if b else "white", bold=b)
for i in range(len(main) - 1):
    arrow(MX, main[i][0] - H / 2, MX, main[i + 1][0] + H / 2)
for y, t in excl:
    box(EX, y, EW, 0.85, t, COLORS["baseline"])
    arrow(MX, y, EX - EW / 2, y)

fig.savefig(os.path.join(sys.argv[1], "dataset_flowchart.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(sys.argv[1], "dataset_flowchart.pdf"), bbox_inches="tight")
print("saved")
