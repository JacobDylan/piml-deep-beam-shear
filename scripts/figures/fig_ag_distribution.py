"""Figure: distribution of maximum aggregate size in the 546 shear failures.

usage: python3 -I fig_ag_distribution.py deep_beam_dataset.xlsx outdir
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
ag = df['ag']

fig, ax = plt.subplots(figsize=(7, 5))
bins = np.arange(4, 34, 2)
counts, edges, patches = ax.hist(
    ag, bins=bins, edgecolor='white', linewidth=0.8, color=COLORS["data"]
)

# Highlight bars at/above 20mm using the same "highlight" color used
# elsewhere in the paper for drawing attention to a subset of the data
for patch, left_edge in zip(patches, edges[:-1]):
    if left_edge >= 20:
        patch.set_facecolor(COLORS["highlight"])

ax.axvline(20, color=COLORS["text"], linestyle='--', linewidth=1.2)
ax.text(20.4, ax.get_ylim()[1] * 0.92, '20 mm', fontsize=10, color=COLORS["text"])

ax.set_xlabel('Maximum Aggregate Size, $a_g$ (mm)')
ax.set_ylabel('Number of Specimens')

style_axes(ax)
ax.set_axisbelow(True)

fig.tight_layout()
fig.savefig(os.path.join(sys.argv[2], 'ag_distribution.png'))
fig.savefig(os.path.join(sys.argv[2], 'ag_distribution.pdf'))
print('saved')
