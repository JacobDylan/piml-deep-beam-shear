"""
Shared matplotlib style for journal figures.

Import and call `apply_style()` once at the top of each figure script,
then use the COLORS dict for consistent series coloring across figures.
"""

import matplotlib.pyplot as plt
import matplotlib as mpl

# ---- Palette -----------------------------------------------------------
# Muted, print-safe, colorblind-tolerant palette. Keep series colors
# consistent across ALL figures in the paper (e.g. PIML is always BLUE).
COLORS = {
    "piml":     "#2E5C8A",   # deep steel blue   -> PIML model
    "baseline": "#C1622D",   # muted burnt orange -> baseline GEP model
    "aci":      "#6E6E6E",   # neutral gray       -> ACI 318-19 (full code eq.)
    "vc":       "#8E5B9E",   # muted plum         -> Vc (concrete contribution only)
    "accent":   "#3E8E5B",   # muted green        -> tertiary series if needed
    "grid":     "#B0B0B0",
    "text":     "#1A1A1A",
}

# Aliases so feature-level figures (x1, x2, x3, etc.) draw from the exact
# same swatches as the model-comparison figures, keeping color language
# consistent across every figure in the paper.
COLORS["x1"] = COLORS["piml"]
COLORS["x2"] = COLORS["baseline"]
COLORS["x3"] = COLORS["accent"]

# Raw experimental-data figures (scatter clouds, histograms): individual
# specimens/bins use a muted blue-gray so they read as "raw data" rather
# than a specific model series; summary statistics (means, trend lines)
# use the same plum as Vc, since both represent a single reference/summary
# quantity rather than a full model prediction.
COLORS["data"] = "#6F8FAE"
COLORS["highlight"] = COLORS["baseline"]
COLORS["mean_line"] = COLORS["vc"]

# ASCE print widths: single column 3.5 in, full width 7 in. Figures are drawn at their print
# width so that the font sizes below are the printed sizes (9-10 pt; manuscript body text is 11 pt).
W_COL = 3.5
W_FULL = 6.5   # manuscript text width; prints at 7 in with ~8% enlargement
FS = 9          # tick labels, legends, annotations
FS_LABEL = 10   # axis labels, panel titles


def apply_style():
    """Apply shared rcParams. Call once before plotting."""
    mpl.rcParams.update({
        # --- Fonts (printed sizes; figures are drawn at print width) ---
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": FS,
        "axes.titlesize": FS_LABEL,
        "axes.labelsize": FS_LABEL,
        "xtick.labelsize": FS,
        "ytick.labelsize": FS,
        "legend.fontsize": FS,

        # --- Lines / markers ---
        "lines.linewidth": 1.3,
        "lines.markersize": 4.5,
        "lines.markeredgewidth": 0.8,

        # --- Axes ---
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.7,
        "axes.labelcolor": "#1A1A1A",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,

        # --- Grid ---
        "grid.color": "#B0B0B0",
        "grid.linewidth": 0.5,
        "grid.linestyle": ":",
        "grid.alpha": 0.6,

        # --- Ticks ---
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "xtick.direction": "out",
        "ytick.direction": "out",

        # --- Legend ---
        "legend.frameon": False,
        "legend.handlelength": 2.0,
        "legend.borderaxespad": 0.4,

        # --- Figure: saved at exactly the drawn size (no tight bbox), embedded TrueType fonts ---
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "savefig.bbox": "standard",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save(fig, path_stem):
    """Save a figure as vector PDF and 600-dpi PNG at its drawn (print) size."""
    fig.savefig(f"{path_stem}.pdf")
    fig.savefig(f"{path_stem}.png")


def style_axes(ax, ygrid=True):
    """Apply consistent per-axes cleanup after plotting."""
    if ygrid:
        ax.yaxis.grid(True)
        ax.xaxis.grid(False)
    ax.tick_params(length=3, width=0.7)
