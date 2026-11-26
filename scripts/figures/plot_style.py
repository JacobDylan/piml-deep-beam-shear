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

FIGSIZE_1COL = (6.0, 4.2)   # single-column journal figure
FIGSIZE_WIDE = (7.5, 4.2)   # wide/2-column figure


def apply_style():
    """Apply shared rcParams. Call once before plotting."""
    mpl.rcParams.update({
        # --- Fonts ---
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,

        # --- Lines / markers ---
        "lines.linewidth": 1.8,
        "lines.markersize": 6,
        "lines.markeredgewidth": 1.0,

        # --- Axes ---
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "axes.labelcolor": "#1A1A1A",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,

        # --- Grid ---
        "grid.color": "#B0B0B0",
        "grid.linewidth": 0.6,
        "grid.linestyle": ":",
        "grid.alpha": 0.6,

        # --- Ticks ---
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "xtick.direction": "out",
        "ytick.direction": "out",

        # --- Legend ---
        "legend.frameon": False,
        "legend.handlelength": 2.2,
        "legend.borderaxespad": 0.5,

        # --- Figure ---
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
    })


def style_axes(ax, ygrid=True):
    """Apply consistent per-axes cleanup after plotting."""
    if ygrid:
        ax.yaxis.grid(True)
        ax.xaxis.grid(False)
    ax.tick_params(length=4, width=0.9)
