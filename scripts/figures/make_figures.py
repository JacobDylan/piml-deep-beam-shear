"""All manuscript figures at print size (full width 6.5 in, single column 3.5 in; text 9-10 pt).

usage: python3 -I scripts/figures/make_figures.py . figures   (run from the repository root)
Writes FigN.pdf (vector, fonts embedded) and FigN.png (600 dpi) for Figs. 1-9 of the paper.
"""
import os, sys, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
from matplotlib.colors import LinearSegmentedColormap
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import apply_style, style_axes, save, COLORS, W_COL, W_FULL, FS, FS_LABEL

REPO, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
apply_style()
T = COLORS["text"]
out = lambda n: os.path.join(OUT, f"Fig{n}")


def rbox(ax, x, y, w, h, text, edge, face="white", bold=False, fs=FS, lw=1.0, rs=0.10):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0.02,rounding_size={rs}",
                                linewidth=lw, edgecolor=edge, facecolor=face, zorder=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal",
            color=T, zorder=3, linespacing=1.25)


def arrow(ax, p, q, **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, linewidth=1.0, color="#333333",
                                 zorder=1, shrinkA=0, shrinkB=0, **kw))


# ------------------------------------------------------------------ Fig 1: dataset flowchart (single column)
fig = plt.figure(figsize=(W_COL, 3.9)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 3.5); ax.set_ylim(0, 3.9); ax.axis("off")
MX, MW, MH = 1.0, 1.85, 0.48
EX, EW, EH = 2.72, 1.42, 0.48
main = [(3.55, "Collins et al. (2008)\ndatabase, n = 1,849", False), (2.55, "Deep beams, a/d < 2.5\nn = 605", False),
        (1.55, "Sensitivity set\nn = 604", False), (0.45, "Primary set: shear failures\nn = 546 (59 studies)", True)]
excl = [(3.05, "Excluded: a/d ≥ 2.5\nn = 1,244"), (2.05, "Removed: duplicate\nn = 1"), (1.0, "Excluded: flexural\nfailure, n = 58")]
for y, t, b in main:
    rbox(ax, MX, y, MW, MH, t, COLORS["piml"] if b else COLORS["aci"], face="#EAF1F8" if b else "white", bold=b)
for i in range(len(main) - 1):
    arrow(ax, (MX, main[i][0] - MH / 2), (MX, main[i + 1][0] + MH / 2))
for y, t in excl:
    rbox(ax, EX, y, EW, EH, t, COLORS["baseline"])
    ax.plot([MX, MX], [y, y], lw=0)
    arrow(ax, (MX, y), (EX - EW / 2, y))
save(fig, out(1)); plt.close(fig)

# ------------------------------------------------------------------ Fig 2: hybrid evaluation (full width)
fig = plt.figure(figsize=(W_FULL, 2.25)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 6.5); ax.set_ylim(0, 2.25); ax.axis("off")
BLUE_L, BLUE_E = "#D6E8F7", "#2E5C8A"
ax.add_patch(FancyBboxPatch((0.08, 1.05), 1.15, 0.95, boxstyle="round,pad=0.02,rounding_size=0.08", lw=1.0, ec=BLUE_E, fc=BLUE_L))
rbox(ax, 0.655, 1.525, 0.9, 0.7, "Dataset", T, bold=True, fs=FS_LABEL)
hx, hy, hr = 2.1, 1.525, 0.47
ax.add_patch(plt.Polygon([(hx - hr, hy), (hx - hr / 2, hy + 0.4), (hx + hr / 2, hy + 0.4), (hx + hr, hy),
                          (hx + hr / 2, hy - 0.4), (hx - hr / 2, hy - 0.4)], closed=True, fc="#9DC3E6", ec=BLUE_E, lw=1.0))
ax.text(hx, hy, "ML\nmodel", ha="center", va="center", fontsize=FS_LABEL, fontweight="bold", color=T)
arrow(ax, (1.23, 1.525), (hx - hr, 1.525))
ax.add_patch(FancyBboxPatch((3.0, 0.85), 3.42, 1.33, boxstyle="round,pad=0.02,rounding_size=0.08", lw=1.0, ec=BLUE_E, fc=BLUE_L))
rbox(ax, 4.71, 1.96, 3.2, 0.3, "Physics-informed training evaluation", T, bold=True, fs=FS_LABEL)
ax.add_patch(FancyBboxPatch((3.15, 0.98), 1.3, 0.75, boxstyle="round,pad=0.02,rounding_size=0.06", lw=1.0, ec="#6B4C9A", fc="#C9B6E4"))
rbox(ax, 3.8, 1.355, 1.12, 0.6, "Data-driven\nmodel prediction", T, bold=True)
ax.text(4.71, 1.355, "+", ha="center", va="center", fontsize=14, fontweight="bold", color=T)
ax.add_patch(FancyBboxPatch((4.97, 0.98), 1.3, 0.75, boxstyle="round,pad=0.02,rounding_size=0.06", lw=1.0, ec="#B8860B", fc="#F6E3A1"))
rbox(ax, 5.62, 1.355, 1.12, 0.6, "Existing physical\nknowledge", T, bold=True)
ax.plot([hx + hr, 2.75, 2.75], [1.525, 1.525, 1.355], color="#333333", lw=1.0)
arrow(ax, (2.75, 1.355), (3.15, 1.355))
ax.add_patch(FancyBboxPatch((3.95, 0.07), 1.55, 0.62, boxstyle="round,pad=0.02,rounding_size=0.06", lw=1.0, ec=BLUE_E, fc=BLUE_L))
rbox(ax, 4.725, 0.38, 1.38, 0.48, "Fitness-informed\nmodel updating", T, bold=True)
arrow(ax, (4.71, 0.85), (4.71, 0.69))
ax.plot([3.95, hx], [0.38, 0.38], color="#333333", lw=1.0)
arrow(ax, (hx, 0.38), (hx, hy - 0.4))
save(fig, out(2)); plt.close(fig)

# ------------------------------------------------------------------ Fig 3: GEP genotype and phenotype (full width)
fig = plt.figure(figsize=(W_FULL, 2.3)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 6.5); ax.set_ylim(0, 2.3); ax.axis("off")
GREEN_F, GREEN_E = "#D9F2D0", "#555555"
ax.text(0.85, 1.42, "Head", ha="center", fontsize=FS, color=T)
ax.text(2.25, 1.42, "Tail", ha="center", fontsize=FS, color=T)
ax.add_patch(FancyBboxPatch((0.1, 1.04), 1.5, 0.3, boxstyle="round,pad=0,rounding_size=0.15", lw=1.0, ec="#333333", fc="#BFE3FA"))
ax.add_patch(Rectangle((1.6, 1.04), 1.3, 0.3, lw=1.0, ec="#333333", fc="#F9D0D0"))
head = "*j*m-jmm+//+j+"
cw = 0.6 * FS / 72                                  # DejaVu Sans Mono advance width (0.6 em), in inches = data units
x0 = 0.85 - len(head) * cw / 2
ax.text(x0, 1.19, head, ha="left", va="center", fontsize=FS, color=T, family="DejaVu Sans Mono")
ax.plot([x0, x0 + 8 * cw], [1.105, 1.105], color=T, lw=0.8)   # coding region: first 8 symbols
ax.text(2.25, 1.19, "jmjmjjmjjjmmjmj", ha="center", va="center", fontsize=FS, color=T, family="DejaVu Sans Mono")
ax.text(0.85, 0.86, "Coding region", ha="center", fontsize=FS, color=T)
ax.text(2.25, 0.86, "Non-coding region", ha="center", fontsize=FS, color=T)
nodes = {"*1": (3.9, 2.05), "j1": (3.55, 1.62), "*2": (4.2, 1.62), "m1": (3.9, 1.19), "-": (4.5, 1.19), "j2": (4.2, 0.76), "m2": (4.8, 0.76)}
edges = [("*1", "j1"), ("*1", "*2"), ("*2", "m1"), ("*2", "-"), ("-", "j2"), ("-", "m2")]
for a, b in edges:
    ax.plot(*zip(nodes[a], nodes[b]), color="#333333", lw=0.9, zorder=1)
for k, (x, y) in nodes.items():
    lab = k.rstrip("12")
    if lab in "*-":
        ax.add_patch(Circle((x, y), 0.15, fc=GREEN_F, ec=GREEN_E, lw=0.9, zorder=2))
    else:
        ax.add_patch(Rectangle((x - 0.14, y - 0.14), 0.28, 0.28, fc=GREEN_F, ec=GREEN_E, lw=0.9, zorder=2))
    ax.text(x, y, {"*": "×", "-": "−"}.get(lab, lab), ha="center", va="center", fontsize=FS_LABEL, color=T, zorder=3,
            style="italic" if lab in "jm" else "normal")
ax.text(5.7, 1.4, r"$= j\times(m\times(j-m))$", ha="center", va="center", fontsize=FS_LABEL, color=T)
ax.add_patch(Rectangle((0.05, 0.3), 6.4, 0.24, fc="#D9D9D9", ec="none"))
for x, t in [(1.5, "(a) Chromosome"), (4.2, "(b) Expression tree"), (5.7, "(c) Equation")]:
    ax.text(x, 0.42, t, ha="center", va="center", fontsize=FS, color=T)
ax.add_patch(Rectangle((0.05, 0.04), 2.9, 0.24, fc="#E4B5EC", ec="none"))
ax.add_patch(Rectangle((2.95, 0.04), 3.5, 0.24, fc="#FCC36B", ec="none"))
ax.text(1.5, 0.16, "Genotype", ha="center", va="center", fontsize=FS, color=T)
ax.text(4.7, 0.16, "Phenotype", ha="center", va="center", fontsize=FS, color=T)
save(fig, out(3)); plt.close(fig)

# ------------------------------------------------------------------ Fig 4: median R2 by data level (full width)
P = pd.read_csv(f"{REPO}/results/tallies/piml/performance_per_run.csv")
B = pd.read_csv(f"{REPO}/results/tallies/baseline/performance_per_run.csv")
levels = sorted(P.ptrain.unique()); x = np.arange(len(levels))
rows = [("Shear failures", 438, [("S22", P, "PIML-GEP 2/2", COLORS["piml"], "o", "-"), ("S33", P, "PIML-GEP 3/3", COLORS["piml"], "s", "--"),
                                 ("B22", B, "No physics 2/2", COLORS["baseline"], "o", "-"), ("B33", B, "No physics 3/3", COLORS["baseline"], "s", "--")]),
        ("Incl. flexural failures", 495, [("SF22", P, "PIML-GEP 2/2", COLORS["piml"], "o", "-"), ("SF33", P, "PIML-GEP 3/3", COLORS["piml"], "s", "--"),
                                          ("BF22", B, "No physics 2/2", COLORS["baseline"], "o", "-"), ("BF33", B, "No physics 3/3", COLORS["baseline"], "s", "--")])]
cols = [("trainval_r2", "training + validation"), ("test_r2", "held-out test")]
fig, axes = plt.subplots(2, 2, figsize=(W_FULL, 5.4), sharey=True)
letters = iter("abcd")
for i, (rlab, npool, series) in enumerate(rows):
    for j, (col, clab) in enumerate(cols):
        ax = axes[i, j]
        for run, D, lab, c, m, ls in series:
            med = D[D.run == run].groupby("ptrain")[col].median().reindex(levels).values
            ax.plot(x, med, color=c, marker=m, ls=ls, mfc="white" if m == "s" else c, label=lab)
        ax.set_xticks(x, [f"{l*100:g}\n({round(l*npool)})" for l in levels])
        ax.set_title(f"({next(letters)}) {rlab}: {clab}", loc="left")
        if i == 1:
            ax.set_xlabel("Training data, % (specimens)")
        style_axes(ax)
for ax in axes[:, 0]:
    ax.set_ylabel("Median $R^2$ (11 runs)")
axes[0, 0].set_ylim(0, 1.0)
axes[0, 1].legend(loc="upper left", ncol=2, columnspacing=1.0)
fig.tight_layout(pad=0.3, h_pad=0.8, w_pad=0.6)
save(fig, out(4)); plt.close(fig)

# ------------------------------------------------------------------ Fig S1 (Supplemental Materials): aggregate-size distribution (single column)
df = pd.read_excel(f"{REPO}/data/deep_beam_dataset.xlsx", sheet_name="deep_beams")
df = df[df["Primary_set"] == 1].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(W_COL, 2.6))
counts, edges, patches = ax.hist(df["ag"], bins=np.arange(4, 34, 2), edgecolor="white", linewidth=0.6, color=COLORS["data"])
for patch, le in zip(patches, edges[:-1]):
    if le >= 20:
        patch.set_facecolor(COLORS["highlight"])
ax.axvline(20, color=T, linestyle="--", linewidth=0.9)
ax.text(20.5, ax.get_ylim()[1] * 0.9, "20 mm", fontsize=FS, color=T)
ax.set_xlabel("Maximum aggregate size, $a_g$ (mm)"); ax.set_ylabel("Number of specimens")
style_axes(ax)
fig.tight_layout(pad=0.3)
save(fig, out("S1")); plt.close(fig)

# ------------------------------------------------------------------ Fig 5: Vu and normalized stress vs ag (full width, two panels)
df["v_norm"] = (df["Vu"] * 1000) / (df["bw"] * df["d"] * np.sqrt(df["fc"]))
cnt = df.groupby("ag").size(); agv = sorted(cnt.index)
fig, axes = plt.subplots(1, 2, figsize=(W_FULL, 3.1))
for ax, (col, ylab, sc, tag) in zip(axes, [("Vu", "Shear strength, $V_u$ (kN)", COLORS["data"], "a"),
                                           ("v_norm", r"$V_u/(b_w d\sqrt{f'_c})$ (MPa$^{0.5}$)", COLORS["accent"], "b")]):
    means = df.groupby("ag")[col].mean(); top = df[col].max()
    ax.scatter(df["ag"], df[col], alpha=0.35, s=9, color=sc, edgecolor="none", zorder=2)
    ax.plot(means.index, means.values, color=COLORS["mean_line"], marker="o", markerfacecolor="white",
            markeredgecolor=COLORS["mean_line"], label="Mean per $a_g$", zorder=4)
    ax.set_xlabel("Maximum aggregate size, $a_g$ (mm)"); ax.set_ylabel(ylab)
    ax.set_title(f"({tag})", loc="left")
    ax.legend(loc="upper right")
    ax.set_ylim(0, top * 1.08)
    style_axes(ax)
fig.tight_layout(pad=0.3, w_pad=1.2)
save(fig, out(5)); plt.close(fig)
pd.Series(cnt).to_csv(os.path.join(OUT, "Fig5_counts_per_ag.csv"))

# ------------------------------------------------------------------ Fig 6: feature frequency (full width)
O = pd.read_csv(f"{REPO}/results/tallies/piml/term_occurrences.csv")
O = O[O.merged_nv >= 2].copy(); O["feat"] = O.merged.replace({"fc/a_d^2": "fc/a_d"})
feats = [("d/a_d", r"$x_1 = d/(a/d)$", COLORS["x1"]), ("fc/a_d", r"$x_2 = f^{\prime}_c/(a/d)$", COLORS["x2"]),
         ("d·pw/ag", r"$x_3 = d\,\rho_w/a_g$", COLORS["x3"])]
runs = [("S22", "2/2, shear"), ("S33", "3/3, shear"), ("SF22", "2/2, incl. flex."), ("SF33", "3/3, incl. flex.")]
levels = sorted(O.ptrain.unique())
M = O.drop_duplicates(["run", "seed", "ptrain", "feat"])
fig, axes = plt.subplots(3, 1, figsize=(W_FULL, 5.0), sharex=True)
for ax, (f, lab, c) in zip(axes, feats):
    grid = np.array([[len(M[(M.run == r) & (M.ptrain == lv) & (M.feat == f)]) for lv in levels] for r, _ in runs])
    ax.imshow(grid, cmap=LinearSegmentedColormap.from_list("f", ["#FFFFFF", c]), vmin=0, vmax=8, aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid[i, j]
            ax.text(j, i, str(v) if v else "–", ha="center", va="center", fontsize=FS, color="white" if v >= 5 else T)
        ax.text(len(levels) - 0.35, i, f"{(grid[i] > 0).sum()}/7", ha="left", va="center", fontsize=FS, color=T)
    ax.set_yticks(range(len(runs)), [r[1] for r in runs])
    ax.set_title(lab, loc="left")
    ax.set_xticks(range(len(levels)), [f"{l*100:g}" for l in levels])
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, len(levels)), minor=True); ax.set_yticks(np.arange(-.5, len(runs)), minor=True)
    ax.grid(which="minor", color="white", lw=2, ls="-"); ax.grid(which="major", visible=False)
axes[0].text(len(levels) - 0.35, -0.9, "levels", ha="left", va="center", fontsize=FS)
axes[-1].set_xlabel("Training data, % of development pool")
fig.tight_layout(pad=0.3, h_pad=0.6)
save(fig, out(6)); plt.close(fig)

# ------------------------------------------------------------------ Fig 7: cross-validated ratio vs variables (full width)
FIT = f"{REPO}/results/calibration"
ls_ = pd.read_csv(f"{FIT}/dev_predictions_ls.csv"); rel = pd.read_csv(f"{FIT}/dev_predictions_rel.csv")
d = ls_.copy(); d["r_vc"] = d.Vc / d.Vu; d["r_ls"] = ls_.V_cv / ls_.Vu; d["r_rel"] = rel.V_cv / rel.Vu
panels = [("a/d", "$a/d$"), ("fc", "$f^{\\prime}_c$ (MPa)"), ("d", "$d$ (mm)"), ("pw", "$\\rho_w$ (%)"), ("ag", "$a_g$ (mm)"), ("bw", "$b_w$ (mm)")]
series = [("r_vc", "ACI $V_c$ alone", COLORS["vc"], "D", ":"), ("r_ls", "Least-squares fit", COLORS["piml"], "o", "-"),
          ("r_rel", "Relative-error fit", COLORS["accent"], "s", "--")]
fig, axes = plt.subplots(2, 3, figsize=(W_FULL, 4.4), sharey=True)
for ax, (v, lab), tag in zip(axes.flat, panels, "abcdef"):
    ax.set_title(f"({tag})", loc="left")
    if d[v].nunique() <= 12:
        keep = d[v].map(d[v].value_counts()) >= 10; g = d[keep].groupby(d.loc[keep, v])
    else:
        g = d.groupby(pd.qcut(d[v], 5, duplicates="drop"), observed=True)
    xm = g[v].median()
    for col, name, c, m, lsty in series:
        ax.plot(xm, g[col].median(), color=c, marker=m, ls=lsty, label=name, mfc="white" if m == "s" else c)
    ax.axhline(1, color=COLORS["aci"], lw=0.7)
    ax.set_yscale("log"); ax.set_yticks([0.25, 0.5, 1, 2], ["0.25", "0.5", "1", "2"]); ax.minorticks_off(); ax.set_ylim(0.2, 2.5)
    if v in ("d", "bw"):
        ax.set_xscale("log"); ticks = [150, 300, 600] if v == "d" else [100, 200, 400]
        ax.set_xticks(ticks, [str(t) for t in ticks]); ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.tick_params(axis="x", which="minor", length=0)
    ax.set_xlabel(lab); style_axes(ax)
for ax in axes[:, 0]:
    ax.set_ylabel(r"Median $V_\mathrm{pred}/V_\mathrm{exp}$")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), columnspacing=1.5)
fig.tight_layout(pad=0.3, h_pad=0.8, w_pad=0.5, rect=(0, 0, 1, 0.94))
save(fig, out(7)); plt.close(fig)

# ------------------------------------------------------------------ Fig 8: held-out test scatter (full width)
t = pd.read_excel(f"{REPO}/data/model_files/test_shear.xlsx"); fit = json.load(open(f"{FIT}/fit_results.json"))
y = t.Vu.to_numpy(); vc = (0.17 * np.sqrt(t.fc) * t.bw * t.d / 1000).to_numpy()
X = np.c_[t.d / t["a/d"], t.fc / t["a/d"], t.d * t.pw / t.ag]
lsc, rlc = np.asarray(fit["shear"]["coef"]), np.asarray(fit["shear_rel"]["coef"])
r2 = lambda p: 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
pans = [[(vc, "ACI $V_c$ alone", COLORS["vc"], "o"), (vc + X @ lsc, "Least-squares fit", COLORS["piml"], "o"),
         (vc + X @ rlc, "Relative-error fit", COLORS["accent"], "s")],
        [(vc, "ACI $V_c$ alone", COLORS["vc"], "o"), (vc + X[:, 0] * lsc[0], "$V_c + c_1x_1$", COLORS["x1"], "^"),
         (vc + X[:, 1] * lsc[1], "$V_c + c_2x_2$", COLORS["x2"], "s"), (vc + X[:, 2] * lsc[2], "$V_c + c_3x_3$", COLORS["x3"], "D")]]
lim = 1.05 * max(y.max(), max(p.max() for pan in pans for p, *_ in pan))
fig, axes = plt.subplots(1, 2, figsize=(W_FULL, 3.5))
for ax, pan, tag in zip(axes, pans, "ab"):
    ax.plot([0, lim], [0, lim], color=T, lw=0.8, ls="--", zorder=1)
    for p, lab, c, m in pan:
        ax.scatter(y, p, s=11, alpha=0.6, color=c, marker=m, edgecolor="none", zorder=3, label=f"{lab} ($R^2 = {r2(p):.2f}$)")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Measured $V_u$ (kN)"); ax.set_ylabel("Predicted $V_u$ (kN)")
    ax.legend(loc="upper left", handletextpad=0.2, borderaxespad=0.2, markerscale=1.3)
    ax.set_title(f"({tag})", loc="left"); style_axes(ax)
fig.tight_layout(pad=0.3, w_pad=1.0)
save(fig, out(8)); plt.close(fig)
print("figures written to", OUT)
