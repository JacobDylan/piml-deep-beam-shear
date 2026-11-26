"""Supplemental Data S1: complete term tallies and equations of every GEP run.

usage: python3 -I 10_supplemental_data.py out.xlsx tallies_dir
(tallies_dir holds the outputs of 06_tally_terms.py in subfolders piml/, baseline/ and permutation/)
"""
import sys
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill
from openpyxl.utils import get_column_letter

OUT, D = sys.argv[1], sys.argv[2].rstrip("/") + "/"
occ = pd.concat([pd.read_csv(D + "piml/term_occurrences.csv"), pd.read_csv(D + "baseline/term_occurrences.csv"), pd.read_csv(D + "permutation/term_occurrences.csv")])
perf = pd.concat([pd.read_csv(D + "piml/performance_per_run.csv"), pd.read_csv(D + "baseline/performance_per_run.csv"), pd.read_csv(D + "permutation/performance_per_run.csv")])
LEVELS = [0.025, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8]
CONF = {
    "S22": "PIML-GEP, head 2 / 2 genes, shear failures (primary)",
    "S33": "PIML-GEP, head 3 / 3 genes, shear failures",
    "SF22": "PIML-GEP, head 2 / 2 genes, incl. flexural failures",
    "SF33": "PIML-GEP, head 3 / 3 genes, incl. flexural failures",
    "B22": "Baseline GEP (no physics), head 2 / 2 genes, shear failures",
    "B33": "Baseline GEP (no physics), head 3 / 3 genes, shear failures",
    "BF22": "Baseline GEP (no physics), head 2 / 2 genes, incl. flexural failures",
    "BF33": "Baseline GEP (no physics), head 3 / 3 genes, incl. flexural failures",
    "P1": "Permutation benchmark 1: PIML-GEP 2 / 2, shear failures, Vu permuted (seed 20261123)",
    "P2": "Permutation benchmark 2: PIML-GEP 2 / 2, shear failures, Vu permuted (seed 20261124)",
    "P3": "Permutation benchmark 3: PIML-GEP 2 / 2, shear failures, Vu permuted (seed 20261126, file dev_shear_perm4.xlsx)",
}
LABEL = {"a_d": "(a/d)", "Bear": "bear", "pw": "ρw"}

def pretty(t):
    for k, v in LABEL.items():
        t = t.replace(k, v)
    return t

occ = occ[occ.merged_nv >= 2].copy()
occ["term"] = occ.merged.where(occ.family != "fc/a_d", "fc/a_d")          # f'c/(a/d)^2 counted with f'c/(a/d)

hdr_font, bold = Font(name="Arial", bold=True, color="FFFFFF"), Font(name="Arial", bold=True)
fill = PatternFill("solid", fgColor="1F4E79")
body = Font(name="Arial")
wb = Workbook()
ws = wb.active; ws.title = "README"
lines = [
    "Supplemental Data S1 — term tallies and equations of every GEP run",
    "Murphy and German Paal, Interpretable Physics Informed Machine Learning for Deep Concrete Beam Shear Feature Interaction Discovery (STENG-17333)",
    "",
    "Each configuration has 77 runs: 7 data-availability levels (2.5, 5, 10, 20, 40, 60, 80% of the 438 development specimens; 495 with flexural failures) × 11 random seeds (0–10).",
    "One solution (the best) is recorded per run. Its GEP sub-expression is expanded into additive terms; each term is factored and its coefficient removed.",
    "Constants and terms involving a single physical quantity are discarded. Equivalent forms are combined: h with d, b with bw, shear span a written as (a/d)·d.",
    "f'c/(a/d)^2 is counted with f'c/(a/d). Each term is counted at most once per run.",
    "Columns of the tally sheets: Runs = number of the 77 runs containing the term; % = Runs/77; Levels = number of the 7 levels at which it appears;",
    "  per-level columns = number of runs, of 11, at that level; Positive % = share of occurrences with a positive coefficient.",
    "Consistency criterion (Methodology): a term appears at ≥3 of 7 levels in each of the four PIML-GEP configurations.",
    "Sheet 'Equations' lists the expression of every run. For the PIML-GEP and baseline runs, it also gives the R² on the training and validation studies and on the held-out test studies;",
    "  for the permutation runs (P1–P3), only the expressions generated are listed.",
    "Variables: fc = f'c (MPa); bw, b, h, d, bear, ag in mm; a_M_V, a_STM = shear span (mm); pw = ρw (%); fy (MPa); expressions in kN.",
    "",
    "Configurations:",
] + [f"  {k}: {v}" for k, v in CONF.items()]
for i, t in enumerate(lines, 1):
    ws.cell(i, 1, t).font = bold if i == 1 else body
ws.column_dimensions["A"].width = 150

def write_table(ws, df):
    for j, c in enumerate(df.columns, 1):
        cell = ws.cell(1, j, c); cell.font = hdr_font; cell.fill = fill; cell.alignment = Alignment(horizontal="center", wrap_text=True)
    for i, row in enumerate(df.itertuples(index=False), 2):
        for j, v in enumerate(row, 1):
            cell = ws.cell(i, j, v); cell.font = body
            if isinstance(v, float):
                cell.number_format = "0.0"
    for j, c in enumerate(df.columns, 1):
        w = max([len(str(c))] + [len(str(v)) for v in df.iloc[:, j - 1].head(200)])
        ws.column_dimensions[get_column_letter(j)].width = min(max(9, w + 2), 60)
    ws.freeze_panes = "B2"

for run in CONF:
    x = occ[occ.run == run]
    g = x.groupby("term")
    runs = g.apply(lambda y: y[["seed", "ptrain"]].drop_duplicates().shape[0])
    t = pd.DataFrame({"Term": [pretty(i) for i in runs.index], "Runs": runs.values,
                      "%": (100 * runs / 77).round(1).values, "Levels": g.ptrain.nunique().values})
    for lv in LEVELS:
        t[f"{lv*100:g}%"] = g.apply(lambda y: y[y.ptrain == lv].seed.nunique()).values
    t["Positive %"] = (100 * g.sign.apply(lambda s: (s > 0).mean())).round(1).values
    t = t.sort_values(["Runs", "Levels"], ascending=False)
    write_table(wb.create_sheet(run), t)

e = perf[["run", "seed", "ptrain", "gep_term", "trainval_r2", "test_r2"]].copy()
e.loc[e.run.isin(["P1", "P2", "P3"]), ["trainval_r2", "test_r2"]] = None   # permutation runs: expressions only
e.columns = ["Configuration", "Seed", "Training fraction", "GEP sub-expression (kN)", "R² train+val", "R² test"]
e["Training fraction"] = e["Training fraction"].astype(float)
e = e.round({"R² train+val": 3, "R² test": 3})
ws = wb.create_sheet("Equations"); write_table(ws, e)
for c in ws["C"][1:]:
    c.number_format = "0.0%"
for col in "EF":
    for c in ws[col][1:]:
        c.number_format = "0.000"
wb.save(OUT)
print("saved", OUT, {r: int((occ.run == r).sum()) for r in CONF}, len(e))
