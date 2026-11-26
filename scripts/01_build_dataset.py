"""Build the cleaned deep-beam dataset from the source database.

usage: python3 -I 01_build_dataset.py collins_database.xlsx deep_beam_dataset.xlsx
Keeps beams with a/d < 2.5 (605), removes one exact duplicate (604), cleans study names, and writes the
workbook with the deep_beams, full_database, filtering, studies and table1 sheets.
"""
import sys
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill
from openpyxl.utils import get_column_letter

SRC, OUT = sys.argv[1], sys.argv[2]
o = pd.read_excel(SRC, "Sheet1")
o.loc[o["Year"] == 1132007, "Year"] = 2007  # data-entry error in original (Ref 113)

# ---- clean study names (Excel auto-fill had incremented some author strings) ----
manual = {39: "Manuel", 93: "Adebar", 26: "Kani"}
first_author = o.groupby("Ref")["Author"].first()
o["Study"] = o["Ref"].map(lambda r: manual.get(r, first_author[r]))
o["Study_ID"] = o["Ref"]

INPUTS = ["bw", "b", "h", "d", "a:M/V", "a:STM", "a/d", "Bear", "pw", "fc", "ag", "fy", "Vu"]

dp = o[o["a/d"] < 2.5].copy()
assert len(dp) == 605
# Exact duplicate (identical inputs and Vu): Taylor 5A / 5B. Keep 5A, drop 5B.
assert dp.loc[887, INPUTS].equals(dp.loc[888, INPUTS])
dp = dp.drop(index=888)
assert len(dp) == 604 and not dp.duplicated(INPUTS).any()
dp["Shear_failure"] = (dp["Mode"] == "S").astype(int)
dp["Primary_set"] = dp["Shear_failure"]
dp["Sensitivity_set"] = 1
noVu = [c for c in INPUTS if c != "Vu"]
rep = dp[dp.duplicated(noVu, keep=False)]
gid = {k: i + 1 for i, k in enumerate(rep.groupby(noVu).groups.keys())}
dp["Replicate_group"] = dp.apply(lambda r: gid.get(tuple(r[c] for c in noVu), ""), axis=1)

deep_cols = (["Study_ID", "Study", "Year", "ID", "Beam", "Load", "Mode", "Shear_failure",
              "Primary_set", "Sensitivity_set", "Mmax/Mn", "A"]
             + INPUTS + ["Replicate_group",
                         "ACI-Mode", "ACI-Exp/Pred", "CSA-Mode", "CSA-Exp/Pred", "beta"])
deep = dp[deep_cols].rename(columns={"ID": "Database_ID"})
full = o[["Study_ID", "Study"] + [c for c in o.columns if c not in ("Study_ID", "Study", "Author", "Ref")]
         ].rename(columns={"ID": "Database_ID"})

wb = Workbook()
HDR = Font(name="Arial", bold=True)
BODY = Font(name="Arial")
NOTE = Font(name="Arial", italic=True, color="555555")
FILL = PatternFill("solid", start_color="D9E1F2")

def write_df(ws, df):
    ws.append(list(df.columns))
    for row in df.itertuples(index=False):
        ws.append([None if (isinstance(v, float) and pd.isna(v)) else v for v in row])
    for c in ws[1]:
        c.font = HDR; c.fill = FILL; c.alignment = Alignment(horizontal="center")
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.font = BODY
    ws.freeze_panes = "A2"
    for i, col in enumerate(df.columns, 1):
        w = max(len(str(col)), *(len(str(v)) for v in df.iloc[:200, i - 1])) + 2
        ws.column_dimensions[get_column_letter(i)].width = min(w, 34)

# ---- README ----
ws = wb.active; ws.title = "README"
readme = [
    ("Deep-beam dataset v2 (revision of STENG-17333)", HDR),
    ("Source: data/source/collins_database.xlsx (Sheet1 of beam_v1_original.xlsx; Collins et al. 2008 database, 1,849 beams without stirrups).", BODY),
    ("", BODY),
    ("Sheets", HDR),
    ("deep_beams: the 605 specimens with a/d < 2.5 used in the submitted paper, minus one exact duplicate (604 rows), with study, load and failure-mode information.", BODY),
    ("full_database: all 1,849 records, used by the filtering counts.", BODY),
    ("filtering: record counts at each filtering step (live formulas on full_database / deep_beams).", BODY),
    ("studies: one row per source study, for grouped validation and the reviewer-requested summary table (formulas).", BODY),
    ("table1: descriptive statistics for the deep-beam subset, all 605 and shear failures only (formulas).", BODY),
    ("", BODY),
    ("Modeling sets (decided for the revision)", HDR),
    ("Primary set (Primary_set = 1): shear failures only, 546 specimens. Used for all model training and evaluation.", BODY),
    ("Sensitivity set (Sensitivity_set = 1): all 604 deep beams, including the 58 flexural failures. Used only to check that results hold with the flexural failures included.", BODY),
    ("Removed: Taylor 5B (Database_ID 888), an exact duplicate of Taylor 5A (Database_ID 887): identical in all 13 model columns including Vu. 5A is kept.", BODY),
    ("", BODY),
    ("Key columns in deep_beams", HDR),
    ("Study_ID: source-study key (database 'Ref'). Use this as the group label for grouped cross-validation and the held-out test set.", BODY),
    ("Study: cleaned study name. Some 'Author' strings in the original were incremented by Excel auto-fill (e.g., 'Adebar June 2000'...'2005', 'Manuel ... 39'...'50'); 'Ref' is consistent, so it is used as the key.", BODY),
    ("Database_ID: row ID in the original database, for traceability.", BODY),
    ("Load: loading type from the database (P = point load; U1, U2 = uniform load variants).", BODY),
    ("Mode: observed failure mode from the database (S = shear, F = flexure). The database does not separate bearing, anchorage or crushing failures.", BODY),
    ("Shear_failure: 1 if Mode = S, else 0.", BODY),
    ("Primary_set / Sensitivity_set: membership flags for the two modeling sets above.", BODY),
    ("Mmax/Mn: maximum moment at failure divided by nominal flexural capacity, from the database.", BODY),
    ("A: unlabeled 0/1 column carried over from the original database (1 for 8 deep specimens). Its meaning is not documented in the file; it is not used by the model.", BODY),
    ("bw ... Vu: the 13 model inputs/target, identical to beam_v1_Deep.xlsx (same names, order and values; same row order apart from the removed duplicate).", BODY),
    ("Replicate_group: shared number for specimens with identical inputs but different Vu (replicate tests).", BODY),
    ("ACI-Mode ... beta: code-check columns from the original database, kept for benchmarking.", BODY),
    ("", BODY),
    ("Corrections to the original", HDR),
    ("Year for Study_ID 113 (NCSU MMFX tests) was recorded as 1132007 in the original; corrected to 2007. Year is not a model input.", BODY),
    ("No other values were changed.", BODY),
    ("", BODY),
    ("Note on the 1,849 vs 1,847 count in the paper", HDR),
    ("605 records have a/d < 2.5 and 1,244 have a/d >= 2.5 (56 exactly 2.5, 1,188 above). 605 + 1,244 = 1,849, so no records are missing; the paper's '1,242 slender beams' was a miscount.", BODY),
]
for text, f in readme:
    ws.append([text]); ws.cell(ws.max_row, 1).font = f
ws.column_dimensions["A"].width = 150

ws_d = wb.create_sheet("deep_beams"); write_df(ws_d, deep)
ws_f = wb.create_sheet("full_database"); write_df(ws_f, full)

# column letter helpers
def col(ws_df_cols, name):
    return get_column_letter(ws_df_cols.index(name) + 1)
DC = list(deep.columns); FC = list(full.columns)
nD, nF = len(deep) + 1, len(full) + 1
def drng(name): return f"deep_beams!${col(DC,name)}$2:${col(DC,name)}${nD}"
def frng(name): return f"full_database!${col(FC,name)}$2:${col(FC,name)}${nF}"

# ---- filtering ----
ws = wb.create_sheet("filtering")
ws.append(["Step", "Records", "Note"])
rows = [
    ("Full database", f"=COUNTA({frng('Database_ID')})", "Collins et al. (2008) database of beams without stirrups"),
    ("  a/d >= 2.5 (excluded: not deep)", f'=COUNTIFS({frng("a/d")},">=2.5")', ""),
    ("      of which a/d = 2.5 exactly", f'=COUNTIFS({frng("a/d")},2.5)', "boundary cases, treated as not deep"),
    ("      of which a/d > 2.5", f'=COUNTIFS({frng("a/d")},">2.5")', ""),
    ("Deep beams, a/d < 2.5 (submitted paper)", f'=COUNTIFS({frng("a/d")},"<2.5")', "matches the 605 rows of beam_v1_Deep.xlsx exactly"),
    ("  exact duplicate removed", f'=B6-COUNTA({drng("Database_ID")})', "Taylor 5B (Database_ID 888), duplicate of Taylor 5A"),
    ("Sensitivity set: all deep beams", f'=COUNTA({drng("Database_ID")})', "used only for the sensitivity check"),
    ("  flexural failures excluded (Mode F)", f'=COUNTIFS({drng("Mode")},"F")', "Vu is the shear at flexural failure, a lower bound on shear capacity"),
    ("Primary set: shear failures (Mode S)", f'=COUNTIFS({drng("Mode")},"S")', "used for all model training and evaluation"),
    ("  specimens in replicate groups (same inputs, different Vu)", f'=COUNTIF({drng("Replicate_group")},">0")', "kept; grouped CV keeps them together"),
    ("  missing values in the 13 model columns", "=" + "+".join(f"COUNTBLANK({drng(c)})" for c in INPUTS), ""),
    ("Source studies, sensitivity set", "=COUNTA(studies!$A$2:$A$60)", ""),
    ("Source studies, primary set", '=COUNTIF(studies!$E$2:$E$60,">0")', ""),
]
for r in rows:
    ws.append(list(r))
for c in ws[1]: c.font = HDR; c.fill = FILL
for row in ws.iter_rows(min_row=2):
    for c in row: c.font = BODY
ws.column_dimensions["A"].width = 58; ws.column_dimensions["B"].width = 12; ws.column_dimensions["C"].width = 60

# ---- studies ----
ws = wb.create_sheet("studies")
st = deep.groupby("Study_ID").agg(Study=("Study", "first"), Year=("Year", "first")).reset_index().sort_values("Study_ID")
ws.append(["Study_ID", "Study", "Year", "n specimens", "n shear (S)", "n flexure (F)",
           "n point load", "n uniform load", "a/d min", "a/d max", "d min (mm)", "d max (mm)",
           "f'c min (MPa)", "f'c max (MPa)", "ag min (mm)", "ag max (mm)"])
for i, r in enumerate(st.itertuples(index=False), start=2):
    k = f"$A{i}"
    sid = drng("Study_ID")
    def mm(fn, name): return f"=_xlfn.{fn}({drng(name)},{sid},{k})"
    ws.append([r.Study_ID, r.Study, r.Year,
               f"=COUNTIF({sid},{k})",
               f'=COUNTIFS({sid},{k},{drng("Mode")},"S")',
               f'=COUNTIFS({sid},{k},{drng("Mode")},"F")',
               f'=COUNTIFS({sid},{k},{drng("Load")},"P")',
               f'=COUNTIFS({sid},{k},{drng("Load")},"U*")',
               mm("MINIFS", "a/d"), mm("MAXIFS", "a/d"), mm("MINIFS", "d"), mm("MAXIFS", "d"),
               mm("MINIFS", "fc"), mm("MAXIFS", "fc"), mm("MINIFS", "ag"), mm("MAXIFS", "ag")])
last = ws.max_row
ws.append(["Total", "", "", f"=SUM(D2:D{last})", f"=SUM(E2:E{last})", f"=SUM(F2:F{last})",
           f"=SUM(G2:G{last})", f"=SUM(H2:H{last})"])
for c in ws[1]: c.font = HDR; c.fill = FILL; c.alignment = Alignment(wrap_text=True, horizontal="center")
for row in ws.iter_rows(min_row=2):
    for c in row: c.font = BODY
for c in ws[ws.max_row]: c.font = HDR
ws.column_dimensions["B"].width = 46
for j in range(3, 17): ws.column_dimensions[get_column_letter(j)].width = 11
ws.freeze_panes = "C2"

# ---- table1 ----
ws = wb.create_sheet("table1")
desc = {"bw": ("Web width", "mm"), "b": ("Flange width", "mm"), "h": ("Depth", "mm"), "d": ("Effective depth", "mm"),
        "a:M/V": ("Distance from point of inflection to maximum moment location", "mm"),
        "a:STM": ("Distance from center of applied load to center of support", "mm"),
        "a/d": ("Shear span-to-depth ratio", "-"), "Bear": ("Length of bearing plate", "mm"),
        "pw": ("Longitudinal reinforcement ratio", "%"), "fc": ("Concrete compressive strength", "MPa"),
        "ag": ("Maximum aggregate size", "mm"), "fy": ("Longitudinal steel yield strength", "MPa"),
        "Vu": ("Ultimate shear strength", "kN")}
ws.append(["Sensitivity set: all 604 deep beams (a/d < 2.5)"]); ws.cell(1, 1).font = HDR
hdr = ["Parameter", "Description", "Unit", "Mean", "Std. dev.", "Min", "Max", "Missing"]
ws.append(hdr)
for c in ws[2]: c.font = HDR; c.fill = FILL
for p in INPUTS:
    R = drng(p)
    ws.append([p, desc[p][0], desc[p][1], f"=AVERAGE({R})", f"=STDEV({R})", f"=MIN({R})", f"=MAX({R})", f"=COUNTBLANK({R})"])
ws.append([])
start2 = ws.max_row + 1
ws.append(["Primary set: shear failures only (Mode = S), 546 specimens"]); ws.cell(start2, 1).font = HDR
ws.append(hdr)
for c in ws[start2 + 1]: c.font = HDR; c.fill = FILL
M = drng("Mode")
for p in INPUTS:
    R = drng(p)
    n = f'COUNTIFS({M},"S")'
    mean = f'AVERAGEIFS({R},{M},"S")'
    sd = f'=SQRT(SUMPRODUCT(({M}="S")*({R}-{mean})^2)/({n}-1))'
    ws.append([p, desc[p][0], desc[p][1], f"={mean}", sd,
               f'=_xlfn.MINIFS({R},{M},"S")', f'=_xlfn.MAXIFS({R},{M},"S")',
               f'=COUNTIFS({M},"S",{R},"")'])
for row in ws.iter_rows(min_row=3):
    for c in row:
        if c.row in (start2, start2 + 1):
            continue
        c.font = BODY
        if c.column in (4, 5, 6, 7): c.number_format = "0.00"
ws.column_dimensions["A"].width = 11; ws.column_dimensions["B"].width = 58
for j in range(3, 9): ws.column_dimensions[get_column_letter(j)].width = 11

wb.save(OUT)
print("saved", len(deep), len(full), len(st))
