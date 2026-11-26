"""Write the single-sheet modeling files (13 model columns + Study_ID).

usage: python3 -I 03_export_sets.py deep_beam_dataset.xlsx test_split.json outdir
"""
import sys, json
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font

SRC, META, OUTDIR = sys.argv[1], sys.argv[2], sys.argv[3]
COLS = ["Study_ID", "bw", "b", "h", "d", "a:M/V", "a:STM", "a/d", "Bear", "pw", "fc", "ag", "fy", "Vu"]

x = pd.read_excel(SRC, "deep_beams")
test = set(json.load(open(META))["test_studies"])
is_test = x["Study_ID"].isin(test)
shear = x["Mode"] == "S"

sets = {
    "dev_shear.xlsx": x[~is_test & shear],             # training/development: shear failures
    "test_shear.xlsx": x[is_test & shear],             # frozen held-out test: shear failures
    "test_shear_flexural.xlsx": x[is_test],            # frozen held-out test incl. flexural (sensitivity)
    "dev_shear_flexural.xlsx": x[~is_test],            # development incl. flexural (sensitivity training)
}
for name, df in sets.items():
    path = f"{OUTDIR}/{name}"
    df[COLS].to_excel(path, sheet_name="Sheet1", index=False)
    wb = load_workbook(path)
    for row in wb["Sheet1"].iter_rows():
        for c in row:
            c.font = Font(name="Arial", bold=(c.row == 1))
    wb.save(path)
    print(f"{name:28s} rows={len(df):4d} studies={df['Study_ID'].nunique():3d} flexural={(df['Mode']=='F').sum()}")
