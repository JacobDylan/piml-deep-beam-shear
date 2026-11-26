"""Extract the equation table embedded in each OpenFormula report (runs/<config>/report.html).

usage: python3 -I 05_extract_reports.py runs_dir
Writes runs/<config>/final_equations.csv with the best solution (rank 1) of each of the 77 runs.
"""
import sys, re, io, base64
from pathlib import Path
import pandas as pd

for rep in sorted(Path(sys.argv[1]).glob("*/report.html")):
    h = rep.read_text(encoding="utf-8")
    m = re.search(r'download="final_equations\.csv"\s+href="data:text/csv;base64,([^"]+)"', h)
    e = pd.read_csv(io.BytesIO(base64.b64decode(re.sub(r"\s", "", m.group(1)))))
    if "rank" in e:
        e = e[e["rank"] == 1]
    assert len(e) == 77, (rep, len(e))
    e.to_csv(rep.parent / "final_equations.csv", index=False)
    print(rep.parent.name, len(e))
