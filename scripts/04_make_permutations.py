"""Write the permuted copies of the development pool used in the permutation benchmark.

usage: python3 -I 04_make_permutations.py dev_shear.xlsx outdir [index ...]
Each copy is dev_shear.xlsx with the Vu column randomly permuted across specimens (numpy default_rng);
every other column, including Study_ID, and the row order are unchanged, so the study-grouped splits are
identical to the real runs. Copy i uses seed 20261122 + i. The paper uses copies 1, 2 and 4.
"""
import sys
import numpy as np
import pandas as pd

SRC, OUT = sys.argv[1], sys.argv[2]
IDX = [int(i) for i in sys.argv[3:]] or [1, 2, 4]
d = pd.read_excel(SRC)
for i in IDX:
    p = d.copy()
    p["Vu"] = np.random.default_rng(20261122 + i).permutation(d.Vu.to_numpy())
    p.to_excel(f"{OUT}/dev_shear_perm{i}.xlsx", index=False)
    print(f"dev_shear_perm{i}.xlsx  seed {20261122 + i}")
