"""Choose a frozen, study-grouped test set (~20% of the primary shear-failure set).

Random search over subsets of source studies (Kani kept in development). Each candidate scores:
  mean KS + worst KS across key variables      (distribution match, test vs development)
  + load-type share difference
  + specimen-count miss from the 20% target
  + penalty for test values outside the development range (no extrapolation at test time)
The lowest-scoring candidate is frozen; seed and study list are recorded.

usage: python3 -I 02_make_split.py deep_beam_dataset.xlsx out_prefix   (writes out_prefix_meta.json and out_prefix_balance.csv)
"""
import sys, json
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

SRC, OUT = sys.argv[1], sys.argv[2]
SEED = 20261117
N_CAND = 150000
TARGET_FRAC = 0.20
KEEP_IN_DEV = [26]                     # Kani (1964): 92 specimens, 17% of data
VARS = ["a/d", "fc", "d", "bw", "pw", "ag", "Bear", "fy", "Vu"]

x = pd.read_excel(SRC, "deep_beams")
p = x[x["Primary_set"] == 1].reset_index(drop=True)
uni = p["Load"].str.startswith("U").to_numpy().astype(float)
N = len(p); target = TARGET_FRAC * N
sid = p["Study_ID"].to_numpy()
studies = np.unique(sid)
sizes = {s: int((sid == s).sum()) for s in studies}
pool = np.array([s for s in studies if s not in KEEP_IN_DEV])
V = p[VARS].to_numpy(float)
member = {s: (sid == s) for s in studies}

def ks_fast(a, b):
    allv = np.sort(np.concatenate([a, b]))
    ca = np.searchsorted(np.sort(a), allv, side="right") / len(a)
    cb = np.searchsorted(np.sort(b), allv, side="right") / len(b)
    return np.abs(ca - cb).max()

def score_of(mask):
    ks = np.array([ks_fast(V[mask, j], V[~mask, j]) for j in range(len(VARS))])
    load = abs(uni[mask].mean() - uni[~mask].mean())
    lo, hi = V[~mask].min(0), V[~mask].max(0)
    outside = ((V[mask] < lo) | (V[mask] > hi)).any(1).mean()
    n = mask.sum()
    return ks.mean() + ks.max() + load + abs(n - target) / target + 5 * outside, ks

rng = np.random.default_rng(SEED)
best = None
for _ in range(N_CAND):
    order = rng.permutation(pool)
    chosen, n = [], 0
    for s in order:
        if n + sizes[s] <= target * 1.05:
            chosen.append(s); n += sizes[s]
        if n >= target * 0.95:
            break
    if not (0.95 * target <= n <= 1.05 * target):
        continue
    mask = np.zeros(N, bool)
    for s in chosen:
        mask |= member[s]
    sc, ks = score_of(mask)
    if best is None or sc < best[0]:
        best = (sc, sorted(int(c) for c in chosen), int(n), ks)

sc, test_studies, n_test, ks = best
te = p["Study_ID"].isin(test_studies).to_numpy()
rows = []
for j, v in enumerate(VARS):
    a, b = p.loc[~te, v], p.loc[te, v]
    r = ks_2samp(b, a)
    rows.append(dict(Variable=v, Dev_mean=a.mean(), Test_mean=b.mean(), Dev_median=a.median(), Test_median=b.median(),
                     Dev_min=a.min(), Test_min=b.min(), Dev_max=a.max(), Test_max=b.max(),
                     KS_stat=r.statistic, KS_p=r.pvalue))
bal = pd.DataFrame(rows)
lo, hi = V[~te].min(0), V[~te].max(0)
meta = dict(seed=SEED, candidates=N_CAND, target_fraction=TARGET_FRAC, kept_in_dev=[int(k) for k in KEEP_IN_DEV],
            test_studies=test_studies, n_test_studies=len(test_studies), n_test=n_test,
            n_dev=int(N - n_test), n_dev_studies=int(len(studies) - len(test_studies)),
            mean_KS=float(ks.mean()), max_KS=float(ks.max()),
            test_specimens_outside_dev_range=int(((V[te] < lo) | (V[te] > hi)).any(1).sum()),
            uniform_load_share_dev=float(uni[~te].mean()), uniform_load_share_test=float(uni[te].mean()))
json.dump(meta, open(OUT + "_meta.json", "w"), indent=1)
bal.to_csv(OUT + "_balance.csv", index=False)
print(json.dumps(meta, indent=1)); print(bal.round(3).to_string())
print(p[te].groupby(["Study_ID", "Study"]).size().to_string())
