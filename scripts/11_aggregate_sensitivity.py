"""Sensitivity of the aggregate-size dependence of x3 to confounding (Reviewer comments on x3; Appendix table).

usage: python3 -I 11_aggregate_sensitivity.py dev_shear.xlsx test_shear.xlsx piml_term_occurrences.csv out.json

1. Adjusted effect of a_g: log of normalized strength, Vu/(bw d sqrt(f'c)), regressed on log f'c, d, rho_w, a/d, bw and a_g
   (a) pooled, with standard errors clustered by study; (b) with study fixed effects (within-study only);
   (c) pooled, excluding a_g values with fewer than 10 specimens.
2. Matched within-study comparisons: studies with more than one a_g; specimens grouped by d (25-mm bins) and a/d (0.2 bins).
3. Form of the reinforcement-depth term in the calibrated equation: grouped five-fold CV (50 repetitions) with
   d*rho_w/a_g, d*rho_w/sqrt(a_g), d*rho_w, or no third term.
4. How study-specific each input is (share of variance between studies) and how often GEP terms contain it.
"""
import sys, json, re, warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
DEV, TEST, OCC, OUT = sys.argv[1:5]
dev, tst = pd.read_excel(DEV), pd.read_excel(TEST)
res = {}


def prep(d):
    d = d.rename(columns={"a/d": "ad"}).copy()
    d["lv"] = np.log(d.Vu * 1000 / (d.bw * d.d * np.sqrt(d.fc)))
    for c in ["fc", "d", "pw", "ad", "ag", "bw"]:
        d["l" + c] = np.log(d[c])
    return d


F = "lv ~ lfc + ld + lpw + lad + lbw + lag"
for name, d in [("development", prep(dev)), ("all", prep(pd.concat([dev, tst])))]:
    r = {}
    m = smf.ols(F, d).fit(cov_type="cluster", cov_kwds={"groups": d.Study_ID})
    r["pooled_clustered"] = [m.params.lag, *m.conf_int().loc["lag"], int(m.nobs)]
    m = smf.ols(F + " + C(Study_ID)", d).fit()
    r["study_fixed_effects"] = [m.params.lag, *m.conf_int().loc["lag"], int(m.nobs)]
    k = d[d.ag.map(d.ag.value_counts()) >= 10]
    m = smf.ols(F, k).fit(cov_type="cluster", cov_kwds={"groups": k.Study_ID})
    r["excluding_sparse_ag"] = [m.params.lag, *m.conf_int().loc["lag"], int(m.nobs)]
    res[f"ag_exponent_{name}"] = r

a = prep(pd.concat([dev, tst]))
a["v"] = np.exp(a.lv)
pairs = {}
for s, x in a.groupby("Study_ID"):
    if x.ag.nunique() < 2:
        continue
    x = x.assign(adr=(x.ad / 0.2).round() * 0.2, dr=(x.d / 25).astype(int) * 25)   # d within 25 mm, a/d within 0.2
    out = []
    for (dd, ad), y in x.groupby(["dr", "adr"]):
        if y.ag.nunique() > 1:
            out.append({"d": f"{y.d.min()}-{y.d.max()}", "a/d": f"{y.ad.min():.2f}-{y.ad.max():.2f}",
                        **{f"ag={int(g)}": [round(float(z.v.mean()), 3), len(z)] for g, z in y.groupby("ag")}})
    pairs[str(s)] = out
res["within_study_matched_normalized_strength"] = pairs

y = dev.Vu.to_numpy()
Vc = (0.17 * np.sqrt(dev.fc) * dev.bw * dev.d / 1000).to_numpy()
x1, x2 = (dev.d / dev["a/d"]).to_numpy(), (dev.fc / dev["a/d"]).to_numpy()
dp, ag = (dev.d * dev.pw).to_numpy(float), dev.ag.to_numpy(float)
g = dev.Study_ID.to_numpy(); S = np.unique(g)
rng = np.random.default_rng(20261122)
splits = [np.array_split(rng.permutation(S), 5) for _ in range(50)]
forms = {"d*rho_w/a_g": dp / ag, "d*rho_w/sqrt(a_g)": dp / np.sqrt(ag), "d*rho_w": dp, "none": None}
res["third_term_form_cv"] = {}
for k, z in forms.items():
    X = np.c_[x1, x2] if z is None else np.c_[x1, x2, z]
    mae, r2 = [], []
    for sp in splits:
        p = np.zeros(len(y))
        for f in sp:
            te = np.isin(g, f)
            c = np.linalg.lstsq(X[~te], (y - Vc)[~te], rcond=None)[0]
            p[te] = Vc[te] + X[te] @ c
        mae.append(np.abs(y - p).mean()); r2.append(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    res["third_term_form_cv"][k] = {"MAE": float(np.mean(mae)), "R2": float(np.mean(r2))}

O = pd.read_csv(OCC)
O = O[O.merged_nv >= 2]
spec = {}
for c in ["bw", "ag", "Bear", "fy", "d", "fc", "a/d", "pw"]:   # b and h are merged with bw and d when terms are combined
    x = dev[c].astype(float); m = x.groupby(g).transform("mean")
    has = O.merged.apply(lambda t, v=c.replace("a/d", "a_d"): re.search(r"(^|[^A-Za-z_])" + re.escape(v) + r"($|[^A-Za-z_])", t) is not None)
    runs = O[has].drop_duplicates(["run", "seed", "ptrain"]).groupby("run").size().to_dict()
    spec[c] = {"between_study_share": float(1 - ((x - m) ** 2).sum() / ((x - x.mean()) ** 2).sum()),
               "studies_where_it_varies": int((x.groupby(g).nunique() > 1).sum()),
               "runs_with_term_containing_it": runs}
res["study_specificity"] = spec
json.dump(res, open(OUT, "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in res.items() if k != "within_study_matched_normalized_strength"}, indent=1, default=lambda v: round(float(v), 3)))
print(json.dumps(res["within_study_matched_normalized_strength"], indent=0))
