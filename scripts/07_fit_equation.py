"""Calibrate V_u = V_c + c1*d/(a/d) + c2*fc/(a/d) + c3*d*pw/ag on development data only.

usage: python3 -I 07_fit_equation.py dev_shear.xlsx dev_shear_flexural.xlsx outdir
- Two fits: "ls" = least squares on V_u - V_c; "rel" = least squares on relative error (weights 1/V_u).
- V_c (ACI 318-19 Table 22.5.5.1(a), lambda = 1) is kept with coefficient 1; c1-c3 by least squares on V_u - V_c.
- 95% CIs: cluster bootstrap resampling whole studies (2,000 resamples, percentile).
- Out-of-sample estimate: 5-fold cross-validation with whole studies held out, repeated 50 times.
- The held-out test studies are not read.
"""
import sys, json
import numpy as np
import pandas as pd

DEV, DEVF, OUT = sys.argv[1:4]
rng = np.random.default_rng(20261121)
NBOOT, NREP, K = 2000, 50, 5

def prep(path):
    d = pd.read_excel(path)
    ad = d["a/d"]
    d["Vc"] = 0.17 * np.sqrt(d.fc) * d.bw * d.d / 1000          # kN
    d["x1"] = d.d / ad                                          # mm
    d["x2"] = d.fc / ad                                         # MPa
    d["x3"] = d.d * d.pw / d.ag                                 # -, pw in percent
    return d

X = ["x1", "x2", "x3"]

MODE = "ls"   # "ls": least squares on V_u - V_c;  "rel": least squares on relative error (weights 1/V_u)

def fit(d):
    A, y = d[X].to_numpy(), (d.Vu - d.Vc).to_numpy()
    if MODE == "rel":
        w = 1 / d.Vu.to_numpy()
        A, y = A * w[:, None], y * w
    return np.linalg.lstsq(A, y, rcond=None)[0]

def predict(d, c):
    return d.Vc.to_numpy() + d[X].to_numpy() @ c

def metrics(y, p):
    r = p / y
    return dict(R2=1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum(), MAE=np.abs(y - p).mean(),
                RMSE=np.sqrt(((y - p) ** 2).mean()), ratio_mean=r.mean(), ratio_cov=r.std(ddof=1) / r.mean(),
                unsafe=100 * (p > y).mean(), very_conservative=100 * (p < y / 1.5).mean())

def boot(d):
    studies = d.Study_ID.unique()
    groups = {s: d[d.Study_ID == s] for s in studies}
    out = []
    for _ in range(NBOOT):
        pick = rng.choice(studies, len(studies), replace=True)
        out.append(fit(pd.concat([groups[s] for s in pick])))
    return np.array(out)

def grouped_cv(d):
    studies = d.Study_ID.unique()
    preds = np.zeros((NREP, len(d)))
    for r in range(NREP):
        for fold in np.array_split(rng.permutation(studies), K):
            te = d.Study_ID.isin(fold).to_numpy()
            preds[r, te] = predict(d[te], fit(d[~te]))
    return preds

res = {}
for MODE, name, path in [("ls", "shear", DEV), ("ls", "shear_flexural", DEVF), ("rel", "shear_rel", DEV), ("rel", "shear_flexural_rel", DEVF)]:
    d = prep(path)
    c = fit(d)
    B = boot(d)
    P = grouped_cv(d)
    y = d.Vu.to_numpy()
    cv = pd.DataFrame([metrics(y, P[r]) for r in range(NREP)])
    res[name] = dict(
        n=len(d), studies=int(d.Study_ID.nunique()),
        coef=c.tolist(), ci_lo=np.percentile(B, 2.5, axis=0).tolist(), ci_hi=np.percentile(B, 97.5, axis=0).tolist(),
        boot_se=B.std(axis=0, ddof=1).tolist(), share_boot_positive=(B > 0).mean(axis=0).tolist(),
        insample=metrics(y, predict(d, c)), vc_only=metrics(y, d.Vc.to_numpy()),
        cv_mean=cv.mean().to_dict(), cv_sd=cv.std().to_dict())
    if name in ("shear", "shear_rel"):
        pcv = P.mean(axis=0)                     # average cross-validated prediction per specimen
        d["V_cv"] = pcv
        d["V_fit"] = predict(d, c)
        d.to_csv(f"{OUT}/dev_predictions_{MODE}.csv", index=False)
        # bias by strength level (terciles of V_u)
        d["band"] = pd.qcut(d.Vu, 3, labels=["low", "mid", "high"])
        d["wband"] = pd.qcut(d.bw, 3, labels=["narrow", "mid", "wide"])
        res[name]["by_width"] = d.groupby("wband", observed=True).apply(
            lambda g: pd.Series(dict(n=len(g), bw_range=f"{g.bw.min():.0f}-{g.bw.max():.0f}",
                                     ratio_mean=(g.V_cv / g.Vu).mean(), unsafe=100 * (g.V_cv > g.Vu).mean()))).to_dict("index")
        res[name]["by_strength"] = d.groupby("band", observed=True).apply(
            lambda g: pd.Series(dict(n=len(g), Vu_range=f"{g.Vu.min():.0f}-{g.Vu.max():.0f}",
                                     ratio_mean=(g.V_cv / g.Vu).mean(), unsafe=100 * (g.V_cv > g.Vu).mean()))).to_dict("index")
        # per-study mean ratio of cross-validated prediction
        st = d.groupby("Study_ID").apply(lambda g: (g.V_cv / g.Vu).mean())
        res[name]["study_ratio"] = dict(min=st.min(), q25=st.quantile(.25), median=st.median(), q75=st.quantile(.75),
                                         max=st.max(), n_within_20pct=int(((st > 0.8) & (st < 1.2)).sum()), n=len(st))
        # resistance factor: phi so that phi*V_cv exceeds V_u in at most 5% / 10% of specimens
        ratio = d.Vu / d.V_cv
        res[name]["phi"] = {"5%": float(np.quantile(ratio, 0.05)), "10%": float(np.quantile(ratio, 0.10))}
        # each term's share of the fitted prediction
        contrib = d[X].to_numpy() * c
        res[name]["mean_contrib_kN"] = dict(Vc=d.Vc.mean(), **{x: contrib[:, i].mean() for i, x in enumerate(X)})
        # correlation of cross-validated residual with variables
        resid = d.Vu - d.V_cv
        res[name]["resid_corr"] = {v: float(np.corrcoef(resid, d[v])[0, 1]) for v in ["a/d", "fc", "d", "pw", "ag", "bw"]}
        res[name]["negative_predictions"] = int((pcv <= 0).sum())

json.dump(res, open(f"{OUT}/fit_results.json", "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=lambda o: round(float(o), 4)))
