"""Single final evaluation on the 22 held-out test studies (108 shear failures).

usage: python3 -I 09_test_evaluation.py dev_shear.xlsx test_shear.xlsx fit_results.json outdir
Calibrated equations: coefficients fitted once on the development pool (fit_results.json), applied unchanged.
Code and published expressions: evaluated directly (no fitting).
ML models: hyperparameters tuned on the full development pool by grouped 3-fold CV (same grids as the benchmarks),
refitted on the full pool, applied once to the test studies; repeated for 10 random states (mean and sd reported).
"""
import sys, json, warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, GridSearchCV

warnings.filterwarnings("ignore")
DEV, TEST, FIT, OUT = sys.argv[1:5]
COLS = {"a:M/V": "a_MV", "a:STM": "a_STM", "a/d": "ad"}
dev = pd.read_excel(DEV).rename(columns=COLS)
test = pd.read_excel(TEST).rename(columns=COLS)
fit = json.load(open(FIT))
assert not set(dev.Study_ID) & set(test.Study_ID)


def code_preds(d):
    rho = d.pw.to_numpy() / 100
    fc, bw, dd, h, ad, fy, ag = (d[c].to_numpy(float) for c in ["fc", "bw", "d", "h", "ad", "fy", "ag"])
    sq = np.sqrt(fc); sqc = np.minimum(sq, 8.3)
    out = {}
    out["ACI Vc, Eq. (6)"] = 0.17 * sq * bw * dd / 1000
    lam_s = np.minimum(np.sqrt(2 / (1 + 0.004 * dd)), 1.0)
    out["ACI 318-19 Table 22.5.5.1(c)"] = np.minimum(0.66 * lam_s * rho ** (1 / 3) * sqc * bw * dd, 0.42 * sqc * bw * dd) / 1000
    dv = np.maximum(0.9 * dd, 0.72 * h)
    sze = np.where(ag < 20, 35 * dv / (15 + np.where(fc > 70, 0, ag)), dv)
    beta = np.where(fy <= 400, 230 / (1000 + sze), 520 / ((1 + fy / 320) * (1000 + sze)))
    out["CSA A23.3-24, sectional"] = beta * np.minimum(sq, 8.0) * bw * dv / 1000
    # strut-and-tie (same assumptions as benchmarks.py)
    a = d.a_STM.to_numpy(float); lb = d.Bear.to_numpy(float); wt = 2 * (h - dd); As = rho * bw * dd
    best = np.zeros(len(d))
    for frac in np.linspace(0.02, 0.6, 117):
        hc = frac * dd; jd = dd - hc / 2; th = np.arctan(jd / a); s_, c_ = np.sin(th), np.cos(th); f = 0.85 * fc
        caps = np.vstack([f * bw * hc * np.tan(th), f * bw * lb, f * bw * (lb * s_ + hc * c_) * s_, f * 0.8 * bw * lb,
                          f * 0.8 * bw * (lb * s_ + wt * c_) * s_,
                          f * 0.4 * bw * np.minimum(lb * s_ + hc * c_, lb * s_ + wt * c_) * s_, As * fy * np.tan(th)])
        best = np.maximum(best, caps.min(axis=0))
    out["ACI 318-19 strut-and-tie"] = best / 1000
    out["Megahed (2024a)"] = 1.5 * fc ** (0.85 - 0.22 * ad) * rho ** (0.29 - ad * rho) * bw * h / 1000
    return out


def piml(d, c):
    vc = 0.17 * np.sqrt(d.fc) * d.bw * d.d / 1000
    X = np.c_[d.d / d.ad, d.fc / d.ad, d.d * d.pw / d.ag]
    return (vc + X @ np.asarray(c)).to_numpy() if hasattr(vc, "to_numpy") else vc + X @ np.asarray(c)


def metrics(y, p):
    r = p / y
    return dict(R2=1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum(), MAE=np.abs(y - p).mean(),
                RMSE=np.sqrt(((y - p) ** 2).mean()), ratio_mean=r.mean(), ratio_cov=r.std(ddof=1) / r.mean(),
                unsafe=100 * (p > y).mean(), very_conservative=100 * (p < y / 1.5).mean())


y = test.Vu.to_numpy()
res = {"n": len(test), "studies": int(test.Study_ID.nunique()), "models": {}}
preds = pd.DataFrame({"Study_ID": test.Study_ID, "Vu": y})
for k, p in code_preds(test).items():
    res["models"][k] = metrics(y, p); preds[k] = p
for key, nm in [("shear", "Calibrated, least squares"), ("shear_rel", "Calibrated, relative error")]:
    p = np.asarray(piml(test, fit[key]["coef"]), float)
    res["models"][nm] = metrics(y, p); preds[nm] = p
    for lim in ["5%", "10%"]:
        phi = fit[key]["phi"][lim]
        res["models"][nm][f"unsafe_phi_{lim}"] = 100 * (phi * p > y).mean()
        res["models"][nm][f"phi_{lim}"] = phi

# ML models
FEAT = ["bw", "b", "h", "d", "a_MV", "a_STM", "ad", "Bear", "pw", "fc", "ag", "fy"]
Xd, Xt, yd, gd = dev[FEAT].to_numpy(float), test[FEAT].to_numpy(float), dev.Vu.to_numpy(), dev.Study_ID.to_numpy()
def ml(rs):
    return {
        "Random forest": (RandomForestRegressor(n_estimators=300, random_state=rs, n_jobs=-1),
                          {"max_features": [0.33, 0.66, 1.0], "min_samples_leaf": [1, 3, 5]}),
        "Gradient-boosted trees": (GradientBoostingRegressor(random_state=rs, subsample=0.8),
                                   {"n_estimators": [200, 500, 1000], "learning_rate": [0.03, 0.1], "max_depth": [2, 3]}),
        "Neural network": (TransformedTargetRegressor(
            regressor=make_pipeline(FunctionTransformer(np.log), StandardScaler(), MLPRegressor(max_iter=5000, random_state=rs)),
            func=np.log, inverse_func=np.exp),
            {"regressor__mlpregressor__hidden_layer_sizes": [(8,), (16,), (32, 16)],
             "regressor__mlpregressor__alpha": [0.1, 1.0, 10.0, 30.0, 100.0]}),
    }
rng = np.random.default_rng(20261122)
mlres = {}
for rs in range(10):
    perm = rng.permutation(np.unique(gd))                     # random grouping of studies into the 3 inner folds
    fold_of = {s: i % 3 for i, s in enumerate(perm)}
    cv = list(GroupKFold(3).split(Xd, yd, groups=np.array([fold_of[s] for s in gd])))
    for nm, (est, grid) in ml(rs).items():
        gs = GridSearchCV(est, grid, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1).fit(Xd, yd)
        p = gs.predict(Xt)
        mlres.setdefault(nm, []).append(metrics(y, p))
        preds[f"{nm} (rs={rs})"] = p
    print("random state", rs, "done", flush=True)
for nm, L in mlres.items():
    df = pd.DataFrame(L)
    res["models"][nm] = df.mean().to_dict()
    res["models"][nm]["sd"] = df.std().to_dict()

# bias of the calibrated equations on the test studies, by width and strength
for nm in ["Calibrated, least squares", "Calibrated, relative error", "ACI Vc, Eq. (6)"]:
    r = preds[nm] / preds.Vu
    res.setdefault("by_width", {})[nm] = r.groupby(pd.cut(test.bw, [0, 152, 178, 1e4], labels=["<=152", "153-178", ">178"]),
                                                    observed=True).agg(["count", "mean", lambda x: 100 * (x > 1).mean()]).round(3).to_dict()
    res.setdefault("study_ratio_range", {})[nm] = [float(r.groupby(test.Study_ID).mean().min()), float(r.groupby(test.Study_ID).mean().max())]
preds.to_csv(f"{OUT}/test_predictions.csv", index=False)
json.dump(res, open(f"{OUT}/test_results.json", "w"), indent=1, default=float)
pd.set_option("display.width", 220)
print(pd.DataFrame({k: {m: v for m, v in d.items() if m != "sd"} for k, d in res["models"].items()}).T.round(3).to_string())
print({k: round(v["sd"]["R2"], 3) for k, v in res["models"].items() if "sd" in v})
print(json.dumps(res["by_width"], indent=0, default=str)[:1500])
