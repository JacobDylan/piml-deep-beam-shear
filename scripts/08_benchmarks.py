"""Benchmarks on the development pool (438 shear failures); the held-out test studies are not read.

usage: python3 -I 08_benchmarks.py dev_shear.xlsx outdir
Code and published expressions (no fitting) are evaluated on every development specimen.
Fitted models (the two calibrated PIML forms and the ML models) are evaluated by repeated five-fold cross-validation
with whole studies held out; ML hyperparameters are tuned inside each outer training fold by grouped 3-fold CV (nested).
All strengths in kN; f'c in MPa; lengths in mm; pw in the files is in percent.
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
SRC, OUT = sys.argv[1:3]
d = pd.read_excel(SRC).rename(columns={"a:M/V": "a_MV", "a:STM": "a_STM", "a/d": "ad"})
y = d.Vu.to_numpy()
rho = d.pw.to_numpy() / 100                       # decimal
fc, bw, dd, h, ad, fy, ag = (d[c].to_numpy(float) for c in ["fc", "bw", "d", "h", "ad", "fy", "ag"])
sq = np.sqrt(fc)
sq_cap = np.minimum(sq, 8.3)                      # ACI 318-19 22.5.3.1

# ---------------------------------------------------------------- code and published expressions (kN)
def aci_a(cap=True):
    s = sq_cap if cap else sq
    return 0.17 * s * bw * dd / 1000

def aci_c():
    lam_s = np.minimum(np.sqrt(2 / (1 + 0.004 * dd)), 1.0)
    v = 0.66 * lam_s * rho ** (1 / 3) * sq_cap * bw * dd
    return np.minimum(v, 0.42 * sq_cap * bw * dd) / 1000          # 22.5.5.1.1 upper limit

def csa24():
    dv = np.maximum(0.9 * dd, 0.72 * h)
    sze = np.where(ag < 20, 35 * dv / (15 + np.where(fc > 70, 0, ag)), dv)   # equivalent crack spacing for ag < 20 mm
    beta = np.where(fy <= 400, 230 / (1000 + sze), 520 / ((1 + fy / 320) * (1000 + sze)))
    return beta * np.minimum(sq, 8.0) * bw * dv / 1000             # sqrt(f'c) <= 8 MPa

def megahed():
    vn = 1.5 * fc ** (0.85 - 0.22 * ad) * rho ** (0.29 - ad * rho)   # MPa (Eq. 2, no web reinforcement)
    return vn * bw * h / 1000

def aci_stm():
    """Single direct strut per shear span, ACI 318-19 Chapter 23, phi = 1.
    Assumptions: bearing length Bear at load and support, plate width = b_w (beta_c = 1);
    beta_s = 0.4 (no web reinforcement), beta_n = 1.0 at the loading node (CCC), 0.8 at the support node (CCT);
    tie centroid at d, tie width w_t = 2(h - d); shear span a = a:STM; height of the top node optimized."""
    a = d.a_STM.to_numpy(float); lb = d.Bear.to_numpy(float); wt = 2 * (h - dd)
    As = rho * bw * dd
    best = np.zeros(len(d))
    for frac in np.linspace(0.02, 0.6, 117):                       # top node height as a fraction of d
        hc = frac * dd
        jd = dd - hc / 2
        th = np.arctan(jd / a)
        s_, c_ = np.sin(th), np.cos(th)
        f = 0.85 * fc
        caps = np.vstack([
            f * 1.0 * bw * hc * np.tan(th),                          # top node, horizontal face: C = V / tan
            f * 1.0 * bw * lb,                                       # top node, bearing face
            f * 1.0 * bw * (lb * s_ + hc * c_) * s_,                 # top node, strut face: F = V / sin
            f * 0.8 * bw * lb,                                       # support node, bearing face
            f * 0.8 * bw * (lb * s_ + wt * c_) * s_,                 # support node, strut face
            f * 0.4 * bw * np.minimum(lb * s_ + hc * c_, lb * s_ + wt * c_) * s_,   # strut, smaller end
            As * fy * np.tan(th),                                    # tie yield: T = V / tan
        ])
        best = np.maximum(best, caps.min(axis=0))
    return best / 1000

def metrics(y, p):
    r = p / y
    return dict(R2=1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum(), MAE=np.abs(y - p).mean(),
                RMSE=np.sqrt(((y - p) ** 2).mean()), ratio_mean=r.mean(), ratio_cov=r.std(ddof=1) / r.mean(),
                unsafe=100 * (p > y).mean(), very_conservative=100 * (p < y / 1.5).mean())

res = {"code": {}}
for name, p in [("ACI 22.5.5.1(a)", aci_a()), ("ACI 22.5.5.1(a), no sqrt(fc) limit", aci_a(cap=False)),
                ("ACI 22.5.5.1(c)", aci_c()), ("CSA A23.3-24 sectional", csa24()),
                ("ACI 318-19 strut-and-tie", aci_stm()), ("Megahed (2024a) Eq. 2", megahed())]:
    res["code"][name] = metrics(y, p)
    d[name] = p

# ---------------------------------------------------------------- fitted models: repeated grouped CV
X_ml = d[["bw", "b", "h", "d", "a_MV", "a_STM", "ad", "Bear", "pw", "fc", "ag", "fy"]].to_numpy(float)
Vc = aci_a(cap=False)
Xp = np.c_[dd / ad, fc / ad, dd * d.pw.to_numpy() / ag]
groups = d.Study_ID.to_numpy()
studies = np.unique(groups)

def fit_piml(tr, rel):
    A, t = Xp[tr], y[tr] - Vc[tr]
    if rel:
        w = 1 / y[tr]; A, t = A * w[:, None], t * w
    return np.linalg.lstsq(A, t, rcond=None)[0]

ml = {
    "Random forest": (RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1),
                      {"max_features": [0.33, 0.66, 1.0], "min_samples_leaf": [1, 3, 5]}),
    "Gradient-boosted trees": (GradientBoostingRegressor(random_state=0, subsample=0.8),
                               {"n_estimators": [200, 500, 1000], "learning_rate": [0.03, 0.1], "max_depth": [2, 3]}),
    "Neural network": (TransformedTargetRegressor(
        regressor=make_pipeline(FunctionTransformer(np.log), StandardScaler(), MLPRegressor(max_iter=5000, random_state=0)),
        func=np.log, inverse_func=np.exp),
        {"regressor__mlpregressor__hidden_layer_sizes": [(8,), (16,), (32, 16)],
         "regressor__mlpregressor__alpha": [0.1, 1.0, 10.0, 30.0, 100.0]}),
}
NREP, K = 10, 5
rng = np.random.default_rng(20261122)
preds = {m: np.zeros((NREP, len(d))) for m in ["PIML least squares", "PIML relative error", *ml]}
chosen = {m: [] for m in ml}
for r in range(NREP):
    for fold in np.array_split(rng.permutation(studies), K):
        te = np.isin(groups, fold); tr = ~te
        for rel, nm in [(False, "PIML least squares"), (True, "PIML relative error")]:
            preds[nm][r, te] = Vc[te] + Xp[te] @ fit_piml(tr, rel)
        for nm, (est, grid) in ml.items():
            gs = GridSearchCV(est, grid, cv=GroupKFold(3), scoring="neg_mean_absolute_error", n_jobs=-1)
            gs.fit(X_ml[tr], y[tr], groups=groups[tr])
            preds[nm][r, te] = gs.predict(X_ml[te])
            chosen[nm].append(gs.best_params_)
    print("repeat", r + 1, "done", flush=True)
res["cv"] = {m: {"mean": pd.DataFrame([metrics(y, P[i]) for i in range(NREP)]).mean().to_dict(),
                 "sd": pd.DataFrame([metrics(y, P[i]) for i in range(NREP)]).std().to_dict()} for m, P in preds.items()}
res["ml_params"] = {m: pd.Series([json.dumps(c, sort_keys=True) for c in v]).value_counts().to_dict() for m, v in chosen.items()}
res["grids"] = {m: {k: [list(x) if isinstance(x, tuple) else x for x in g] for k, g in grid.items()} for m, (est, grid) in ml.items()}
import sklearn; res["sklearn"] = sklearn.__version__
for m, P in preds.items():
    d[f"cv:{m}"] = P.mean(axis=0)
d.to_csv(f"{OUT}/benchmark_predictions_dev.csv", index=False)
json.dump(res, open(f"{OUT}/benchmarks_dev.json", "w"), indent=1, default=float)

pd.set_option("display.width", 200)
print(pd.DataFrame(res["code"]).T.round(3).to_string())
print(pd.DataFrame({m: v["mean"] for m, v in res["cv"].items()}).T.round(3).to_string())
print(json.dumps(res["ml_params"], indent=1))
