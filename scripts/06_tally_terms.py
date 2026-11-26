"""Tally and compare GEP feature interactions across several runs.

usage: python3 -I 06_tally_terms.py outdir  label=eqcsv=devxlsx=testxlsx [label=...]
Term normalisation, applied to each additive term of the expanded GEP sub-expression:
  exact   : the monomial as found (coefficient dropped)
  merged  : h -> d, b -> bw, shear span a (a_M_V, a_STM) -> (a/d)*d, then simplified
  family  : merged, with powers reduced to their sign (fc/a_d^2 -> fc/a_d)
Constants and single-variable terms are dropped.
"""
import sys, warnings
import numpy as np
import pandas as pd
import sympy as sp

warnings.filterwarnings("ignore")
OUT = sys.argv[1]
RUNS = [a.split("=") for a in sys.argv[2:]]

COLMAP = {"a:M/V": "a_M_V", "a:STM": "a_STM", "a/d": "a_d"}
VARS = ["bw", "b", "h", "d", "a_M_V", "a_STM", "a_d", "Bear", "pw", "fc", "ag", "fy"]
S = {v: sp.Symbol(v, positive=True) for v in VARS}
GROUP = {"h": "d", "b": "bw", "a_STM": "a_M_V"}   # same physical quantity
MERGE = {S["h"]: S["d"], S["b"]: S["bw"], S["a_M_V"]: S["a_d"] * S["d"], S["a_STM"]: S["a_d"] * S["d"]}
ORDER = ["fc", "Bear", "bw", "d", "pw", "ag", "fy", "a_d"]  # display order of variables

def _key(b):
    n = str(b)
    return (ORDER.index(n) if n in ORDER else len(ORDER), n)

def mono_label(m):
    pw = {b: e for b, e in m.as_powers_dict().items() if b.free_symbols}
    num = sorted([(b, e) for b, e in pw.items() if e > 0], key=lambda x: _key(x[0]))
    den = sorted([(b, -e) for b, e in pw.items() if e < 0], key=lambda x: _key(x[0]))
    f = lambda xs: "·".join(str(b) if e == 1 else f"{b}^{sp.nsimplify(e)}" for b, e in xs)
    n = f(num) or "1"
    return n + ("/" + (f(den) if len(den) == 1 else f"({f(den)})") if den else "")

def family(m):
    pw = {b: e for b, e in m.as_powers_dict().items() if b.free_symbols}
    return sp.Mul(*[b ** (1 if e > 0 else -1) for b, e in pw.items()])

def clean(m):
    """Factor a term; a factor (x + const) is treated as x, a sum of several variables is kept as one label."""
    m = sp.factor(sp.cancel(m))
    _, m = m.as_coeff_Mul()
    out, shifted = sp.Integer(1), False
    for b, e in m.as_powers_dict().items():
        if b.is_Add:
            fs = b.free_symbols
            if len(fs) == 1:
                b, shifted = next(iter(fs)), True
            else:
                b = sp.Symbol("(" + sp.sstr(b).replace("**", "^").replace(" ", "") + ")", positive=True)
        out *= b ** e
    return out, shifted

def n_groups(m):
    names = set()
    for x in m.free_symbols:
        n = str(x)
        names.add(GROUP.get(n, n) if n in S else n)
    return len(names)

def terms(expr):
    out = []
    for t in sp.Add.make_args(sp.expand(sp.sympify(expr, locals=S))):
        c, m = t.as_coeff_Mul()
        if not m.free_symbols:
            continue
        m, shifted = clean(m)
        ng = n_groups(m)
        sub = {k: v for k, v in MERGE.items()}
        mm = sp.powsimp(sp.expand(m.subs(sub)))
        for t2 in sp.Add.make_args(mm):
            c2, m2 = t2.as_coeff_Mul()
            if not m2.free_symbols:
                continue
            m2, _ = clean(m2)
            nv = min(len(m2.free_symbols), ng)
            out.append(dict(sign=int(np.sign(float(c * c2))) if (c * c2).is_real else 0, shifted=shifted,
                            exact=sp.sstr(m).replace("**", "^"), exact_nv=ng,
                            merged=mono_label(m2), merged_nv=nv,
                            family=mono_label(family(m2))))
    return out

def load(p):
    return pd.read_excel(p).rename(columns=COLMAP)

def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()

phys = "0.17*sqrt(fc)*bw*d/1000"
allocc, allperf = [], []
for label, eqp, devp, testp in RUNS:
    e, dev, test = pd.read_csv(eqp), load(devp), load(testp)
    for _, r in e.iterrows():
        for t in terms(r.gep_term):
            allocc.append(dict(run=label, seed=r.seed, ptrain=r.ptrain, accepted=r.accepted, **t))
        f = sp.lambdify([S[v] for v in VARS], sp.sympify(r.final_equation, locals=S), "numpy")
        with np.errstate(all="ignore"):
            pt = np.asarray(f(*[test[v].to_numpy(float) for v in VARS]), float) * np.ones(len(test))
        allperf.append(dict(run=label, seed=r.seed, ptrain=r.ptrain, accepted=r.accepted,
                            train_r2=r.train_r2, val_r2=r.val_r2, trainval_r2=r.trainval_r2,
                            test_r2=getattr(r,"ext_test_r2",np.nan), test_mae=getattr(r,"ext_test_mae",np.nan), test_r2_check=r2(test.Vu.to_numpy(), pt),
                            n_train_studies=r.n_train_studies, gep_term=r.gep_term))
    ph = r2(test.Vu.to_numpy(), sp.lambdify([S[v] for v in VARS], sp.sympify(phys, locals=S))(*[test[v].to_numpy(float) for v in VARS]))
    print(f"{label}: physics-only test R2 = {ph:.3f} (n_test={len(test)})")

O = pd.DataFrame(allocc)
P = pd.DataFrame(allperf)
print("max |logged test R2 - recomputed| =", (P.test_r2 - P.test_r2_check).abs().max())
O.to_csv(f"{OUT}/term_occurrences.csv", index=False)
P.to_csv(f"{OUT}/performance_per_run.csv", index=False)

labels = [r[0] for r in RUNS]
LEVELS = sorted(P.ptrain.unique())

def tally(level, subset):
    nv = "exact_nv" if level == "exact" else "merged_nv"
    o = O[O[nv] >= 2]
    if subset == "ge10":
        o, p = o[o.ptrain >= 0.1 - 1e-9], P[P.ptrain >= 0.1 - 1e-9]
    elif subset == "accepted":
        o, p = o[o.accepted], P[P.accepted]
    else:
        p = P
    cols = {}
    for lab in labels:
        n = len(p[p.run == lab])
        c = o[o.run == lab].drop_duplicates(["seed", "ptrain", level]).groupby(level).size()
        cols[(lab, "n")] = c
        cols[(lab, "%")] = 100 * c / n
    t = pd.DataFrame(cols).fillna(0)
    t[("all runs", "n")] = sum(t[(l, "n")] for l in labels)
    t[("all runs", "%")] = 100 * t[("all runs", "n")] / len(p)
    t[("all runs", "runs present")] = sum((t[(l, "n")] > 0).astype(int) for l in labels)
    return t.sort_values(("all runs", "n"), ascending=False), {l: len(p[p.run == l]) for l in labels}

def by_level(level, lab):
    nv = "exact_nv" if level == "exact" else "merged_nv"
    o = O[(O[nv] >= 2) & (O.run == lab)].drop_duplicates(["seed", "ptrain", level])
    return o.pivot_table(index=level, columns="ptrain", values="seed", aggfunc="count", fill_value=0)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
with pd.ExcelWriter(f"{OUT}/gep_term_tally.xlsx") as xw:
    for level in ("merged", "family", "exact"):
        for subset in ("all", "ge10", "accepted"):
            t, ns = tally(level, subset)
            t.columns = [f"{a} {b}" for a, b in t.columns]
            t.to_excel(xw, sheet_name=f"{level}_{subset}")
            if level != "exact":
                print(f"\n=== {level} terms, {subset} — solutions per run: {ns} ===")
                print(t.head(14).round(1).to_string())
    for lab in labels:
        by_level("merged", lab).to_excel(xw, sheet_name=f"bylevel_{lab}"[:31])
    rows = []
    for lab in labels:
        for lv in LEVELS:
            d = P[(P.run == lab) & (P.ptrain == lv)]
            rows.append(dict(run=lab, ptrain=lv, n=len(d), n_accepted=int(d.accepted.sum()),
                             train_r2_median=d.train_r2.median(), val_r2_median=d.val_r2.median(), val_r2_mean=d.val_r2.mean(),
                             test_r2_median=d.test_r2.median(), test_r2_q25=d.test_r2.quantile(.25), test_r2_q75=d.test_r2.quantile(.75),
                             test_r2_mean=d.test_r2.mean(), test_mae_median=d.test_mae.median(),
                             test_r2_median_accepted=d[d.accepted].test_r2.median()))
    R = pd.DataFrame(rows)
    R.to_excel(xw, sheet_name="r2_by_level", index=False)
    print("\n=== R2 by level ===")
    print(R.round(3).to_string(index=False))
    for lab in labels:
        print(f"\n=== merged by level: {lab} ===")
        print(by_level("merged", lab).head(8).to_string())
