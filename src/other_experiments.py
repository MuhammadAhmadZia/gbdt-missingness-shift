"""The other experiments of the paper.

own        datasets' own missingness, 20 seeds (Table 9, Fig. 6)
units      ICU unit held out, 10 seeds (Table 10, Fig. 6)
learners   dose response with XGBoost and scikit-learn histogram boosting, 5 seeds (Table S1)
settings   number of induced features, induced rate and tree size, 5 seeds (Table S2)
training   training-time variants that equalise or unite the masks, 5 seeds (Table S3)
time       serving time on one thread, 3 fits (Table 11); run it alone on a quiet machine

usage: python src/other_experiments.py <experiment> <processes> <output folder>"""
import os, sys, time
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
from multiprocessing import Pool
import numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dose_response import load, icu, ece, P

DS = ("NHANES I", "ICU", "Diabetes")

def learner(kind, name, seed, leaves):
    if name == "LightGBM":
        return (lgb.LGBMClassifier if kind == "c" else lgb.LGBMRegressor)(random_state=seed, **{**P, "num_leaves": leaves})
    if name == "XGBoost":
        return (xgb.XGBClassifier if kind == "c" else xgb.XGBRegressor)(n_estimators=300, learning_rate=.05, max_leaves=leaves, max_depth=0, grow_policy="lossguide",
                                                                      tree_method="hist", subsample=.8, colsample_bytree=.8, random_state=seed, n_jobs=1)
    return (HistGradientBoostingClassifier if kind == "c" else HistGradientBoostingRegressor)(max_iter=300, learning_rate=.05, max_leaf_nodes=leaves, min_samples_leaf=20,
                                                                                           early_stopping=False, random_state=seed)

def fit(T, y, seed, names, name="LightGBM", leaves=15):
    """Fit the named handling methods and return {method: function from raw rows to predicted risk}."""
    rng = np.random.default_rng(900 + seed); out = {}
    def clf(X, t): m = learner("c", name, seed, leaves).fit(X, t); return lambda Z: m.predict_proba(Z)[:, 1]
    copy = T.copy(); copy[rng.random(T.shape) < .2] = np.nan; S = np.vstack([T, copy]); sub = rng.permutation(len(T))[:4000]
    if "Native" in names: out["Native"] = clf(T, y)
    if "Native + masking" in names: out["Native + masking"] = clf(S, np.r_[y, y])
    med = np.nanmedian(T, axis=0); med = np.where(np.isnan(med), 0, med); mf = lambda D: np.where(np.isnan(D), med, D)
    if "Median" in names: a = clf(mf(T), y); out["Median"] = lambda D: a(mf(D))
    if "Median + indicator" in names: ind = lambda D: np.hstack([mf(D), np.isnan(D)]); b = clf(ind(T), y); out["Median + indicator"] = lambda D: b(ind(D))
    sc = StandardScaler().fit(T); Z = sc.transform
    if "Single-pass" in names:
        n = np.isnan(T).mean(0); base = np.where(n <= .01)[0]; reg = {}; fil = lambda D: np.nan_to_num(Z(D)); F = fil(T); ZT = Z(T)
        for j in range(T.shape[1]):
            k = [q for q in base if q != j]; ok = ~np.isnan(T[:, j]); reg[j] = (k, Ridge(alpha=1.0).fit(F[ok][:, k], ZT[ok, j]))
        W = np.zeros((T.shape[1], T.shape[1])); c = np.zeros(T.shape[1])
        for j, (k, m) in reg.items(): W[k, j] = m.coef_; c[j] = m.intercept_
        def sp(D): G = fil(D); return np.where(np.isnan(D), G @ W + c, G)
        g1 = clf(sp(T), y); out["Single-pass"] = lambda D: g1(sp(D))
    if {"Iterative", "Distilled native", "Distilled, no masked copy"} & set(names):
        it = IterativeImputer(estimator=Ridge(alpha=1.0), max_iter=5, tol=0, random_state=seed, keep_empty_features=True).fit(Z(T)[sub]); imp = lambda D: it.transform(Z(D))
        g = clf(imp(T), y); out["Iterative"] = lambda D: g(imp(D))
        for key, X in (("Distilled native", S), ("Distilled, no masked copy", T)):
            if key in names:
                t = np.clip(g(imp(X)), 1e-6, 1 - 1e-6); st = learner("r", name, seed, leaves).fit(X, np.log(t / (1 - t)))
                out[key] = lambda D, st=st: 1 / (1 + np.exp(-st.predict(D)))
    return out

def score(models, serve, y, **tag):
    rows = []
    for m, f in models.items():
        for c, D in serve.items():
            p = f(D); rows.append(dict(tag, method=m, condition=c, brier=1000 * np.mean((p - y) ** 2), auroc=roc_auc_score(y, p), citl=p.mean() - y.mean(), ece=ece(p, y)))
    return rows

def split(X, y, seed):
    A, B, ya, yb = train_test_split(X, y, test_size=.3, stratify=y, random_state=seed)
    lo, hi = np.nanquantile(A, .001, axis=0), np.nanquantile(A, .999, axis=0); return np.clip(A, lo, hi), np.clip(B, lo, hi), ya, yb, lo, hi

def top(A, y, cols, skip, k):
    s = {}
    for j, c in enumerate(cols):
        o = ~np.isnan(A[:, j])
        if c in skip or o.mean() < .9 or len(np.unique(A[o, j])) < 2: continue
        s[j] = abs(roc_auc_score(y[o], A[o, j]) - .5)
    return sorted(s, key=s.get)[::-1][:k]

def induced(ds, seed, ratio, k=4, rate=.4):
    X, y, skip = load(ds); A, B, ya, yb, _, _ = split(X.values, y, seed); J = top(A, ya, list(X.columns), skip, k); rng = np.random.default_rng(500 + seed)
    ua, ub = rng.random((len(A), k)), rng.random((len(B), k)); pi = ya.mean(); q0 = rate / (1 - pi + pi * ratio); q1 = ratio * q0
    def hide(M, u, p): M = M.copy(); S = M[:, J]; S[u < p] = np.nan; M[:, J] = S; return M
    pr = lambda t: np.where(t[:, None] == 1, q1, q0) * np.ones((1, k))
    return hide(A, ua, pr(ya)), ya, yb, {"matched": hide(B, ub, pr(yb)), "removed": hide(B, ub, np.full(ub.shape, rate)), "observed": B}, rng

def own(ds, seed):
    X, y, _ = load(ds); A, B, ya, yb, _, _ = split(X.values, y, seed); rng = np.random.default_rng(700 + seed); gaps = np.isnan(X.values).mean(0) >= .01; u = rng.random(B.shape)
    d = [abs((~np.isnan(A[ya == 1, j])).mean() - (~np.isnan(A[ya == 0, j])).mean()) for j in range(A.shape[1])]
    more, new, off = B.copy(), B.copy(), B.copy(); more[(u < .3) & gaps] = np.nan; new[(u < .3) & ~gaps] = np.nan; off[:, np.argsort(d)[-3:]] = np.nan
    names = ["Native", "Median", "Median + indicator", "Single-pass", "Iterative", "Native + masking", "Distilled native"] + (["Distilled, no masked copy"] if seed < 5 else [])
    return score(fit(A, ya, seed, names), {"as collected": B, "more gaps": more, "new gaps": new, "panel off": off}, yb, dataset=ds, seed=seed)

def units(unit, seed):
    X, y, U = icu(units=True); s = U != unit; A, B, ya, yb, lo, hi = split(X.values[s], y[s], seed); H = np.clip(X.values[~s], lo, hi)
    m = fit(A, ya, seed, ["Native", "Median", "Iterative", "Native + masking", "Distilled native"]); name = {1: "Coronary care", 2: "Cardiac surgery recovery", 3: "Medical", 4: "Surgical"}[unit]
    t = dict(unit=name, stays=int((~s).sum()), death_rate=y[~s].mean(), seed=seed); return score(m, {"source units": B}, yb, **t) + score(m, {"held-out unit": H}, y[~s], **t)

def learners(ds, name, ratio, seed):
    T, ya, yb, serve, _ = induced(ds, seed, ratio); return score(fit(T, ya, seed, ["Native", "Iterative", "Distilled native"], name), serve, yb, dataset=ds, learner=name, ratio=ratio, seed=seed)

SET = {"2 induced features": (2, .4, 15), "8 induced features": (8, .4, 15), "induced rate 0.2": (4, .2, 15), "induced rate 0.6": (4, .6, 15), "7 leaves": (4, .4, 7), "63 leaves": (4, .4, 63)}
def settings(ds, name, seed):
    k, rate, leaves = SET[name]; T, ya, yb, serve, _ = induced(ds, seed, .5, k, rate)
    return score(fit(T, ya, seed, ["Native", "Iterative", "Distilled native"], leaves=leaves), serve, yb, dataset=ds, setting=name, seed=seed)

def training(ds, ratio, seed):
    T, ya, yb, serve, rng = induced(ds, seed, ratio); O = ~np.isnan(T); E = T.copy(); u = rng.random(len(T))
    for j in range(T.shape[1]):
        o1, o0 = O[ya == 1, j].mean(), O[ya == 0, j].mean(); m = min(o1, o0); p = np.where(ya == 1, 1 - m / o1 if o1 else 0, 1 - m / o0 if o0 else 0); E[u < p, j] = np.nan
    i1, i0 = np.where(ya == 1)[0], np.where(ya == 0)[0]; other = np.where(ya == 1, rng.choice(i0, len(T)), rng.choice(i1, len(T))); V = T.copy(); V[~O[other]] = np.nan
    m = fit(T, ya, seed, ["Native", "Iterative", "Distilled native"]); m["Equalised masks"] = fit(E, ya, seed, ["Native"])["Native"]; m["Mask unions"] = fit(V, ya, seed, ["Native"])["Native"]
    return score(m, serve, yb, dataset=ds, ratio=ratio, seed=seed)

def timing(ds, seed):
    X, y, _ = load(ds); A, B, ya, _, _, _ = split(X.values, y, seed); rows = []
    for m, f in fit(A, ya, seed, ["Native", "Native + masking", "Distilled native", "Single-pass", "Median", "Median + indicator", "Iterative"]).items():
        for i in range(20): f(B[i:i + 1])
        t = []
        for _ in range(3):
            for i in range(300): q = B[i:i + 1]; a = time.perf_counter(); f(q); t.append(time.perf_counter() - a)
        b = []
        for _ in range(7): a = time.perf_counter(); f(B[:1024]); b.append(time.perf_counter() - a)
        rows.append(dict(dataset=ds, seed=seed, method=m, one_row_ms=1e3 * np.median(t), one_row_p99_ms=1e3 * np.percentile(t, 99), batch_us_per_row=1e6 * np.median(b) / 1024))
    return rows

JOBS = {"own": (own, [(d, s) for s in range(20) for d in DS]), "units": (units, [(u, s) for s in range(10) for u in (1, 2, 3, 4)]),
        "learners": (learners, [(d, n, r, s) for s in range(5) for d in DS for n in ("XGBoost", "scikit-learn") for r in (1, .6, .3)]),
        "settings": (settings, [(d, n, s) for s in range(5) for d in DS for n in SET]), "training": (training, [(d, r, s) for s in range(5) for d in DS for r in (1, .6, .3)]),
        "time": (timing, [(d, s) for s in range(3) for d in DS])}
FILE = {"own": "own_missingness", "units": "unit_held_out", "learners": "other_learners", "settings": "sensitivity", "training": "training_variants", "time": "serving_time"}
def call(a): return JOBS[a[0]][0](*a[1])

if __name__ == "__main__":
    ex, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; os.makedirs(out, exist_ok=True); rows = []; jobs = [(ex, a) for a in JOBS[ex][1]]
    if n == 1: res = map(call, jobs)
    else: pool = Pool(n); res = pool.imap_unordered(call, jobs)
    for k, x in enumerate(res, 1): rows += x; print(ex, k, "of", len(jobs), flush=True)
    R = pd.DataFrame(rows); keys = [c for c in R.columns if c in ("dataset", "unit", "learner", "setting", "ratio", "seed")]
    R.sort_values(keys, kind="stable").round(6).to_csv(f"{out}/{FILE[ex]}.csv", index=False)
