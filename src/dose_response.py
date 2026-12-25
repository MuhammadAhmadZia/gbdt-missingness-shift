"""Induced missingness: dose response, value-linked family, calibration and alarms (Tables 5 to 8, Figs. 1, 3, 4, 5 and 7).

Follows Sections 3.2 to 3.8 of the paper. The three datasets are downloaded on first use into the folder
named by the environment variable DATA_CACHE (default: data_cache). One csv file is written per dataset and seed.
usage: python src/dose_response.py <worker> <workers> <seeds> <output folder>
e.g.   python src/dose_response.py 0 1 10 parts/dose"""
import os, sys, urllib.request, warnings
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import numpy as np, pandas as pd, lightgbm as lgb
warnings.filterwarnings("ignore")
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.optimize import brentq

CACHE = os.environ.get("DATA_CACHE", "data_cache")
SHAP = "https://raw.githubusercontent.com/shap/shap/master/data/"
PHYS = "https://physionet.org/files/challenge-2012/1.0.0/"

def fetch(url, name):
    os.makedirs(CACHE, exist_ok=True); p = os.path.join(CACHE, name)
    if not os.path.exists(p): urllib.request.urlretrieve(url, p)
    return p

RATIOS = [1, .9, .8, .7, .6, .5, .4, .3]; SLOPES = [1, 2, 4]; R = .4

def load(ds):
    if ds == "NHANES I":
        X = pd.read_csv(fetch(SHAP + "NHANESI_X.csv", "NHANESI_X.csv"), index_col=0)
        y = (pd.read_csv(fetch(SHAP + "NHANESI_y.csv", "NHANESI_y.csv"), index_col=0)["y"] > 0).astype(int).values
        X = X.drop(columns=[c for c in X.columns if "_is" in c and c != "sex_isFemale"])
        return X.astype(float).reset_index(drop=True), y, {"age", "sex_isFemale"}
    if ds == "ICU":
        X, y = icu(); return X, y, {"Age", "Gender"}
    D = pd.read_csv(fetch("https://archive.ics.uci.edu/static/public/296/data.csv", "uci296.csv"), low_memory=False, keep_default_na=False, na_values=["NaN", "?", ""])
    D = D.sort_values("encounter_id").drop_duplicates("patient_nbr")
    D = D[~D.discharge_disposition_id.isin([11, 13, 14, 19, 20, 21])]
    y = (D.readmitted == "<30").astype(int).values
    D["admission_type_id"] = D.admission_type_id.where(~D.admission_type_id.isin([5, 6, 8]))
    for c in ("max_glu_serum", "A1Cresult"): D[c] = D[c].map({"Norm": 0, ">7": 1, ">200": 1, ">8": 2, ">300": 2})
    for c in ("insulin", "metformin"): D[c] = D[c].map({"No": 0, "Down": 1, "Steady": 2, "Up": 3})
    for c in ("age", "weight"): D[c] = D[c].astype("string").str.extract(r"(\d+)")[0].astype(float)
    for c in ("race", "gender", "payer_code", "medical_specialty", "change", "diabetesMed"):
        k = D[c].astype("category").cat.codes.astype(float); D[c] = k.where(k >= 0)
    F = ["race", "gender", "age", "weight", "admission_type_id", "time_in_hospital", "payer_code", "medical_specialty",
         "num_lab_procedures", "num_procedures", "num_medications", "number_outpatient", "number_emergency",
         "number_inpatient", "number_diagnoses", "max_glu_serum", "A1Cresult", "metformin", "insulin", "change", "diabetesMed"]
    i, _ = train_test_split(np.arange(len(D)), train_size=15000, stratify=y, random_state=0)
    return D[F].astype(float).iloc[i].reset_index(drop=True), y[i], {"age", "gender"}

def icu(units=False):
    import io, tarfile
    p = CACHE + "/icu_table_v2.csv"
    if not os.path.exists(p):
        rows, outs = [], []
        for s in "abc":
            outs.append(pd.read_csv(fetch(PHYS + f"Outcomes-{s}.txt", f"Outcomes-{s}.txt")))
            with tarfile.open(fetch(PHYS + f"set-{s}.tar.gz", f"set-{s}.tar.gz")) as t:
                for m in t:
                    if m.isfile() and m.name.endswith(".txt"):
                        d = pd.read_csv(io.BytesIO(t.extractfile(m).read()))
                        r = d[d.Value >= 0].groupby("Parameter").Value.mean().to_dict()
                        r["RecordID"] = int(d[d.Parameter == "RecordID"].Value.iloc[0]); rows.append(r)
        X = pd.DataFrame(rows).set_index("RecordID")
        X["y"] = pd.concat(outs).set_index("RecordID")["In-hospital_death"].loc[X.index].astype(int)
        X["MechVent"] = X["MechVent"].fillna(0); X.reset_index(drop=True).to_csv(p, index=False)
    X = pd.read_csv(p); y = X.pop("y").values
    unit = X.pop("ICUType").values.astype(int); X = X.astype(float)
    return (X, y, unit) if units else (X, y)

P = dict(n_estimators=300, learning_rate=.05, num_leaves=15, min_child_samples=20, subsample=.8, subsample_freq=1,
         colsample_bytree=.8, verbose=-1, n_jobs=1)
def clf(X, y, s):
    m = lgb.LGBMClassifier(random_state=s, **P).fit(X, y); return lambda Z: m.predict_proba(Z)[:, 1]
def ece(p, y):
    i = np.array_split(np.argsort(p, kind="stable"), 10); return sum(len(k) * abs(p[k].mean() - y[k].mean()) for k in i) / len(y)

def pick(A, y, cols, skip):
    s = {}
    for j, c in enumerate(cols):
        o = ~np.isnan(A[:, j])
        if c in skip or o.mean() < .9 or len(np.unique(A[o, j])) < 2: continue
        s[j] = abs(roc_auc_score(y[o], A[o, j]) - .5)
    return sorted(s, key=s.get)[::-1][:4]

def main(w, W, seeds, out):
    os.makedirs(out, exist_ok=True)
    unit = 0
    for ds in ("NHANES I", "ICU", "Diabetes"):
        X, y, skip = load(ds); cols = list(X.columns)
        if w == 0: print(ds, X.shape, round(y.mean(), 3), round(X.isna().values.mean(), 3), int((X.isna().mean() > .01).sum()), flush=True)
        for seed in range(seeds):
            unit += 1
            if unit % W != w: continue
            rows = []
            A, B, ya, yb = train_test_split(X.values, y, test_size=.3, stratify=y, random_state=seed)
            lo, hi = np.nanquantile(A, .001, axis=0), np.nanquantile(A, .999, axis=0)
            A, B = np.clip(A, lo, hi), np.clip(B, lo, hi)
            J = pick(A, ya, cols, skip)
            rng = np.random.default_rng(500 + seed)
            ua, ub, uf, uaud = rng.random((len(A), 4)), rng.random((len(B), 4)), rng.random(A.shape), rng.random(len(B))
            sub = rng.permutation(len(A))[:4000]; pi = ya.mean()
            sgn = [1 if roc_auc_score(ya[~np.isnan(A[:, j])], A[~np.isnan(A[:, j]), j]) > .5 else -1 for j in J]
            za = np.stack([g * (A[:, j] - np.nanmean(A[:, j])) / np.nanstd(A[:, j]) for g, j in zip(sgn, J)], 1)
            zb = np.stack([g * (B[:, j] - np.nanmean(A[:, j])) / np.nanstd(A[:, j]) for g, j in zip(sgn, J)], 1)
            za, zb = np.nan_to_num(za), np.nan_to_num(zb)
            for kind, v in [("own", 0)] + [("ratio", r) for r in RATIOS] + [("slope", s) for s in SLOPES]:
                def hide(M, u, p):
                    M = M.copy(); S = M[:, J]; S[u < p] = np.nan; M[:, J] = S; return M
                if kind == "own": T = A; serve = {"matched": B}
                else:
                    if kind == "ratio":
                        q0 = R / (1 - pi + pi * v); q1 = v * q0
                        pr = lambda yy, a, b: np.where(yy[:, None] == 1, a, b) * np.ones((1, 4))
                        pa, pb, rev = pr(ya, q1, q0), pr(yb, q1, q0), pr(yb, q0, q1)
                    else:
                        f = lambda z, a: 1 / (1 + np.exp(-(a - v * z)))
                        aa = np.array([brentq(lambda a: f(za[:, k], a).mean() - R, -60, 60) for k in range(4)])
                        ar = np.array([brentq(lambda a: f(-za[:, k], a).mean() - R, -60, 60) for k in range(4)])
                        pa, pb, rev = f(za, aa), f(zb, aa), f(-zb, ar)
                    T = hide(A, ua, pa)
                    serve = {"matched": hide(B, ub, pb), "removed": hide(B, ub, np.full(ub.shape, R)), "observed": B, "reversed": hide(B, ub, rev)}
                H = serve["matched"]; O = ~np.isnan(H)          # audit copies of the held-out rows
                E, Th = H.copy(), H.copy()
                for j in range(H.shape[1]):
                    o1, o0 = O[yb == 1, j].mean(), O[yb == 0, j].mean(); m = min(o1, o0)
                    p = np.where(yb == 1, 1 - m / o1 if o1 else 0, 1 - m / o0 if o0 else 0)
                    E[uaud < p, j] = np.nan
                    Th[uaud < (O[:, j] * p).sum() / max(O[:, j].sum(), 1), j] = np.nan
                serve.update(equalised=E, thinned=Th)
                sc = StandardScaler().fit(T); Z = lambda M: sc.transform(M)
                it = IterativeImputer(estimator=Ridge(alpha=1.0), max_iter=5, tol=0, random_state=seed).fit(Z(T)[sub])
                imp = lambda M: it.transform(Z(M))
                med = np.nanmedian(T, axis=0); mf = lambda M: np.where(np.isnan(M), med, M)
                g = clf(imp(T), ya, seed); C = T.copy(); C[uf < .2] = np.nan; S = np.vstack([T, C])
                t = np.clip(g(imp(S)), 1e-6, 1 - 1e-6)
                st = lgb.LGBMRegressor(random_state=seed, **P).fit(S, np.log(t / (1 - t)))
                nat = clf(T, ya, seed); mm = clf(mf(T), ya, seed)
                M = {"Native": nat, "Iterative": lambda D: g(imp(D)), "Median": lambda D: mm(mf(D)),
                     "Distilled native": lambda D: 1 / (1 + np.exp(-st.predict(D)))}
                if kind == "ratio" and v == .5:
                    M["Native + masking"] = clf(S, np.r_[ya, ya], seed)
                    ind = lambda D: np.hstack([mf(D), np.isnan(D)]); mi = clf(ind(T), ya, seed); M["Median + indicator"] = lambda D: mi(ind(D))
                    n = np.isnan(T).mean(0); base = np.where(n <= .01)[0]; need = [j for j in range(T.shape[1]) if n[j] > 0]
                    fil = lambda D: np.nan_to_num(Z(D)); reg = {}
                    for j in need:
                        b = [k for k in base if k != j]; o = ~np.isnan(T[:, j]); reg[j] = (b, Ridge(alpha=1.0).fit(fil(T)[o][:, b], Z(T)[o, j]))
                    def sp(D):
                        F0 = fil(D); G = F0.copy()
                        for j, (b, r_) in reg.items():
                            q = np.isnan(D[:, j]); 
                            if q.any(): G[q, j] = r_.predict(F0[q][:, b])
                        return G
                    ms = clf(sp(T), ya, seed); M["Single-pass"] = lambda D: ms(sp(D))
                fl = np.isnan(T).astype(float); keep = fl.std(0) > 0
                pat = LogisticRegression(max_iter=500).fit(fl[:, keep], ya)
                pi_auc = roc_auc_score(yb, pat.predict_proba(np.isnan(H)[:, keep].astype(float))[:, 1])
                for name, f_ in M.items():
                    for cond, D in serve.items():
                        p = f_(D)
                        rows.append(dict(dataset=ds, seed=seed, kind=kind, value=v, method=name, condition=cond, brier=1000 * np.mean((p - yb) ** 2),
                                         auroc=roc_auc_score(yb, p), citl=p.mean() - yb.mean(), ece=ece(p, yb), pattern=pi_auc,
                                         features="|".join(cols[j] for j in J)))
            pd.DataFrame(rows).to_csv(f"{out}/part_{ds[:3]}_{seed:02d}.csv", index=False)
            print(ds, seed, flush=True)

if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
