"""New gaps in features that were complete in training: LightGBM, XGBoost and scikit-learn.

Follows Sections 3.2 to 3.5 of the paper: 70/30 stratified split, winsorising at the
0.1% and 99.9% training quantiles, 300 trees, learning rate 0.05, 15 leaves, and at
serving 30% of cells removed in the features that are complete in training.
Two methods per learner: native, and native + masking (one extra training copy with
every cell hidden with probability 0.2).

A feature counts as complete when less than 1% of its values are missing in the full
data. On NHANES I that includes pulse pressure (4 gaps in 14,264 rows) and on the ICU
data sex (12 gaps in 12,000 rows).

Outputs: new_gaps_other_learners.csv (one row per seed, learner, method, condition),
new_gaps_summary.csv, zero_coding_check.csv
usage: python src/new_gaps_other_learners.py [seeds, default 20] [output folder]   (Table S4)
"""
import io, os, sys, tarfile, urllib.request, warnings
import numpy as np, pandas as pd
import lightgbm as lgb, xgboost as xgb
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
CACHE = os.environ.get("DATA_CACHE", "data_cache")
OUT = sys.argv[2] if len(sys.argv) > 2 else "."
os.makedirs(CACHE, exist_ok=True)


def fetch(url, name):
    path = os.path.join(CACHE, name)
    if not os.path.exists(path):
        urllib.request.urlretrieve(url, path)
    return path


def nhanes():
    base = "https://raw.githubusercontent.com/shap/shap/master/data/"
    X = pd.read_csv(fetch(base + "NHANESI_X.csv", "NHANESI_X.csv"), index_col=0)
    y = pd.read_csv(fetch(base + "NHANESI_y.csv", "NHANESI_y.csv"), index_col=0)["y"]
    flags = [c for c in X.columns if "_is" in c and c != "sex_isFemale"]
    return X.drop(columns=flags).astype(float).reset_index(drop=True), (y > 0).astype(int).values


def icu():
    base, rows, outs = "https://physionet.org/files/challenge-2012/1.0.0/", [], []
    for s in "abc":
        outs.append(pd.read_csv(fetch(base + f"Outcomes-{s}.txt", f"Outcomes-{s}.txt")))
        with tarfile.open(fetch(base + f"set-{s}.tar.gz", f"set-{s}.tar.gz")) as t:
            for m in t:
                if m.isfile() and m.name.endswith(".txt"):
                    d = pd.read_csv(io.BytesIO(t.extractfile(m).read()))
                    r = d[d.Value >= 0].groupby("Parameter").Value.mean().to_dict()
                    r["RecordID"] = int(d[d.Parameter == "RecordID"].Value.iloc[0])
                    rows.append(r)
    X = pd.DataFrame(rows).set_index("RecordID")
    y = pd.concat(outs).set_index("RecordID")["In-hospital_death"].loc[X.index].astype(int).values
    X["MechVent"] = X["MechVent"].fillna(0)
    return X.drop(columns="ICUType").astype(float).reset_index(drop=True), y


def make(name, seed):
    if name == "LightGBM":
        return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                  random_state=seed, verbose=-1, n_jobs=2)
    if name == "XGBoost":
        return xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_leaves=15, max_depth=0,
                                 grow_policy="lossguide", tree_method="hist", subsample=0.8,
                                 colsample_bytree=0.8, random_state=seed, n_jobs=2)
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=20, early_stopping=False, random_state=seed)


def main():
    out, zero = [], []
    for ds, (X, y) in {"NHANES I": nhanes(), "ICU": icu()}.items():
        complete = [j for j in range(X.shape[1]) if X.iloc[:, j].isna().mean() < 0.01]
        print(ds, X.shape, f"rate {y.mean():.3f} missing {X.isna().values.mean():.3f}",
              "complete:", [X.columns[j] for j in complete], flush=True)
        for seed in range(SEEDS):
            rng = np.random.default_rng(1000 + seed)
            A, B, ya, yb = train_test_split(X.values, y, test_size=0.3, stratify=y, random_state=seed)
            lo, hi = np.nanquantile(A, 0.001, axis=0), np.nanquantile(A, 0.999, axis=0)
            A, B = np.clip(A, lo, hi), np.clip(B, lo, hi)
            G = B.copy()
            cut = rng.random((len(B), len(complete))) < 0.3
            for k, j in enumerate(complete):
                G[cut[:, k], j] = np.nan
            M = A.copy(); M[rng.random(A.shape) < 0.2] = np.nan
            for learner in ("LightGBM", "XGBoost", "scikit-learn"):
                for method, (Xt, yt) in {"native": (A, ya), "native + masking": (np.vstack([A, M]), np.r_[ya, ya])}.items():
                    m = make(learner, seed).fit(Xt, yt)
                    for cond, T in (("as collected", B), ("new gaps", G)):
                        p = m.predict_proba(T)[:, 1]
                        out.append(dict(dataset=ds, seed=seed, learner=learner, method=method, condition=cond,
                                        brier=1000 * np.mean((p - yb) ** 2), auroc=roc_auc_score(yb, p)))
                    if method == "native" and ds == "NHANES I":
                        j = X.columns.get_loc("age")
                        def put(v):
                            T = B.copy(); T[:, j] = v; return m.predict_proba(T)[:, 1]
                        pn = put(np.nan)
                        zero.append(dict(seed=seed, learner=learner, mean_intact=m.predict_proba(B)[:, 1].mean(),
                                         mean_age_missing=pn.mean(),
                                         maxdiff_vs_zero=np.abs(pn - put(0.0)).max(),
                                         maxdiff_vs_above_max=np.abs(pn - put(hi[j] + 1)).max()))
    R = pd.DataFrame(out); R.to_csv(os.path.join(OUT, "new_gaps_other_learners.csv"), index=False)
    Z = pd.DataFrame(zero); Z.to_csv(os.path.join(OUT, "zero_coding_check.csv"), index=False)
    print(Z.groupby("learner").agg({"mean_intact": "mean", "mean_age_missing": "mean",
                                    "maxdiff_vs_zero": "max", "maxdiff_vs_above_max": "max"}).round(4).to_string())
    S = []
    ci = lambda d: stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    for (ds, l), g in R.groupby(["dataset", "learner"], sort=False):
        w = g.pivot(index="seed", columns=["method", "condition"], values="brier")
        a = g.pivot(index="seed", columns=["method", "condition"], values="auroc")
        loss = w["native", "new gaps"] - w["native", "as collected"]
        mask = w["native + masking", "new gaps"] - w["native", "new gaps"]
        S.append(dict(dataset=ds, learner=l, native=w["native", "as collected"].mean(),
                      native_new_gaps=w["native", "new gaps"].mean(), loss=loss.mean(), loss_ci=ci(loss),
                      auroc=a["native", "as collected"].mean(), auroc_new_gaps=a["native", "new gaps"].mean(),
                      masking_minus_native=mask.mean(), masking_ci=ci(mask)))
    S = pd.DataFrame(S); S.to_csv(os.path.join(OUT, "new_gaps_summary.csv"), index=False)
    print(S.round(3).to_string())


if __name__ == "__main__":
    main()
