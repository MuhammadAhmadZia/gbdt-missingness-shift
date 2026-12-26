"""
mshift_lib.py
Shared code for the study of native missing-value handling in boosted trees
under missingness shift: data loaders, missingness mechanisms, handling
methods, metrics and timing. No experiment logic lives here (see
run_experiment.py).

All three tables are open and need no login:
  nhanes    NHANES I epidemiologic follow-up, mortality (copy in the SHAP repo)
  icu       PhysioNet / Computing in Cardiology Challenge 2012, in-hospital death
  diabetes  UCI Diabetes 130-US hospitals, readmission within 30 days
"""
import io
import os
import tarfile
import time
import urllib.request
import warnings
import zipfile

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

warnings.filterwarnings("ignore")

NHANES_URL = "https://raw.githubusercontent.com/shap/shap/master/data/"
ICU_URL = "https://physionet.org/files/challenge-2012/1.0.0/"
UCI_URL = "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"

METRICS = ["auroc", "brier", "ece", "citl"]
ALL_METHODS = ["native", "median", "median_ind", "iterative", "linear", "native_aug", "native_distill"]
EXTRA_METHODS = ["native_eq", "native_union", "native_distill_noaug"]   # ablation only


# =============================================================================
# data
# =============================================================================
def _get(url, path):
    if not os.path.exists(path) or os.path.getsize(path) < 1000:
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
    return path


def load_nhanes(d):
    X = pd.read_csv(_get(NHANES_URL + "NHANESI_X.csv", f"{d}/NHANESI_X.csv"), index_col=0)
    y = pd.read_csv(_get(NHANES_URL + "NHANESI_y.csv", f"{d}/NHANESI_y.csv"), index_col=0)
    assert (X.index == y.index).all()
    # The file ships 49 ready-made missingness flags (*_isTestnotdone, ...).
    # They would hand the missingness pattern to every method, so they are dropped.
    flags = [c for c in X.columns if "_is" in c and c != "sex_isFemale"]
    X = X.drop(columns=flags)
    yb = (y["y"].to_numpy() > 0).astype(int)      # positive follow-up time = died
    return X, yb, None, {"age", "sex_isFemale"}


def load_icu(d):
    cache = f"{d}/icu.csv.gz"
    if not os.path.exists(cache):
        rows = []
        for s in "abc":
            out = pd.read_csv(_get(f"{ICU_URL}Outcomes-{s}.txt", f"{d}/Outcomes-{s}.txt"))
            out = out.set_index("RecordID")["In-hospital_death"]
            with tarfile.open(_get(f"{ICU_URL}set-{s}.tar.gz", f"{d}/set-{s}.tar.gz")) as t:
                for m in t:                               # read in memory, nothing is extracted
                    if not (m.isfile() and m.name.endswith(".txt")):
                        continue
                    f = pd.read_csv(io.BytesIO(t.extractfile(m).read()))
                    rid = int(f.loc[f.Parameter == "RecordID", "Value"].iloc[0])
                    f = f[(f.Parameter != "RecordID") & (f.Value >= 0)]      # -1 codes "not recorded"
                    f = f[~((f.Parameter == "Temp") & (f.Value < 20))]
                    r = f.groupby("Parameter").Value.mean().to_dict()        # mean over the first 48 h
                    r["y"] = out.get(rid, np.nan)
                    rows.append(r)
        pd.DataFrame(rows).to_csv(cache, index=False)
    X = pd.read_csv(cache).dropna(subset=["y"])
    y = X.pop("y").astype(int).to_numpy()
    group = X.pop("ICUType").astype(int).to_numpy()   # 1 coronary, 2 cardiac surgery, 3 medical, 4 surgical
    # MechVent is logged only while a patient is ventilated, so "absent" is a value, not a gap.
    X["MechVent"] = X["MechVent"].fillna(0.0)
    return X, y, group, {"Age", "Gender"}


def load_diabetes(d):
    z = zipfile.ZipFile(_get(UCI_URL, f"{d}/diabetes.zip"))
    name = [n for n in z.namelist() if n.endswith("diabetic_data.csv")][0]
    D = pd.read_csv(z.open(name), na_values=["?"], keep_default_na=False, low_memory=False)
    D = D.sort_values("encounter_id").drop_duplicates("patient_nbr")            # first encounter per patient
    D = D[~D.discharge_disposition_id.isin([11, 13, 14, 19, 20, 21])]           # died or sent to hospice
    y = (D.readmitted == "<30").astype(int).to_numpy()
    X = pd.DataFrame(index=D.index)
    for c in ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
              "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]:
        X[c] = D[c].astype(float)
    band = lambda s: s.str.extract(r"(\d+)")[0].astype(float)
    X["age"], X["weight"] = band(D.age), band(D.weight)
    X["A1C"] = D.A1Cresult.map({"Norm": 0, ">7": 1, ">8": 2})                   # "None" = not tested
    X["glucose"] = D.max_glu_serum.map({"Norm": 0, ">200": 1, ">300": 2})
    X["insulin"] = D.insulin.map({"No": 0, "Down": 1, "Steady": 2, "Up": 3})
    X["male"] = D.gender.map({"Male": 1, "Female": 0})
    X["change"] = (D.change == "Ch") * 1.0
    X["diabetesMed"] = (D.diabetesMed == "Yes") * 1.0
    X["emergency_adm"] = (D.admission_type_id == 1) * 1.0
    X.loc[D.admission_type_id.isin([5, 6, 8]), "emergency_adm"] = np.nan        # not available / not mapped
    X["to_home"] = (D.discharge_disposition_id == 1) * 1.0
    for c in ["race", "payer_code", "medical_specialty"]:
        X[c] = D[c].map(D[c].value_counts(normalize=True))                      # frequency code, gaps kept
    return X, y, None, {"age", "male"}


def load_table(name, data_dir="data", cap=15000):
    """Return dict(name, X DataFrame of floats with NaN, y, group or None, protected set)."""
    from sklearn.model_selection import train_test_split
    os.makedirs(data_dir, exist_ok=True)
    X, y, group, prot = {"nhanes": load_nhanes, "icu": load_icu, "diabetes": load_diabetes}[name](data_dir)
    X = X.astype(float).reset_index(drop=True)
    if len(y) > cap:                                   # fixed stratified subsample keeps runs short
        i, _ = train_test_split(np.arange(len(y)), train_size=cap, stratify=y, random_state=0)
        i = np.sort(i)
        X, y = X.iloc[i].reset_index(drop=True), y[i]
        group = None if group is None else group[i]
    return dict(name=name, X=X, y=y, group=group, protected=prot)


def pick_targets(X, y, k, protected, max_nan=0.10):
    """Top-k near-complete, non-protected features by univariate AUROC distance from 0.5.
    These carry the induced mechanism. This designs the scenario; no model sees the choice."""
    scored = []
    for c in X.columns:
        if c in protected or X[c].isna().mean() > max_nan or X[c].nunique() < 5:
            continue
        obs = X[c].notna().to_numpy()
        a = roc_auc_score(y[obs], X[c].to_numpy()[obs])
        scored.append((abs(a - 0.5), c, 1.0 if a >= 0.5 else -1.0))
    scored.sort(reverse=True)
    top = scored[:k]
    if len(top) < k:
        raise ValueError(f"only {len(top)} candidate features, need {k}")
    return [c for _, c, _ in top], np.array([s for _, _, s in top])


def clip_to_train(A, *others, q=0.001):
    """Winsorise every array at the training split's 0.1% and 99.9% quantiles."""
    lo, hi = np.nanquantile(A, q, axis=0), np.nanquantile(A, 1 - q, axis=0)
    return [np.clip(Z, lo, hi) for Z in (A,) + others]


# =============================================================================
# missingness
# =============================================================================
def _intercept(lin, rate):
    lo, hi = -30.0, 30.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if expit(lin + mid).mean() < rate:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def miss_prob(mech, Xt, y, rate, dose, mu, sd, sign):
    """Probability that each cell of the K target columns goes missing.
    outcome / outcome_rev : dose = ratio p(miss | one class) / p(miss | other class), 1 = no link
    value   / value_rev   : dose = logistic slope on the standardised, risk-oriented value"""
    n, k = Xt.shape
    if mech == "none":
        return np.zeros((n, k))
    if mech == "mcar":
        return np.full((n, k), rate)
    if mech in ("value", "value_rev"):
        r = np.nan_to_num(sign * (Xt - mu) / sd, nan=0.0)        # r > 0 points towards higher risk
        d = -1.0 if mech == "value" else 1.0                     # "value": low-risk values go missing
        P = np.empty((n, k))
        for j in range(k):
            lin = d * dose * r[:, j]
            P[:, j] = expit(lin + _intercept(lin, rate))
        return P
    if mech in ("outcome", "outcome_rev"):
        pi1 = y.mean()
        pi0 = 1 - pi1
        if mech == "outcome":                                    # cases are measured more often
            p0 = rate / (pi0 + dose * pi1)
            p1 = dose * p0
        else:                                                    # non-cases are measured more often
            p1 = rate / (pi1 + dose * pi0)
            p0 = dose * p1
        p = np.clip(np.where(y == 1, p1, p0), 0, 0.98)
        return np.repeat(p[:, None], k, axis=1)
    raise ValueError(mech)


def apply_mask(X, cols, M):
    X2 = X.copy()
    sub = X2[:, cols]
    sub[M] = np.nan
    X2[:, cols] = sub
    return X2


def equalise(X, y, rng):
    """Delete observed values until every column is observed equally often in both classes.
    One uniform number per ROW drives all its columns, so features that are measured
    together (a lab panel) are deleted together. Values are only removed, never invented.
    Used as an AUDIT on held-out source data: it removes the marginal link between the
    missingness of each feature and the outcome."""
    M = np.isnan(X)
    o1, o0 = 1 - M[y == 1].mean(0), 1 - M[y == 0].mean(0)
    lo = np.minimum(o1, o0)
    d1 = 1 - lo / np.maximum(o1, 1e-12)
    d0 = 1 - lo / np.maximum(o0, 1e-12)
    u = rng.random((len(X), 1))
    X2 = X.copy()
    X2[u < np.where(y[:, None] == 1, d1, d0)] = np.nan
    return X2


def thin_like_equalise(X, y, rng):
    """Control for equalise: delete the same share of observed values per column,
    but with one rate for both classes, so the class link is kept and only the
    amount of information removed is matched."""
    M = np.isnan(X)
    o1, o0 = 1 - M[y == 1].mean(0), 1 - M[y == 0].mean(0)
    lo = np.minimum(o1, o0)
    pi1 = y.mean()
    removed = pi1 * (o1 - lo) + (1 - pi1) * (o0 - lo)          # share of all cells that equalise removes
    obs = pi1 * o1 + (1 - pi1) * o0
    d = removed / np.maximum(obs, 1e-12)
    u = rng.random((len(X), 1))
    X2 = X.copy()
    X2[u < d[None, :]] = np.nan
    return X2


def union_masks(X, y, rng):
    """Give every row the union of its own mask and the mask of a random row of the
    OTHER class. Both classes then carry 'one mask of each class', so the whole
    pattern (not only each column) is independent of the outcome."""
    M = np.isnan(X)
    X2 = X.copy()
    for c in (0, 1):
        idx, donors = np.where(y == c)[0], np.where(y == 1 - c)[0]
        sub = X2[idx]
        sub[M[rng.choice(donors, size=len(idx), replace=True)]] = np.nan
        X2[idx] = sub
    return X2


def pattern_auroc(Mtr, ytr, Mte, yte):
    """Informativeness of the missingness pattern alone: test AUROC of a logistic
    regression that sees only the missing/observed flags. 0.5 = uninformative."""
    keep = (Mtr.mean(0) > 0.001) & (Mtr.mean(0) < 0.999)
    if not keep.any() or len(np.unique(yte)) < 2:
        return 0.5
    m = LogisticRegression(max_iter=1000).fit(Mtr[:, keep] * 1.0, ytr)
    return float(roc_auc_score(yte, m.decision_function(Mte[:, keep] * 1.0)))


# =============================================================================
# models and handling methods
# =============================================================================
def make_learner(kind, seed, n_jobs=2, regress=False, **over):
    if kind == "lgbm":
        from lightgbm import LGBMClassifier, LGBMRegressor
        p = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20,
                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                 random_state=seed, n_jobs=n_jobs, verbose=-1)
        p.update(over)
        return (LGBMRegressor if regress else LGBMClassifier)(**p)
    if kind == "xgb":
        from xgboost import XGBClassifier, XGBRegressor
        p = dict(n_estimators=300, learning_rate=0.05, max_depth=4, min_child_weight=5,
                 subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                 random_state=seed, n_jobs=n_jobs, verbosity=0)
        p.update(over)
        return (XGBRegressor if regress else XGBClassifier)(**p)
    if kind == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
        p = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
                 early_stopping=False, random_state=seed)
        p.update(over)
        return (HistGradientBoostingRegressor if regress else HistGradientBoostingClassifier)(**p)
    raise ValueError(kind)


class Pipe:
    """A handling method = optional imputer + boosted-tree model.
    student=True: the model is a regressor on the teacher's logit (distilled model)."""

    def __init__(self, model, imp=None, student=False):
        self.model, self.imp, self.student = model, imp, student

    def predict(self, Z):
        Z = self.imp.transform(Z) if self.imp is not None else Z
        return expit(self.model.predict(Z)) if self.student else self.model.predict_proba(Z)[:, 1]


class LinearImputer:
    """Single-pass regression imputation. Every feature is predicted by one ridge
    regression on the features that are (almost) always observed in training; a
    missing predictor falls back to its training median. Serving is one small
    matrix product per row, with no iteration."""

    def __init__(self, max_missing=0.01, lam=1.0):
        self.max_missing, self.lam = max_missing, lam

    def fit(self, X):
        miss = np.isnan(X).mean(0)
        self.med = np.where(miss < 1, np.nanmedian(np.where(miss[None, :] < 1, X, 0.0), axis=0), 0.0)
        self.c = np.where(miss <= self.max_missing)[0]
        Xc = np.where(np.isnan(X[:, self.c]), self.med[self.c], X[:, self.c])
        self.mu, self.sd = Xc.mean(0), Xc.std(0) + 1e-9
        D = np.column_stack([np.ones(len(X)), (Xc - self.mu) / self.sd])
        p = X.shape[1]
        self.B = np.zeros((p, D.shape[1]))
        self.B[:, 0] = self.med                                    # default: the median
        pen = self.lam * np.eye(D.shape[1])
        pen[0, 0] = 0.0
        for j in range(p):
            if j in set(self.c):
                continue                                           # a predictor is never regressed on itself
            r = ~np.isnan(X[:, j])
            if r.sum() >= 50:
                self.B[j] = np.linalg.solve(D[r].T @ D[r] + pen, D[r].T @ X[r, j])
        return self

    def transform(self, Z):
        Zc = np.where(np.isnan(Z[:, self.c]), self.med[self.c], Z[:, self.c])
        D = np.column_stack([np.ones(len(Z)), (Zc - self.mu) / self.sd])
        return np.where(np.isnan(Z), D @ self.B.T, Z)


def fit_methods(Xtr, ytr, seed, rng, methods=ALL_METHODS, learner="lgbm", n_jobs=2,
                aug_p=0.2, iter_rows=4000, over=None):
    """Train every handling method on the same rows. Returns {name: Pipe}.

    native          NaN goes straight to the learner
    median          median imputation
    median_ind      median imputation + missing indicators
    iterative       IterativeImputer (chained regressions, no outcome), the costly baseline
    linear          single-pass ridge imputation from the always-observed features
    native_aug      native, trained on the data plus a copy with random masking of every feature
    native_distill  native student that learns the predictions of the iterative pipeline
                    (on the data plus a randomly masked copy); served like native, no imputer
    native_distill_noaug  the same student without the masked copy (ablation)
    native_eq       native, trained on class-equalised masks (ablation)
    native_union    native, trained on cross-class mask unions (ablation)
    """
    over = over or {}
    new = lambda regress=False: make_learner(learner, seed, n_jobs, regress=regress, **over)
    out = {}

    def random_mask(X):
        Xa = X.copy()
        Xa[rng.random(Xa.shape) < aug_p] = np.nan
        return Xa

    def iterative_pipe():
        sub = rng.choice(len(Xtr), size=min(len(Xtr), iter_rows), replace=False)
        imp = IterativeImputer(max_iter=5, random_state=seed, keep_empty_features=True).fit(Xtr[sub])
        return Pipe(new().fit(imp.transform(Xtr), ytr), imp)

    teacher = None
    for m in methods:
        if m == "native":
            out[m] = Pipe(new().fit(Xtr, ytr))
        elif m in ("median", "median_ind"):
            imp = SimpleImputer(strategy="median", add_indicator=(m == "median_ind"),
                                keep_empty_features=True).fit(Xtr)
            out[m] = Pipe(new().fit(imp.transform(Xtr), ytr), imp)
        elif m == "iterative":
            teacher = teacher or iterative_pipe()
            out[m] = teacher
        elif m == "linear":
            imp = LinearImputer().fit(Xtr)
            out[m] = Pipe(new().fit(imp.transform(Xtr), ytr), imp)
        elif m == "native_aug":
            out[m] = Pipe(new().fit(np.vstack([Xtr, random_mask(Xtr)]), np.concatenate([ytr, ytr])))
        elif m in ("native_distill", "native_distill_noaug"):
            teacher = teacher or iterative_pipe()
            Xs = Xtr if m.endswith("noaug") else np.vstack([Xtr, random_mask(Xtr)])
            z = logit(np.clip(teacher.predict(Xs), 1e-4, 1 - 1e-4))      # teacher output, no labels
            out[m] = Pipe(new(regress=True).fit(Xs, z), student=True)
        elif m == "native_eq":
            out[m] = Pipe(new().fit(equalise(Xtr, ytr, rng), ytr))
        elif m == "native_union":
            out[m] = Pipe(new().fit(union_masks(Xtr, ytr, rng), ytr))
        else:
            raise ValueError(m)
    return out


# =============================================================================
# metrics and timing
# =============================================================================
def ece(y, p, bins=10):
    order = np.argsort(p)
    return float(sum(len(c) / len(p) * abs(y[c].mean() - p[c].mean())
                     for c in np.array_split(order, bins) if len(c)))


def score(y, p):
    """Discrimination (AUROC), overall accuracy (Brier), calibration (expected calibration error and
    calibration-in-the-large = mean predicted risk minus observed risk)."""
    return {"auroc": float(roc_auc_score(y, p)), "brier": float(brier_score_loss(y, p)),
            "ece": ece(y, p), "citl": float(p.mean() - y.mean())}


def latency(pipe, X, rows=300, reps=3, batch=1024, batch_reps=7):
    """Per-row serving time through the full pipeline (imputer + model), wall clock."""
    rows = min(rows, len(X))
    for i in range(20):
        pipe.predict(X[i:i + 1])
    t = []
    for _ in range(reps):
        for i in range(rows):
            s = time.perf_counter()
            pipe.predict(X[i:i + 1])
            t.append(time.perf_counter() - s)
    b = X[:batch]
    tb = []
    for _ in range(batch_reps):
        s = time.perf_counter()
        pipe.predict(b)
        tb.append(time.perf_counter() - s)
    t = np.array(t) * 1e3
    return {"b1_p50_ms": float(np.percentile(t, 50)), "b1_p99_ms": float(np.percentile(t, 99)),
            "b1_mean_ms": float(t.mean()), "b1024_us_per_row": float(1e6 * np.median(tb) / len(b))}
