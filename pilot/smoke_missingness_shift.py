#!/usr/bin/env python3
"""
SMOKE TEST (kill test), not the final experiment.

Question
    Does native missing-value handling in boosted trees keep its edge when the
    missingness at serving differs from the missingness at training?

Design in one paragraph
    Data: NHANES I mortality table (open, no login, 14,264 rows, labs with
    25-82% real missing values). The real missingness stays untouched in train
    and test as background. On top of it, a CONTROLLED missingness mechanism is
    induced on K near-complete clinical features (never age or sex). The model
    is trained under the source mechanism, then the SAME test rows are scored
    under several serving-time mechanisms (paired design, common random numbers).

Methods compared (LightGBM, fixed hyperparameters, no tuning, no recalibration)
    native       NaN passed straight to LightGBM
    median       median imputation
    median_ind   median imputation + missing indicators
    iterative    IterativeImputer (the one costly baseline; skip with --no-iterative)
    native_aug   native, trained on data + a copy with extra random masking
                 (the proposed zero-serving-cost fix)

Serving conditions (source mechanism "value" by default)
    matched         same mechanism and rate as training
    to_mcar         same rate, but values now go missing at random
    reversed        same rate, mechanism direction flipped
    rate_up         same mechanism, higher rate
    fully_observed  nothing induced (a site that measures everything)

Decision rule (fixed BEFORE looking at results; do not tune it afterwards)
    "A beats B" in a condition = mean paired Brier gain > MIN_EFFECT and A is
    better in at least WIN_SHARE of seeds.
    SIGNAL_FLIP      native is not beaten when matched, but a baseline beats it
                     under at least one shifted condition          -> go
    SIGNAL_FIX_ONLY  no flip, but native_aug beats native under shift -> maybe
    NO_SIGNAL        neither                                         -> stop
    Five seeds cannot support significance claims. This only says whether the
    full experiment is worth running.

How to run
    pip install lightgbm scikit-learn pandas numpy scipy
        (add --break-system-packages if pip asks for it)
    python smoke_missingness_shift.py --out smoke_out

    If the default run prints NO_SIGNAL, ONE further run is allowed:
        python smoke_missingness_shift.py --out smoke_out_outcome --source-mech outcome
    Report BOTH runs. No other reruns with changed settings.

What to report back
    The printed Brier / ECE / AUROC tables, the VERDICT block, the runtime, and
    whether real or synthetic data was used. Files are saved in --out.
"""

import argparse
import json
import os
import sys
import time
import urllib.request
import warnings

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

DATA_URL = "https://raw.githubusercontent.com/shap/shap/master/data/"
FILES = ("NHANESI_X.csv", "NHANESI_y.csv")
PROTECTED = {"age", "sex_isFemale"}   # never masked: always known at serving
MAX_REAL_NAN = 0.10                   # induced mechanism only on near-complete features
OUTCOME_RATIO = 0.3                   # outcome mechanism: p(miss | one class) = 0.3 * p(miss | other)
MIN_EFFECT = 0.001                    # Brier points
WIN_SHARE = 0.8                       # share of seeds
METRICS = ["auroc", "brier", "ece", "citl"]
BASELINES = ["median", "median_ind", "iterative"]


# ----------------------------------------------------------------------------- data
def load_data(data_dir, allow_synthetic):
    """Return (X DataFrame of floats with NaN, y int array, source label)."""
    os.makedirs(data_dir, exist_ok=True)
    try:
        for f in FILES:
            path = os.path.join(data_dir, f)
            if not os.path.exists(path) or os.path.getsize(path) < 1000:
                urllib.request.urlretrieve(DATA_URL + f, path)
        X = pd.read_csv(os.path.join(data_dir, FILES[0]), index_col=0)
        y = pd.read_csv(os.path.join(data_dir, FILES[1]), index_col=0)
        if not (X.index == y.index).all():
            raise ValueError("X and y row indices do not match")
        # The file ships 49 ready-made missingness flags (*_isTestnotdone etc.).
        # They would leak the missingness pattern to every method, so drop them.
        flags = [c for c in X.columns if "_is" in c and c != "sex_isFemale"]
        X = X.drop(columns=flags).astype(float)
        yb = (y["y"].to_numpy() > 0).astype(int)   # positive time = died during follow-up
        return X, yb, "nhanes1_real"
    except Exception as e:  # network blocked, file moved, ...
        if not allow_synthetic:
            sys.exit(
                f"Could not load NHANES I ({type(e).__name__}: {e}).\n"
                "Fix the download, or rerun with --allow-synthetic to check the "
                "pipeline only (synthetic results are NOT evidence)."
            )
        from sklearn.datasets import make_classification
        Xs, ys = make_classification(n_samples=12000, n_features=20, n_informative=8,
                                     n_redundant=4, weights=[0.67], random_state=0)
        X = pd.DataFrame(Xs, columns=[f"f{i}" for i in range(Xs.shape[1])])
        return X, ys.astype(int), "SYNTHETIC"


def pick_target_features(X, y, k):
    """Top-k near-complete, non-protected features by univariate AUROC distance from 0.5."""
    scored = []
    for c in X.columns:
        if c in PROTECTED or X[c].isna().mean() > MAX_REAL_NAN or X[c].nunique() < 5:
            continue
        obs = X[c].notna().to_numpy()
        a = roc_auc_score(y[obs], X[c].to_numpy()[obs])
        scored.append((abs(a - 0.5), c, 1.0 if a >= 0.5 else -1.0))
    scored.sort(reverse=True)
    if len(scored) < k:
        sys.exit(f"Only {len(scored)} candidate features, need {k}.")
    top = scored[:k]
    return [c for _, c, _ in top], np.array([s for _, _, s in top]), [round(d, 3) for d, _, _ in top]


# ----------------------------------------------------------------------------- missingness
def solve_intercept(lin, rate):
    lo, hi = -30.0, 30.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if expit(lin + mid).mean() < rate:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def miss_prob(mech, Xt, y, rate, strength, mu, sd, sign):
    """Probability that each cell of the target columns goes missing."""
    n, k = Xt.shape
    if mech == "none":
        return np.zeros((n, k))
    if mech == "mcar":
        return np.full((n, k), rate)
    if mech in ("value", "value_rev"):
        # r > 0 means the value points towards higher risk.
        r = np.nan_to_num(sign * (Xt - mu) / sd, nan=0.0)
        direction = -1.0 if mech == "value" else 1.0   # "value": low-risk values go missing
        P = np.empty((n, k))
        for j in range(k):
            lin = direction * strength * r[:, j]
            P[:, j] = expit(lin + solve_intercept(lin, rate))
        return P
    if mech in ("outcome", "outcome_rev"):
        pi1 = y.mean()
        pi0 = 1 - pi1
        if mech == "outcome":      # cases get measured more often
            p0 = rate / (pi0 + OUTCOME_RATIO * pi1)
            p1 = OUTCOME_RATIO * p0
        else:                      # non-cases get measured more often
            p1 = rate / (pi1 + OUTCOME_RATIO * pi0)
            p0 = OUTCOME_RATIO * p1
        p = np.clip(np.where(y == 1, p1, p0), 0, 0.98)
        return np.repeat(p[:, None], k, axis=1)
    raise ValueError(mech)


def apply_mask(X, tcols, M):
    X2 = X.copy()
    sub = X2[:, tcols]
    sub[M] = np.nan
    X2[:, tcols] = sub
    return X2


def build_conditions(src, rate):
    up = min(0.85, rate + 0.3)
    if src == "mcar":
        return [("matched", "mcar", rate), ("to_value", "value", rate),
                ("to_value_rev", "value_rev", rate), ("rate_up", "mcar", up),
                ("fully_observed", "none", 0.0)]
    rev = {"value": "value_rev", "outcome": "outcome_rev"}[src]
    return [("matched", src, rate), ("to_mcar", "mcar", rate),
            ("reversed", rev, rate), ("rate_up", src, up),
            ("fully_observed", "none", 0.0)]


# ----------------------------------------------------------------------------- models
def new_lgbm(seed):
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                          min_child_samples=20, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, random_state=seed, n_jobs=2, verbose=-1)


def fit_all(Xtr, ytr, seed, args, rng):
    """Return {method: function(raw X with NaN) -> P(y=1)}."""
    out = {}

    m = new_lgbm(seed).fit(Xtr, ytr)
    out["native"] = lambda Z, m=m: m.predict_proba(Z)[:, 1]

    imp = SimpleImputer(strategy="median").fit(Xtr)
    m = new_lgbm(seed).fit(imp.transform(Xtr), ytr)
    out["median"] = lambda Z, m=m, imp=imp: m.predict_proba(imp.transform(Z))[:, 1]

    imp = SimpleImputer(strategy="median", add_indicator=True).fit(Xtr)
    m = new_lgbm(seed).fit(imp.transform(Xtr), ytr)
    out["median_ind"] = lambda Z, m=m, imp=imp: m.predict_proba(imp.transform(Z))[:, 1]

    if not args.no_iterative:
        sub = rng.choice(len(Xtr), size=min(len(Xtr), args.iter_fit_rows), replace=False)
        imp = IterativeImputer(max_iter=5, random_state=seed).fit(Xtr[sub])
        m = new_lgbm(seed).fit(imp.transform(Xtr), ytr)
        out["iterative"] = lambda Z, m=m, imp=imp: m.predict_proba(imp.transform(Z))[:, 1]

    # Proposed fix: extra random masking at training time only. It masks every
    # column that can be missing in training; it does not know which ones shift.
    Xa = Xtr.copy()
    can_miss = np.isnan(Xtr).any(axis=0)
    M = rng.random(Xa.shape) < args.aug_p
    M[:, ~can_miss] = False
    Xa[M] = np.nan
    m = new_lgbm(seed).fit(np.vstack([Xtr, Xa]), np.concatenate([ytr, ytr]))
    out["native_aug"] = lambda Z, m=m: m.predict_proba(Z)[:, 1]
    return out


# ----------------------------------------------------------------------------- metrics
def ece(y, p, bins=10):
    """Expected calibration error with equal-size bins."""
    order = np.argsort(p)
    return float(sum(len(c) / len(p) * abs(y[c].mean() - p[c].mean())
                     for c in np.array_split(order, bins) if len(c)))


def score(y, p):
    return {"auroc": roc_auc_score(y, p), "brier": brier_score_loss(y, p),
            "ece": ece(y, p), "citl": float(p.mean() - y.mean())}


def latency(fn, X, reps=200):
    """Indicative only: single-row p50/p99 in ms and per-row microseconds at batch 1024."""
    reps = min(reps, len(X))
    for i in range(10):
        fn(X[i:i + 1])
    t = []
    for i in range(reps):
        s = time.perf_counter()
        fn(X[i:i + 1])
        t.append(time.perf_counter() - s)
    b = X[:1024]
    tb = []
    for _ in range(5):
        s = time.perf_counter()
        fn(b)
        tb.append(time.perf_counter() - s)
    return {"b1_p50_ms": 1e3 * float(np.percentile(t, 50)),
            "b1_p99_ms": 1e3 * float(np.percentile(t, 99)),
            "b1024_us_per_row": 1e6 * float(np.median(tb)) / len(b)}


# ----------------------------------------------------------------------------- verdict
def beats(a, b):
    """a, b: Brier arrays paired by seed. True if a is reliably lower than b."""
    d = b - a
    return bool(d.mean() > MIN_EFFECT and (d > 0).mean() >= WIN_SHARE)


def make_verdict(df, cond_order):
    wide = df.pivot_table(index=["condition", "seed"], columns="method", values="brier")
    base = [m for m in BASELINES if m in wide.columns]
    shifted = [c for c in cond_order if c != "matched"]

    def col(cond, method):
        return wide.loc[cond][method].to_numpy()

    matched_losers = [m for m in base if beats(col("matched", m), col("matched", "native"))]
    flips, fix = [], []
    for c in shifted:
        for m in base:
            if beats(col(c, m), col(c, "native")):
                flips.append({"condition": c, "method": m,
                              "mean_brier_gain_over_native": float((col(c, "native") - col(c, m)).mean())})
        if beats(col(c, "native_aug"), col(c, "native")):
            fix.append({"condition": c,
                        "mean_brier_gain_over_native": float((col(c, "native") - col(c, "native_aug")).mean())})

    nat = df[df.method == "native"].groupby("condition")[["brier", "ece"]].mean()
    degr = {c: {"d_brier": float(nat.loc[c, "brier"] - nat.loc["matched", "brier"]),
                "d_ece": float(nat.loc[c, "ece"] - nat.loc["matched", "ece"])} for c in shifted}

    if flips and not matched_losers:
        label = "SIGNAL_FLIP"
    elif fix:
        label = "SIGNAL_FIX_ONLY"
    else:
        label = "NO_SIGNAL"
    return {
        "verdict": label,
        "native_beaten_when_matched_by": matched_losers,
        "flips_under_shift": flips,
        "fix_beats_native_under_shift": fix,
        "fix_cost_when_matched_brier": float((col("matched", "native_aug") - col("matched", "native")).mean()),
        "native_change_vs_matched": degr,
        "rule": {"min_effect_brier": MIN_EFFECT, "win_share": WIN_SHARE,
                 "note": "provisional thresholds; few seeds, no significance claim"},
    }


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Missingness-shift smoke test for native GBDT handling")
    ap.add_argument("--out", default="smoke_out", help="output folder (can be a Google Drive path)")
    ap.add_argument("--data-dir", default="smoke_data")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--k", type=int, default=4, help="number of features given the induced mechanism")
    ap.add_argument("--rate", type=float, default=0.4, help="induced missing rate at training")
    ap.add_argument("--strength", type=float, default=2.0, help="slope of the value-dependent mechanism")
    ap.add_argument("--source-mech", choices=["value", "outcome", "mcar"], default="value")
    ap.add_argument("--aug-p", type=float, default=0.2, help="masking rate of the training-time fix")
    ap.add_argument("--iter-fit-rows", type=int, default=4000)
    ap.add_argument("--no-iterative", action="store_true")
    ap.add_argument("--no-latency", action="store_true")
    ap.add_argument("--allow-synthetic", action="store_true")
    args = ap.parse_args()

    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)

    Xdf, y, source = load_data(args.data_dir, args.allow_synthetic)
    tnames, sign, tscore = pick_target_features(Xdf, y, args.k)
    tcols = [Xdf.columns.get_loc(c) for c in tnames]
    X = Xdf.to_numpy(dtype=float)
    conditions = build_conditions(args.source_mech, args.rate)
    cond_order = [c for c, _, _ in conditions]

    print(f"data: {source}  rows={len(y)}  features={X.shape[1]}  prevalence={y.mean():.3f}")
    print(f"real NaN share overall: {np.isnan(X).mean():.3f}")
    print(f"induced mechanism on: {tnames}  (|AUROC-0.5| = {tscore})")
    print(f"source mechanism: {args.source_mech}  rate={args.rate}  seeds={args.seeds}\n")

    rows, models, Xte_matched = [], None, None
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=seed)
        Xtr0, Xte0, ytr, yte = X[tr], X[te], y[tr], y[te]
        mu = np.nanmean(Xtr0[:, tcols], axis=0)
        sd = np.nanstd(Xtr0[:, tcols], axis=0) + 1e-9
        Utr, Ute = rng.random((len(tr), args.k)), rng.random((len(te), args.k))

        Ptr = miss_prob(args.source_mech, Xtr0[:, tcols], ytr, args.rate, args.strength, mu, sd, sign)
        Xtr = apply_mask(Xtr0, tcols, Utr < Ptr)
        models = fit_all(Xtr, ytr, seed, args, rng)

        for cname, mech, r in conditions:
            Mte = Ute < miss_prob(mech, Xte0[:, tcols], yte, r, args.strength, mu, sd, sign)
            Xte = apply_mask(Xte0, tcols, Mte)
            if cname == "matched":
                Xte_matched = Xte
            n_miss = np.isnan(Xte[:, tcols]).sum(axis=1)
            a = roc_auc_score(yte, n_miss) if n_miss.std() > 0 else 0.5
            for mname, fn in models.items():
                rec = {"seed": seed, "condition": cname, "mechanism": mech, "rate": r,
                       "method": mname, "induced_share": float(Mte.mean()),
                       "missingness_auroc": float(max(a, 1 - a))}
                rec.update(score(yte, fn(Xte)))
                rows.append(rec)
        print(f"seed {seed} done ({time.time() - t0:.0f}s)")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "results_long.csv"), index=False)
    methods = [m for m in ["native", "median", "median_ind", "iterative", "native_aug"] if m in set(df.method)]

    pd.set_option("display.width", 200)
    print("\nHow much the missingness pattern alone predicts the outcome (AUROC, 0.5 = nothing):")
    print(df.groupby("condition")["missingness_auroc"].mean().reindex(cond_order).round(3).to_string())
    for metric in ["brier", "ece", "auroc", "citl"]:
        tab = df.pivot_table(index="method", columns="condition", values=metric, aggfunc="mean")
        print(f"\n{metric.upper()} (mean over {args.seeds} seeds)")
        print(tab.loc[methods, cond_order].round(4).to_string())
    sd_tab = df.pivot_table(index="method", columns="condition", values="brier", aggfunc="std")
    print("\nBRIER seed-to-seed SD")
    print(sd_tab.loc[methods, cond_order].round(4).to_string())

    summ = df.groupby(["condition", "method"])[METRICS].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.reset_index().to_csv(os.path.join(args.out, "summary.csv"), index=False)

    lat = {}
    if not args.no_latency:
        lat = {m: latency(fn, Xte_matched) for m, fn in models.items()}
        print("\nLATENCY (indicative only: last seed, Python wrapper overhead included)")
        print(pd.DataFrame(lat).T.loc[methods].round(3).to_string())

    verdict = make_verdict(df, cond_order)
    verdict["data_source"] = source
    verdict["runtime_s"] = round(time.time() - t0, 1)
    with open(os.path.join(args.out, "verdict.json"), "w") as f:
        json.dump({"verdict": verdict, "latency": lat, "target_features": tnames,
                   "config": vars(args)}, f, indent=2)

    print("\n================ VERDICT ================")
    if source == "SYNTHETIC":
        print("SYNTHETIC DATA: pipeline check only, NOT evidence for or against the idea.")
    print(json.dumps(verdict, indent=2))
    print(f"\nsaved to: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
