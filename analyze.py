#!/usr/bin/env python3
"""
analyze.py
Turns the long CSVs written by run_experiment.py into the tables and the
numbers quoted in the paper. Writes CSV tables into <out>/tables and one
stats.json with every headline number.

  python analyze.py --out out

All Brier values in the tables are multiplied by 1000 ("Brier points").
Differences are paired by seed (same split, same random numbers).
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

MIN_EFFECT, WIN_SHARE = 0.001, 0.8          # fixed before the experiments
CHALLENGERS, PLAUSIBLE = ["median", "iterative"], ["to_mcar", "fully_observed"]
TABLES = ["nhanes", "icu", "diabetes"]
BLIND = "iterative"                         # mask-blind reference for dividend, debt and audit


def load(out, tag):
    fs = sorted(glob.glob(f"{out}/{tag}_*.csv"))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def beats(a, b):
    """a, b: Brier arrays paired by seed. True if a is reliably lower than b."""
    d = np.asarray(b) - np.asarray(a)
    return bool(d.mean() > MIN_EFFECT and (d > 0).mean() >= WIN_SHARE)


def ci(x):
    x = np.asarray(x, float)
    n = len(x)
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return x.mean(), x.mean() - h, x.mean() + h


def paired(df, keys, metric="brier", ref="native"):
    """Per seed difference method - ref, summarised over seeds for every group in keys."""
    w = df.pivot_table(index=keys + ["seed"], columns="method", values=metric)
    rows = []
    for m in w.columns:
        d = (w[m] - w[ref]).dropna()
        for k, g in d.groupby(level=list(range(len(keys)))):
            mean, lo, hi = ci(g.to_numpy())
            k = k if isinstance(k, tuple) else (k,)
            rows.append(dict(zip(keys, k), method=m, metric=metric, n=len(g), mean=mean, lo=lo, hi=hi,
                             win_share=float((g < 0).mean()) if metric != "auroc" else float((g > 0).mean())))
    return pd.DataFrame(rows)


def summary(df, keys, metrics=("brier", "auroc", "ece", "citl")):
    g = df.groupby(keys + ["method"])[list(metrics)].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    return g.reset_index()


# ----------------------------------------------------------------------------- dose
def dose_cells(D):
    """One row per (table, family, dose): candidate alarms and realised losses, means over seeds."""
    rows = []
    for (t, fam, dose), g in D.groupby(["table", "family", "dose"], sort=False):
        w = g.pivot_table(index=["condition", "seed"], columns="method", values="brier")
        b = lambda c, m: w.loc[c][m].to_numpy()
        r = dict(table=t, family=fam, dose=dose,
                 pattern_auroc=g[g.condition == "matched"].pattern_auroc.mean(),
                 native_matched=b("matched", "native").mean())
        # candidate alarms, all computable before deployment
        r["dividend"] = (b("matched", BLIND) - b("matched", "native")).mean()
        r["audit_gap"] = (b("audit_eq", "native") - b("audit_eq", BLIND)).mean()
        r["audit_excess"] = ((b("audit_eq", "native") - b("audit_thin", "native"))
                             - (b("audit_eq", BLIND) - b("audit_thin", BLIND))).mean()
        r["audit_drop"] = (b("audit_eq", "native") - b("audit_thin", "native")).mean()
        # realised outcomes after the shift
        for c in ["to_mcar", "fully_observed", "reversed"]:
            r[f"loss_{c}"] = (b(c, "native") - b("matched", "native")).mean()       # vs what validation showed
            r[f"debt_{c}"] = (b(c, "native") - b(c, BLIND)).mean()                  # vs the blind reference
        matched_losers = [m for m in CHALLENGERS if beats(b("matched", m), b("matched", "native"))]
        flips = [f"{c}:{m}" for c in PLAUSIBLE for m in CHALLENGERS if beats(b(c, m), b(c, "native"))]
        r["breaks"] = bool(flips and not matched_losers)
        r["flips"] = ",".join(flips)
        rows.append(r)
    return pd.DataFrame(rows)


def breaking_point(cells, real):
    """The rule fixed before the experiments, applied per table to the outcome-linked family."""
    res = {}
    for t in cells.table.unique():
        c = cells[(cells.table == t) & (cells.family == "outcome")].sort_values("dose")   # strongest link first
        bp_dose, bp_pa = None, None
        for _, r in c.iterrows():
            if not r.breaks:
                break
            bp_dose, bp_pa = float(r.dose), float(r.pattern_auroc)
        rp = real[(real.table == t) & (real.condition == "matched")].groupby("seed").pattern_auroc.first() \
            if len(real) else pd.Series(dtype=float)
        res[t] = dict(breaking_dose=bp_dose, breaking_pattern_auroc=bp_pa,
                      real_pattern_auroc=float(rp.mean()) if len(rp) else None,
                      reaches=bool(bp_pa is not None and len(rp) and rp.mean() >= bp_pa))
    res["VERDICT"] = "GO" if any(v["reaches"] for v in res.values()) else "STOP"
    return res


def alarm_quality(cells):
    """How well each pre-deployment quantity ranks the realised debt of native handling."""
    rows = []
    for alarm in ["pattern_auroc", "dividend", "audit_gap", "audit_excess", "audit_drop"]:
        for target in ["debt_to_mcar", "debt_fully_observed", "loss_to_mcar", "loss_fully_observed"]:
            rho, p = stats.spearmanr(cells[alarm], cells[target])
            rows.append(dict(alarm=alarm, target=target, spearman=rho, p=p, n=len(cells)))
        y = cells.breaks.astype(int).to_numpy()
        if 0 < y.sum() < len(y):
            from sklearn.metrics import roc_auc_score
            rows.append(dict(alarm=alarm, target="breaks", spearman=np.nan, p=np.nan, n=len(cells),
                             auroc=roc_auc_score(y, cells[alarm])))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    T = f"{a.out}/tables"
    os.makedirs(T, exist_ok=True)
    S = {}
    D, R, U = load(a.out, "dose"), load(a.out, "real"), load(a.out, "unit")
    LAT, LIB, SEN, ABL = load(a.out, "latency"), load(a.out, "library"), load(a.out, "sens"), load(a.out, "ablation")

    if len(D):
        keys = ["table", "family", "dose", "condition"]
        summary(D, keys).to_csv(f"{T}/dose_summary.csv", index=False)
        pd.concat([paired(D, keys, m) for m in ("brier", "auroc", "ece")]).to_csv(f"{T}/dose_paired_vs_native.csv", index=False)
        cells = dose_cells(D)
        cells.to_csv(f"{T}/dose_cells.csv", index=False)
        alarm_quality(cells).to_csv(f"{T}/alarm_quality.csv", index=False)
        S["seeds_dose"] = int(D.seed.nunique())
        S["prefixed_check"] = breaking_point(cells, R)
        S["n_cells"], S["n_break_cells"] = int(len(cells)), int(cells.breaks.sum())
    if len(R):
        keys = ["table", "condition"]
        summary(R, keys).to_csv(f"{T}/real_summary.csv", index=False)
        pd.concat([paired(R, keys, m) for m in ("brier", "auroc", "ece")]).to_csv(f"{T}/real_paired_vs_native.csv", index=False)
        S["seeds_real"] = int(R.seed.nunique())
        S["real_pattern_auroc"] = R[R.condition == "matched"].groupby("table").pattern_auroc.mean().round(4).to_dict()
        w = R.pivot_table(index=["table", "condition", "seed"], columns="method", values="brier")
        S["real_audit"] = {t: dict(dividend=float((w.loc[t, "matched"][BLIND] - w.loc[t, "matched"]["native"]).mean()),
                                   audit_gap=float((w.loc[t, "audit_eq"]["native"] - w.loc[t, "audit_eq"][BLIND]).mean()),
                                   audit_excess=float(((w.loc[t, "audit_eq"]["native"] - w.loc[t, "audit_thin"]["native"])
                                                       - (w.loc[t, "audit_eq"][BLIND] - w.loc[t, "audit_thin"][BLIND])).mean()))
                           for t in R.table.unique()}
    if len(U):
        keys = ["heldout", "condition"]
        summary(U, keys).to_csv(f"{T}/unit_summary.csv", index=False)
        pd.concat([paired(U, keys, m) for m in ("brier", "auroc", "ece")]).to_csv(f"{T}/unit_paired_vs_native.csv", index=False)
        U.groupby(["heldout", "condition"])[["n", "prevalence", "pattern_auroc", "mean_abs_rate_shift"]].mean() \
            .reset_index().to_csv(f"{T}/unit_descriptives.csv", index=False)
    if len(LAT):
        g = LAT.groupby(["table", "method"])[["b1_p50_ms", "b1_p99_ms", "b1_mean_ms", "b1024_us_per_row"]].agg(["mean", "std"])
        g.columns = [f"{x}_{y}" for x, y in g.columns]
        g = g.reset_index()
        nat = g[g.method == "native"].set_index("table").b1_p50_ms_mean
        g["p50_ratio_to_native"] = g.b1_p50_ms_mean / g.table.map(nat)
        g.to_csv(f"{T}/latency_summary.csv", index=False)
    for name, X in [("library", LIB), ("sens", SEN), ("ablation", ABL)]:
        if len(X):
            keys = [k for k in ["table", "variant", "learner", "dose", "condition"] if X[k].nunique() > 1 or k in ("table", "dose", "condition")]
            summary(X, keys).to_csv(f"{T}/{name}_summary.csv", index=False)
            paired(X, keys, "brier").to_csv(f"{T}/{name}_paired_vs_native.csv", index=False)
    json.dump(S, open(f"{T}/stats.json", "w"), indent=2)
    print(json.dumps(S, indent=2))


if __name__ == "__main__":
    main()
