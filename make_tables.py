#!/usr/bin/env python3
"""
make_tables.py
Writes the paper's result tables as Markdown (and CSV) from the raw result CSVs,
so that no number is typed by hand.

  python make_tables.py --out out      ->  <out>/tables/paper_tables.md

Brier differences are in Brier points (x 0.001) with 95% t-intervals over seeds,
paired by seed.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

TN = {"nhanes": "NHANES I", "icu": "ICU", "diabetes": "Diabetes"}
MN = {"native": "Native", "median": "Median", "median_ind": "Median + indicator", "iterative": "Iterative",
      "linear": "Single-pass", "native_aug": "Native + masking", "native_distill": "Distilled native",
      "native_eq": "Class-equalised masks", "native_union": "Cross-class mask union", "native_distill_noaug": "Distilled, no masked copy"}
TABLES = ["nhanes", "icu", "diabetes"]


def load(out, tag):
    fs = sorted(glob.glob(f"{out}/{tag}_*.csv"))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def ci(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - h, x.mean() + h


def d(w, cond, m, ref="native", k=1000):
    """paired difference m - ref in a condition: 'mean [lo, hi]'"""
    mu, lo, hi = ci((w.loc[cond][m] - w.loc[cond][ref]) * k)
    return f"{mu:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def v(w, cond, m, k=1000, nd=1):
    return f"{(w.loc[cond][m] * k).mean():.{nd}f}"


def md(rows, header):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    T = f"{a.out}/tables"
    os.makedirs(T, exist_ok=True)
    D, R, U = load(a.out, "dose"), load(a.out, "real"), load(a.out, "unit")
    LAT, LIB, SEN, ABL = load(a.out, "latency"), load(a.out, "library"), load(a.out, "sens"), load(a.out, "ablation")
    S = []

    # ---------------------------------------------------------------- dose response
    if len(D):
        rows = []
        for t in TABLES:
            for dose in [1.0, 0.9, 0.8, 0.7, 0.5, 0.3]:
                g = D[(D.table == t) & (D.family == "outcome") & (D.dose == dose)]
                w = g.pivot_table(index=["condition", "seed"], columns="method", values="brier")
                rows.append([TN[t], f"{dose:g}", v(w, "matched", "native"), v(w, "to_mcar", "native"), v(w, "fully_observed", "native"),
                             d(w, "to_mcar", "iterative"), d(w, "fully_observed", "iterative"),
                             d(w, "matched", "native_distill"), d(w, "to_mcar", "native_distill"), d(w, "fully_observed", "native_distill")])
        S.append("### Dose response, outcome-linked missingness (Brier points, 10 seeds)\n\n" + md(rows, [
            "Table", "Ratio", "Native, matched", "Native, link removed", "Native, fully observed",
            "Iterative − native, link removed", "Iterative − native, fully observed",
            "Distilled − native, matched", "Distilled − native, link removed", "Distilled − native, fully observed"]))

        rows = []
        for t in TABLES:
            for m in ["native", "iterative", "native_distill"]:
                g = D[(D.table == t) & (D.family == "outcome") & (D.dose == 0.5) & (D.method == m)]
                r = [TN[t], MN[m]]
                for c in ["matched", "to_mcar", "fully_observed"]:
                    x = g[g.condition == c]
                    r += [f"{x.auroc.mean():.3f}", f"{x.citl.mean():+.3f}", f"{x.ece.mean():.3f}"]
                rows.append(r)
        S.append("### Discrimination and calibration at a ratio of 0.5 (means over 10 seeds)\n\n" + md(rows, [
            "Table", "Method", "AUROC, matched", "CITL, matched", "ECE, matched", "AUROC, link removed", "CITL, link removed",
            "ECE, link removed", "AUROC, fully observed", "CITL, fully observed", "ECE, fully observed"]))

        rows = []
        for t in TABLES:
            for s in [1.0, 2.0, 4.0]:
                g = D[(D.table == t) & (D.family == "value") & (D.dose == s)]
                w = g.pivot_table(index=["condition", "seed"], columns="method", values="brier")
                rows.append([TN[t], f"{s:g}", f"{g[g.condition == 'matched'].pattern_auroc.mean():.3f}", v(w, "matched", "native"),
                             v(w, "to_mcar", "native"), v(w, "fully_observed", "native"), v(w, "reversed", "native"),
                             d(w, "to_mcar", "iterative"), d(w, "fully_observed", "iterative"), d(w, "reversed", "iterative")])
        S.append("### Value-linked missingness (Brier points, 10 seeds)\n\n" + md(rows, [
            "Table", "Slope", "Pattern AUROC", "Native, matched", "Native, link removed", "Native, fully observed", "Native, reversed",
            "Iterative − native, link removed", "Iterative − native, fully observed", "Iterative − native, reversed"]))

        aq = pd.read_csv(f"{T}/alarm_quality.csv")
        names = {"pattern_auroc": "Pattern informativeness", "dividend": "Missingness dividend", "audit_gap": "Audit gap",
                 "audit_excess": "Audit excess", "audit_drop": "Audit drop"}
        rows = []
        for k, nm in names.items():
            q = aq[aq.alarm == k].set_index("target")
            rows.append([nm, f"{q.loc['debt_to_mcar', 'spearman']:.2f}", f"{q.loc['debt_fully_observed', 'spearman']:.2f}",
                         f"{q.loc['breaks', 'auroc']:.2f}"])
        S.append("### Alarms against realised debt over the 33 configurations\n\n" + md(rows, [
            "Alarm", "Spearman with debt, link removed", "Spearman with debt, fully observed", "AUROC for a breaking configuration"]))

    # ---------------------------------------------------------------- tables' own missingness
    ms = ["median", "iterative", "native_aug", "native_distill"]
    if len(R):
        rows = []
        cn = {"matched": "As collected", "more_missing": "More gaps", "new_missing": "New gaps", "panel_off": "Panel off"}
        for t in TABLES:
            w = R[R.table == t].pivot_table(index=["condition", "seed"], columns="method", values="brier")
            au = R[(R.table == t) & (R.method == "native")].groupby("condition").auroc.mean()
            for c, lab in cn.items():
                rows.append([TN[t], lab, v(w, c, "native"), f"{au[c]:.3f}"] + [d(w, c, m) for m in ms])
        S.append("### Tables' own missingness (Brier points, 20 seeds; difference to native)\n\n" + md(rows, [
            "Table", "Serving condition", "Native Brier", "Native AUROC"] + [MN[m] for m in ms]))
    if len(U):
        rows = []
        un = {1: "Coronary care", 2: "Cardiac surgery recovery", 3: "Medical", 4: "Surgical"}
        for u in sorted(un):
            g = U[U.heldout == u]
            w = g.pivot_table(index=["condition", "seed"], columns="method", values="brier")
            h = g[g.condition == "heldout_unit"]
            rows.append([un[u], f"{int(h.n.iloc[0]):,}", f"{h.prevalence.iloc[0] * 100:.1f}%", v(w, "in_units", "native"), v(w, "heldout_unit", "native")]
                        + [d(w, "heldout_unit", m) for m in ms])
        S.append("### ICU unit held out (Brier points, 10 seeds; difference to native on the held-out unit)\n\n" + md(rows, [
            "Held-out unit", "Stays", "Deaths", "Native, source units", "Native, held-out unit"] + [MN[m] for m in ms]))

    # ---------------------------------------------------------------- serving time
    if len(LAT):
        rows = []
        order = ["native", "native_aug", "native_distill", "median", "median_ind", "linear", "iterative"]
        g = LAT.groupby(["method", "table"])[["b1_p50_ms", "b1_p99_ms", "b1024_us_per_row"]].mean()
        for m in order:
            r = [MN[m]]
            for t in TABLES:
                x, n = g.loc[(m, t)], g.loc[("native", t)]
                r += [f"{x.b1_p50_ms:.2f}", f"{x.b1_p99_ms:.2f}", f"{x.b1_p50_ms / n.b1_p50_ms:.1f}×", f"{x.b1024_us_per_row:.1f}"]
            rows.append(r)
        hdr = ["Method"]
        for t in TABLES:
            hdr += [f"{TN[t]} p50 (ms)", f"{TN[t]} p99 (ms)", f"{TN[t]} ratio to native", f"{TN[t]} batch (µs/row)"]
        S.append("### Serving time (single row and batches of 1,024, means of 3 fits)\n\n" + md(rows, hdr))

    # ---------------------------------------------------------------- robustness
    if len(LIB):
        rows = []
        ln = {"xgb": "XGBoost", "hgb": "HistGradientBoosting"}
        for lr in ["xgb", "hgb"]:
            for t in TABLES:
                for dose in [1.0, 0.6, 0.3]:
                    g = LIB[(LIB.learner == lr) & (LIB.table == t) & (LIB.dose == dose)]
                    if g.empty:
                        continue
                    w = g.pivot_table(index=["condition", "seed"], columns="method", values="brier")
                    rows.append([ln[lr], TN[t], f"{dose:g}", v(w, "matched", "native"), v(w, "to_mcar", "native"), v(w, "fully_observed", "native"),
                                 d(w, "fully_observed", "iterative"), d(w, "matched", "native_distill"), d(w, "fully_observed", "native_distill")])
        S.append("### Other learners (Brier points, 5 seeds)\n\n" + md(rows, [
            "Learner", "Table", "Ratio", "Native, matched", "Native, link removed", "Native, fully observed",
            "Iterative − native, fully observed", "Distilled − native, matched", "Distilled − native, fully observed"]))
    if len(SEN):
        rows = []
        vn = {"k2": "2 induced features", "k8": "8 induced features", "rate20": "Induced rate 0.2", "rate60": "Induced rate 0.6",
              "leaves7": "7 leaves", "leaves63": "63 leaves"}
        for vv, lab in vn.items():
            for t in TABLES:
                g = SEN[(SEN.variant == vv) & (SEN.table == t)]
                if g.empty:
                    continue
                w = g.pivot_table(index=["condition", "seed"], columns="method", values="brier")
                rows.append([lab, TN[t], v(w, "matched", "native"), v(w, "to_mcar", "native"), v(w, "fully_observed", "native"),
                             d(w, "fully_observed", "iterative"), d(w, "matched", "native_distill"), d(w, "fully_observed", "native_distill")])
        S.append("### Sensitivity at a ratio of 0.5 (Brier points, 5 seeds)\n\n" + md(rows, [
            "Setting", "Table", "Native, matched", "Native, link removed", "Native, fully observed",
            "Iterative − native, fully observed", "Distilled − native, matched", "Distilled − native, fully observed"]))
    if len(ABL):
        rows = []
        for m in ["native_aug", "native_eq", "native_union", "native_distill_noaug", "native_distill"]:
            for t in TABLES:
                r = [MN[m], TN[t]]
                for dose in [1.0, 0.3]:
                    g = ABL[(ABL.table == t) & (ABL.dose == dose)]
                    w = g.pivot_table(index=["condition", "seed"], columns="method", values="brier")
                    r += [d(w, "matched", m), d(w, "fully_observed", m)]
                rows.append(r)
        S.append("### Training-time variants (Brier points, 5 seeds; difference to native)\n\n" + md(rows, [
            "Variant", "Table", "Matched, ratio 1.0", "Fully observed, ratio 1.0", "Matched, ratio 0.3", "Fully observed, ratio 0.3"]))

    NG = load(a.out, "newgaps")
    if len(NG):
        rows = []
        for t in ["nhanes", "icu"]:
            for lr, lab in {"lgbm": "LightGBM", "xgb": "XGBoost", "hgb": "HistGradientBoosting"}.items():
                w = NG[(NG.table == t) & (NG.learner == lr)].pivot_table(index="seed", columns=["condition", "method"], values="brier")
                f = lambda x: "{:+.1f} [{:+.1f}, {:+.1f}]".format(*ci(x * 1000))
                m, g, k = w["matched"]["native"], w["new_missing"]["native"], w["new_missing"]["native_aug"]
                rows.append([TN[t], lab, f"{1000 * m.mean():.1f}", f"{1000 * g.mean():.1f}", f(g - m), f(k - g)])
        S.append("### New gaps in features complete in training, by learner (Brier points, 20 seeds)\n\n" + md(rows, [
            "Table", "Learner", "Native, as collected", "Native, new gaps", "Loss from new gaps", "Masking − native, new gaps"]))

    open(f"{T}/paper_tables.md", "w").write("\n\n".join(S) + "\n")
    print("\n\n".join(S))


if __name__ == "__main__":
    main()
