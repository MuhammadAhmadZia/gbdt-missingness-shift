"""Summarise the per-seed results into the paper's tables and compare them with the printed values.

Reads results/*.csv, writes results/tables/table_<n>.csv and results/comparison_with_paper.csv.
Differences are paired by seed; intervals are 95% t-intervals over seeds, as in Section 3.8.
Run: python src/make_tables.py
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, t
from sklearn.metrics import roc_auc_score

RES = Path(__file__).resolve().parents[1] / "results"; OUT = RES / "tables"; OUT.mkdir(exist_ok=True)
DS = ["NHANES I", "ICU", "Diabetes"]; OWN = ["as collected", "more gaps", "new gaps", "panel off"]
read = lambda f: pd.read_csv(RES / (f + ".csv"))
C = {"matched": "matched", "removed": "link removed", "observed": "fully observed", "reversed": "link reversed"}

def diff(w, a, b):
    """Mean of column a minus column b over seeds with its 95% interval."""
    d = (w[a] - w[b]).values; h = t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); return round(d.mean(), 1), round(d.mean() - h, 1), round(d.mean() + h, 1)

def put(row, name, v): row[name], row[name + " low"], row[name + " high"] = v

def wide(g, v="brier"): return g.pivot(index="seed", columns=["method", "condition"], values=v)

def save(n, rows): T = pd.DataFrame(rows); T.to_csv(OUT / f"table_{n}.csv", index=False); return T

def beats(w, m, c): d = w["Native", c] - w[m, c]; return d.mean() > 1 and (d > 0).mean() >= .8

def main():
    D = read("dose_response"); T = {}
    rows = []
    for ds in DS:
        for v in sorted(D[D.kind == "ratio"].value.unique())[::-1]:
            w = wide(D[(D.dataset == ds) & (D.kind == "ratio") & (D.value == v)]); r = {"Dataset": ds, "Ratio": v}
            for c in ("matched", "removed", "observed", "reversed"): r["Native, " + C[c]] = round(w["Native", c].mean(), 1)
            put(r, "Iterative − native, fully observed", diff(w, ("Iterative", "observed"), ("Native", "observed")))
            for c in ("matched", "observed"): put(r, "Distilled − native, " + C[c], diff(w, ("Distilled native", c), ("Native", c)))
            r["Breaks"] = not any(beats(w, m, "matched") for m in ("Median", "Iterative")) and any(beats(w, m, c) for m in ("Median", "Iterative") for c in ("removed", "observed")); rows.append(r)
    T["5"] = save("5", rows)
    rows = []
    for ds in DS:
        for m in ("Native", "Iterative", "Distilled native"):
            r = {"Dataset": ds, "Method": m}
            for c in ("matched", "removed", "observed"):
                g = D[(D.dataset == ds) & (D.kind == "ratio") & (D.value == .5) & (D.method == m) & (D.condition == c)]
                for k, n in (("auroc", "AUROC"), ("citl", "CITL"), ("ece", "ECE")): r[f"{n}, {C[c]}"] = round(g[k].mean(), 3)
            rows.append(r)
    T["6"] = save("6", rows)
    rows = []
    for ds in DS:
        for v in (1, 2, 4):
            g = D[(D.dataset == ds) & (D.kind == "slope") & (D.value == v)]; w = wide(g); r = {"Dataset": ds, "Slope": v, "Pattern AUROC": round(g.pattern.mean(), 3)}
            for c in ("matched", "removed", "observed", "reversed"): r["Native, " + ("reversed" if c == "reversed" else C[c])] = round(w["Native", c].mean(), 1)
            put(r, "Iterative − native, link removed", diff(w, ("Iterative", "removed"), ("Native", "removed"))); put(r, "Iterative − native, reversed", diff(w, ("Iterative", "reversed"), ("Native", "reversed"))); rows.append(r)
    T["7"] = save("7", rows)
    q = []
    for (ds, k, v), g in D[D.kind != "own"].groupby(["dataset", "kind", "value"]):
        w = wide(g); d = lambda c: (w["Native", c] - w["Iterative", c]).mean(); n, i = ((w[m, "equalised"] - w[m, "thinned"]).mean() for m in ("Native", "Iterative"))
        q.append({"Pattern informativeness": g.pattern.mean(), "Missingness dividend": -d("matched"), "Audit gap": d("equalised"), "Audit excess": n - i, "Audit drop": n, "r": d("removed"), "o": d("observed"),
                  "b": not any(beats(w, m, "matched") for m in ("Median", "Iterative")) and any(beats(w, m, c) for m in ("Median", "Iterative") for c in ("removed", "observed"))})
    Q = pd.DataFrame(q); T["8"] = save("8", [{"Alarm": a, "Spearman with debt, link removed": round(spearmanr(Q[a], Q.r)[0], 2), "Spearman with debt, fully observed": round(spearmanr(Q[a], Q.o)[0], 2),
                                            "AUROC for a breaking configuration": round(roc_auc_score(Q.b.astype(int), Q[a]), 2)} for a in list(Q.columns)[:5]])
    O = read("own_missingness"); rows = []
    for ds in DS:
        g = O[O.dataset == ds]; w = wide(g[g.method != "Distilled, no masked copy"]); a = wide(g[g.method == "Native"], "auroc")
        for c in OWN:
            r = {"Dataset": ds, "Serving condition": c.capitalize(), "Native Brier": round(w["Native", c].mean(), 1), "Native AUROC": round(a["Native", c].mean(), 3)}
            for m in ("Median", "Iterative", "Native + masking", "Distilled native"): put(r, m, diff(w, (m, c), ("Native", c)))
            rows.append(r)
    T["9"] = save("9", rows)
    U = read("unit_held_out"); rows = []
    for u in ("Coronary care", "Cardiac surgery recovery", "Medical", "Surgical"):
        g = U[U.unit == u]; w = wide(g); r = {"Held-out unit": u, "Stays": int(g.stays.iloc[0]), "Deaths": round(100 * g.death_rate.iloc[0], 1), "Native, source units": round(w["Native", "source units"].mean(), 1), "Native, held-out unit": round(w["Native", "held-out unit"].mean(), 1)}
        for m in ("Median", "Iterative", "Native + masking", "Distilled native"): put(r, m, diff(w, (m, "held-out unit"), ("Native", "held-out unit")))
        rows.append(r)
    T["10"] = save("10", rows)
    S = read("serving_time").groupby(["dataset", "method"])[["one_row_ms", "one_row_p99_ms", "batch_us_per_row"]].mean(); rows = []
    for m in ("Native", "Native + masking", "Distilled native", "Single-pass", "Median", "Median + indicator", "Iterative"):
        r = {"Method": m}
        for ds in DS:
            x = S.loc[(ds, m)]; r[ds + ", one row (ms)"] = round(x.one_row_ms, 2); r[ds + ", ratio to native"] = round(x.one_row_ms / S.loc[(ds, "Native")].one_row_ms, 1); r[ds + ", 99th percentile (ms)"] = round(x.one_row_p99_ms, 2); r[ds + ", batch (µs per row)"] = round(x.batch_us_per_row, 1)
        rows.append(r)
    T["11"] = save("11", rows)
    for n, f, keys in (("S1", "other_learners", ["dataset", "learner", "ratio"]), ("S2", "sensitivity", ["dataset", "setting"]), ("S3", "training_variants", ["dataset", "ratio"])):
        X = read(f); rows = []
        for k, g in X.groupby(keys, sort=False):
            w = wide(g); r = dict(zip([a.capitalize() for a in keys], k))
            for c in ("matched", "removed", "observed"): r["Native, " + C[c]] = round(w["Native", c].mean(), 1)
            for m in [m for m in g.method.unique() if m != "Native"]:
                for c in ("matched", "removed", "observed"): put(r, f"{m} − native, {C[c]}", diff(w, (m, c), ("Native", c)))
            rows.append(r)
        R = pd.DataFrame(rows); R["Dataset"] = pd.Categorical(R.Dataset, DS); T[n] = save(n, R.sort_values([a.capitalize() for a in keys], ascending=[True] + [a != "ratio" for a in keys[1:]], kind="stable"))
    N = read("new_gaps_other_learners"); rows = []
    for (ds, l), g in N.groupby(["dataset", "learner"], sort=False):
        w = wide(g); r = {"Dataset": ds, "Learner": l, "Native, as collected": round(w["native", "as collected"].mean(), 1), "Native, new gaps": round(w["native", "new gaps"].mean(), 1)}
        put(r, "Loss from new gaps", diff(w, ("native", "new gaps"), ("native", "as collected"))); put(r, "Masking − native, new gaps", diff(w, ("native + masking", "new gaps"), ("native", "new gaps"))); rows.append(r)
    T["S4"] = save("S4", rows)
    P = read("paper_tables"); out = []
    for r in P.itertuples():
        X = T[str(r.table)]; k = X.iloc[:, 0].astype(str) == r.row1
        if isinstance(r.row2, str) and r.row2: k &= X.iloc[:, 1].astype(str).str.lower() == str(r.row2).lower()
        x = X[k]
        if len(x) == 1 and r.column in X.columns: v = float(x[r.column].iloc[0]); out.append(dict(table=r.table, row=(r.row1 + ", " + str(r.row2)) if isinstance(r.row2, str) else r.row1, column=r.column, paper=r.value, this_repository=v, difference=round(v - r.value, 3)))
    K = pd.DataFrame(out); K.to_csv(RES / "comparison_with_paper.csv", index=False); print(len(P), "printed values,", len(K), "matched")
    print(K.assign(a=K.difference.abs()).groupby("table").a.describe()[["count", "50%", "max"]].round(3).to_string())

if __name__ == "__main__":
    main()
