#!/usr/bin/env python3
"""
run_experiment.py
Experiments on native missing-value handling in boosted trees under missingness shift.

  dose     induced mechanism of graded strength on K near-complete features;
           train under the source mechanism, serve under matched and shifted mechanisms
  real     the table's own missingness; test-time stress that only removes values
  unit     icu only: leave one ICU type out (a natural change of measurement practice)
  latency  per-row serving time of every handling pipeline
  library  dose experiment repeated with XGBoost and scikit-learn HistGradientBoosting
  sens     dose experiment at one dose with other K, rates and tree sizes
  ablation dose experiment at three doses with the training-time variants

Every experiment writes one long CSV per table into --out and resumes from it:
a seed that is already in the file is skipped, so a disconnect loses one seed at most.

Examples
  python run_experiment.py --exp dose --tables nhanes,icu,diabetes --seeds 0:10 --out out
  python run_experiment.py --exp real --seeds 0:20 --out /content/drive/MyDrive/mshift/out
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import mshift_lib as L

RATE, K = 0.4, 4
OUTCOME_DOSES = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]   # p(miss | case) / p(miss | non-case)
VALUE_DOSES = [1.0, 2.0, 4.0]                              # logistic slope on the masked value
DOSE_CELLS = [("outcome", d) for d in OUTCOME_DOSES] + [("value", d) for d in VALUE_DOSES]


def conditions(family, rate):
    return [("matched", family, rate), ("to_mcar", "mcar", rate),
            ("fully_observed", "none", 0.0), ("reversed", family + "_rev", rate)]


def audit_sets(Z, y, rng):
    """Pre-deployment audit on held-out SOURCE data: the equalised copy removes the link between
    each feature's missingness and the outcome; the thinned copy removes as many values but keeps it."""
    return [("audit_eq", L.equalise(Z, y, rng)), ("audit_thin", L.thin_like_equalise(Z, y, rng))]


class Store:
    """Append-per-seed CSV with resume."""

    def __init__(self, path, key=("seed",)):
        self.path, self.key = path, list(key)
        self.df = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
        self.done = set() if self.df.empty else set(map(tuple, self.df[self.key].drop_duplicates().to_numpy().tolist()))

    def has(self, *k):
        return tuple(k) in self.done

    def add(self, rows, *k):
        self.df = pd.concat([self.df, pd.DataFrame(rows)], ignore_index=True)
        self.df.to_csv(self.path + ".tmp", index=False)
        os.replace(self.path + ".tmp", self.path)
        self.done.add(tuple(k))


def split(tab, seed):
    X, y = tab["X"].to_numpy(), tab["y"]
    tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=seed)
    A, B = L.clip_to_train(X[tr], X[te])
    return A, B, y[tr], y[te]


# ----------------------------------------------------------------------------- dose
def exp_dose(tab, seeds, out, a, cells=DOSE_CELLS, k=K, rate=RATE, tag="dose", learner="lgbm",
             methods=L.ALL_METHODS, over=None, variant="base"):
    name = tab["name"]
    tnames, sign = L.pick_targets(tab["X"], tab["y"], k, tab["protected"])
    tc = [tab["X"].columns.get_loc(c) for c in tnames]
    st = Store(f"{out}/{tag}_{name}.csv", key=("seed", "variant", "learner"))
    print(f"[{tag}:{name}:{variant}:{learner}] induced on {tnames}", flush=True)
    t0 = time.time()
    for seed in seeds:
        if st.has(seed, variant, learner):
            continue
        A, B, ya, yb = split(tab, seed)
        mu, sd = np.nanmean(A[:, tc], axis=0), np.nanstd(A[:, tc], axis=0) + 1e-9
        rng = np.random.default_rng(seed)
        Ua, Ub = rng.random((len(ya), k)), rng.random((len(yb), k))     # common random numbers
        rows = []
        for family, dose in cells:
            Ia = Ua < L.miss_prob(family, A[:, tc], ya, rate, dose, mu, sd, sign)
            Atr = L.apply_mask(A, tc, Ia)
            models = L.fit_methods(Atr, ya, seed, np.random.default_rng(10_000 + seed), methods,
                                   learner=learner, n_jobs=a.n_jobs, over=over)
            Mtr = np.isnan(Atr)
            evals = []
            for cond, mech, r in conditions(family, rate):
                Ib = Ub < L.miss_prob(mech, B[:, tc], yb, r, dose, mu, sd, sign)
                evals.append((cond, L.apply_mask(B, tc, Ib), float(Ib.mean())))
            evals += [(c, Z, np.nan) for c, Z in audit_sets(evals[0][1], yb, np.random.default_rng(40_000 + seed))]
            for cond, Z, share in evals:
                pa = L.pattern_auroc(Mtr, ya, np.isnan(Z), yb)
                for m, pipe in models.items():
                    rows.append(dict(table=name, exp=tag, variant=variant, learner=learner, seed=seed,
                                     family=family, dose=dose, condition=cond, method=m, k=k, rate=rate,
                                     pattern_auroc=pa, induced_share=share, nan_share=float(np.isnan(Z).mean()),
                                     **L.score(yb, pipe.predict(Z))))
        st.add(rows, seed, variant, learner)
        print(f"[{tag}:{name}:{variant}:{learner}] seed {seed} done {time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------- real
def exp_real(tab, seeds, out, a, methods=L.ALL_METHODS):
    name = tab["name"]
    st = Store(f"{out}/real_{name}.csv")
    cols = np.array(tab["X"].columns)
    t0 = time.time()
    for seed in seeds:
        if st.has(seed):
            continue
        A, B, ya, yb = split(tab, seed)
        rng = np.random.default_rng(20_000 + seed)
        models = L.fit_methods(A, ya, seed, np.random.default_rng(10_000 + seed), methods, n_jobs=a.n_jobs)
        Ma = np.isnan(A)
        gap = (1 - Ma[ya == 1].mean(0)) - (1 - Ma[ya == 0].mean(0))     # observed-rate gap, cases minus non-cases
        top = np.argsort(-np.abs(gap))[:3]
        seen = Ma.mean(0) > 0.001                                      # features with gaps in training
        thin = B.copy()
        thin[(rng.random(B.shape) < 0.3) & seen[None, :]] = np.nan      # more gaps where gaps are known
        newm = B.copy()
        newm[(rng.random(B.shape) < 0.3) & ~seen[None, :]] = np.nan     # gaps where training had none
        off = B.copy()
        off[:, top] = np.nan
        conds = [("matched", B), ("more_missing", thin), ("new_missing", newm), ("panel_off", off)]
        conds += audit_sets(B, yb, np.random.default_rng(40_000 + seed))
        rows = []
        for cond, Z in conds:
            pa = L.pattern_auroc(Ma, ya, np.isnan(Z), yb)
            for m, pipe in models.items():
                rows.append(dict(table=name, exp="real", seed=seed, condition=cond, method=m, pattern_auroc=pa,
                                 panel=",".join(cols[top]), n_never_missing=int((~seen).sum()),
                                 nan_share=float(np.isnan(Z).mean()), **L.score(yb, pipe.predict(Z))))
        st.add(rows, seed)
        print(f"[real:{name}] seed {seed} done {time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------- unit
def exp_unit(tab, seeds, out, a, methods=L.ALL_METHODS):
    assert tab["group"] is not None, "unit experiment needs a table with units (icu)"
    X, y, g = tab["X"].to_numpy(), tab["y"], tab["group"]
    st = Store(f"{out}/unit_{tab['name']}.csv", key=("seed", "heldout"))
    t0 = time.time()
    for u in sorted(np.unique(g)):
        src, tgt = np.where(g != u)[0], np.where(g == u)[0]
        for seed in seeds:
            if st.has(seed, int(u)):
                continue
            tr, te = train_test_split(src, test_size=0.3, stratify=y[src], random_state=seed)
            A, B, T = L.clip_to_train(X[tr], X[te], X[tgt])
            ya, yb, yt = y[tr], y[te], y[tgt]
            rng = np.random.default_rng(30_000 + seed)
            models = L.fit_methods(A, ya, seed, np.random.default_rng(10_000 + seed), methods, n_jobs=a.n_jobs)
            Ma = np.isnan(A)
            # source test rows thinned to the target unit's observation rates (missingness part of the shift only)
            os_, ot = 1 - np.isnan(B).mean(0), 1 - np.isnan(T).mean(0)
            drop = np.clip(1 - ot / np.maximum(os_, 1e-12), 0, 1)
            Bt = B.copy()
            Bt[rng.random((len(B), 1)) < drop] = np.nan
            rate_shift = float(np.abs(np.isnan(T).mean(0) - Ma.mean(0)).mean())
            rows = []
            sets = [("in_units", B, yb), ("in_units_thinned", Bt, yb), ("heldout_unit", T, yt)]
            sets += [(c, Z, yb) for c, Z in audit_sets(B, yb, np.random.default_rng(40_000 + seed))]
            for cond, Z, yy in sets:
                pa = L.pattern_auroc(Ma, ya, np.isnan(Z), yy)
                for m, pipe in models.items():
                    rows.append(dict(table=tab["name"], exp="unit", seed=seed, heldout=int(u), condition=cond,
                                     method=m, n=len(yy), prevalence=float(yy.mean()), pattern_auroc=pa,
                                     mean_abs_rate_shift=rate_shift, **L.score(yy, pipe.predict(Z))))
            st.add(rows, seed, int(u))
        print(f"[unit] held-out unit {u} done {time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------- latency
def exp_latency(tab, seeds, out, a, methods=L.ALL_METHODS):
    name = tab["name"]
    st = Store(f"{out}/latency_{name}.csv")
    for seed in seeds:
        if st.has(seed):
            continue
        A, B, ya, yb = split(tab, seed)
        models = L.fit_methods(A, ya, seed, np.random.default_rng(10_000 + seed), methods, n_jobs=1)
        rows = [dict(table=name, exp="latency", seed=seed, method=m, n_features=A.shape[1], **L.latency(p, B))
                for m, p in models.items()]
        st.add(rows, seed)
        print(f"[latency:{name}] seed {seed} done", flush=True)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=["dose", "real", "unit", "latency", "library", "sens", "ablation"])
    ap.add_argument("--tables", default="nhanes,icu,diabetes")
    ap.add_argument("--seeds", default="0:10", help="start:stop")
    ap.add_argument("--out", default="out")
    ap.add_argument("--data", default="data")
    ap.add_argument("--n_jobs", type=int, default=2)
    ap.add_argument("--methods", default="", help="comma list; default depends on the experiment")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    s0, s1 = map(int, a.seeds.split(":"))
    seeds = range(s0, s1)
    core = ["native", "median", "iterative", "native_distill"]
    default = {"library": core, "sens": core,
               "ablation": ["native", "native_aug", "native_eq", "native_union", "native_distill_noaug", "native_distill"]}
    methods = a.methods.split(",") if a.methods else default.get(a.exp, L.ALL_METHODS)
    for name in a.tables.split(","):
        tab = L.load_table(name, a.data)
        if a.exp == "dose":
            exp_dose(tab, seeds, a.out, a, methods=methods)
        elif a.exp == "real":
            exp_real(tab, seeds, a.out, a, methods=methods)
        elif a.exp == "unit":
            if tab["group"] is not None:
                exp_unit(tab, seeds, a.out, a, methods=methods)
        elif a.exp == "latency":
            exp_latency(tab, seeds, a.out, a, methods=methods)
        elif a.exp == "library":
            cells = [("outcome", d) for d in (1.0, 0.6, 0.3)]
            for learner in ("xgb", "hgb"):
                exp_dose(tab, seeds, a.out, a, cells=cells, tag="library", learner=learner, methods=methods)
        elif a.exp == "ablation":
            exp_dose(tab, seeds, a.out, a, cells=[("outcome", d) for d in (1.0, 0.6, 0.3)], tag="ablation", methods=methods)
        elif a.exp == "sens":
            cells = [("outcome", 0.5)]
            for variant, kw in [("k2", dict(k=2)), ("k8", dict(k=8)), ("rate20", dict(rate=0.2)),
                                ("rate60", dict(rate=0.6)), ("leaves7", dict(over=dict(num_leaves=7))),
                                ("leaves63", dict(over=dict(num_leaves=63)))]:
                try:
                    exp_dose(tab, seeds, a.out, a, cells=cells, tag="sens", variant=variant, methods=methods, **kw)
                except ValueError as e:                      # table has fewer than k candidate features
                    print(f"[sens:{name}:{variant}] skipped: {e}", flush=True)


if __name__ == "__main__":
    main()
