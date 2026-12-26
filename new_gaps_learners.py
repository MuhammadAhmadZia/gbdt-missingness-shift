#!/usr/bin/env python3
"""
new_gaps_learners.py
New gaps in features that were complete in training, with three learners (Supplementary Table S4),
and how each learner scores a missing age when age had no gaps in training.

Same splits, gaps, masked copies and learner settings as run_experiment.py, so the LightGBM rows are
those of the 'real' experiment. Resumable like the other experiments.

  python new_gaps_learners.py --seeds 0:20 --out out --data data
"""
import argparse
import os
import time

import numpy as np

import mshift_lib as L
from run_experiment import Store, split

LEARNERS = {"lgbm": "LightGBM", "xgb": "XGBoost", "hgb": "HistGradientBoosting"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default="nhanes,icu")
    ap.add_argument("--seeds", default="0:20", help="start:stop")
    ap.add_argument("--out", default="out")
    ap.add_argument("--data", default="data")
    ap.add_argument("--n_jobs", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    s0, s1 = map(int, a.seeds.split(":"))
    for name in a.tables.split(","):
        tab, t0 = L.load_table(name, a.data), time.time()
        st, za = Store(f"{a.out}/newgaps_{name}.csv"), Store(f"{a.out}/missingage_{name}.csv")
        for seed in range(s0, s1):
            if st.has(seed):
                continue
            A, B, ya, yb = split(tab, seed)
            seen = np.isnan(A).mean(0) > 0.001                                # features with gaps in training
            rng = np.random.default_rng(20_000 + seed)
            rng.random(B.shape)                                               # the draw of the 'more gaps' condition
            G = B.copy()
            G[(rng.random(B.shape) < 0.3) & ~seen[None, :]] = np.nan
            rows, zero = [], []
            for lr in LEARNERS:
                r = np.random.default_rng(10_000 + seed)
                r.choice(len(A), size=min(len(A), 4000), replace=False)       # the draw of the iterative imputer
                for m, pipe in L.fit_methods(A, ya, seed, r, ["native", "native_aug"], learner=lr, n_jobs=a.n_jobs).items():
                    for cond, Z in [("matched", B), ("new_missing", G)]:
                        rows.append(dict(table=name, exp="newgaps", seed=seed, learner=lr, method=m, condition=cond,
                                         n_never_missing=int((~seen).sum()), **L.score(yb, pipe.predict(Z))))
                    if m == "native" and name == "nhanes":
                        j = tab["X"].columns.get_loc("age")

                        def put(v):
                            Z = B.copy()
                            Z[:, j] = v
                            return pipe.predict(Z)
                        p = put(np.nan)
                        zero.append(dict(seed=seed, learner=lr, mean_risk=float(pipe.predict(B).mean()), mean_risk_age_missing=float(p.mean()),
                                         max_diff_to_age_zero=float(np.abs(p - put(0.0)).max()),
                                         max_diff_to_age_above_max=float(np.abs(p - put(np.nanmax(A[:, j]) + 1)).max())))
            st.add(rows, seed)
            if zero:
                za.add(zero, seed)
            print(f"[newgaps:{name}] seed {seed} done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
