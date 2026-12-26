#!/usr/bin/env python3
"""
EXPLORATORY follow-up to smoke_missingness_shift.py (keep both files together).

Check 1  Breaking point: how informative must missingness be before native GBDT
         handling is beaten by a mask-blind baseline once that link disappears?
Check 2  Reality: how informative is the REAL missingness in open health tables?
Informativeness = test AUROC of a logistic regression that sees ONLY the
missing/observed flags.

RULES FIXED BEFORE RESULTS
  "beats"        smoke-test rule: mean paired Brier gain > 0.001 and wins in >= 80% of seeds
  break at dose  native NOT beaten when matched, but median or iterative beats it under
                 to_mcar or fully_observed. "reversed" is reported, not used (too extreme).
                 median_ind is excluded as a challenger: it uses the mask as well.
  breaking point lowest dose from which every stronger dose also breaks
  GO             real informativeness >= breaking point on at least one table (same table)
  STOP           otherwise
Secondary (not in the rule): direct stress of the REAL missingness, test rows only
  equalised      values deleted so each column's observed rate is equal in both classes
  panel_off      the 3 columns with the most informative flags are never measured

Usage: python check_breaking_point.py --table nhanes|icu|diabetes   (then --summarise)
"""
import argparse, io, json, os, tarfile, time, urllib.request, warnings, zipfile
from types import SimpleNamespace
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
import smoke_missingness_shift as S

warnings.filterwarnings("ignore")
DOSES = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]   # p(miss | died) / p(miss | survived)
RATE, K, SEEDS, CAP = 0.4, 4, 5, 15000
CONDS = [("matched", "outcome"), ("to_mcar", "mcar"), ("reversed", "outcome_rev"), ("fully_observed", "none")]
CHALLENGERS, PLAUSIBLE = ["median", "iterative"], ["to_mcar", "fully_observed"]
ARGS = SimpleNamespace(no_iterative=False, iter_fit_rows=4000, aug_p=0.2)
PN = "https://physionet.org/files/challenge-2012/1.0.0/"
UCI = "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"


def get(url, path):
    if not os.path.exists(path):
        urllib.request.urlretrieve(url, path + ".part"); os.replace(path + ".part", path)
    return path


def load_icu(d):
    cache = f"{d}/icu.csv.gz"
    if not os.path.exists(cache):
        rows = []
        for s in "abc":
            out = pd.read_csv(get(f"{PN}Outcomes-{s}.txt", f"{d}/Outcomes-{s}.txt")).set_index("RecordID")["In-hospital_death"]
            with tarfile.open(get(f"{PN}set-{s}.tar.gz", f"{d}/set-{s}.tar.gz")) as t:
                for m in t:                                   # read in memory, nothing extracted
                    if not (m.isfile() and m.name.endswith(".txt")): continue
                    f = pd.read_csv(io.BytesIO(t.extractfile(m).read()))
                    rid = int(f.loc[f.Parameter == "RecordID", "Value"].iloc[0])
                    f = f[(f.Parameter != "RecordID") & (f.Value >= 0)]
                    f = f[~((f.Parameter == "Temp") & (f.Value < 20))]
                    r = f.groupby("Parameter").Value.mean().to_dict()   # 48 h mean per variable
                    r["y"] = out.get(rid, np.nan); rows.append(r)
        pd.DataFrame(rows).to_csv(cache, index=False)
    X = pd.read_csv(cache).dropna(subset=["y"])
    y = X.pop("y").astype(int).to_numpy()
    return X, y, {"Age", "Gender", "ICUType"}


def load_diabetes(d):
    z = zipfile.ZipFile(get(UCI, f"{d}/diabetes.zip"))
    D = pd.read_csv(z.open([n for n in z.namelist() if n.endswith("diabetic_data.csv")][0]),
                    na_values=["?"], keep_default_na=False, low_memory=False)
    D = D.sort_values("encounter_id").drop_duplicates("patient_nbr")            # first encounter only
    D = D[~D.discharge_disposition_id.isin([11, 13, 14, 19, 20, 21])]           # died / hospice
    y = (D.readmitted == "<30").astype(int).to_numpy()
    X = pd.DataFrame(index=D.index)
    for c in ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
              "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]:
        X[c] = D[c].astype(float)
    band = lambda s: s.str.extract(r"(\d+)")[0].astype(float)
    X["age"], X["weight"] = band(D.age), band(D.weight)
    X["A1C"] = D.A1Cresult.map({"Norm": 0, ">7": 1, ">8": 2})                    # "None" = not tested
    X["glucose"] = D.max_glu_serum.map({"Norm": 0, ">200": 1, ">300": 2})
    X["insulin"] = D.insulin.map({"No": 0, "Down": 1, "Steady": 2, "Up": 3})
    X["male"] = D.gender.map({"Male": 1, "Female": 0})
    X["change"], X["diabetesMed"] = (D.change == "Ch") * 1.0, (D.diabetesMed == "Yes") * 1.0
    X["emergency_adm"] = D.admission_type_id.where(~D.admission_type_id.isin([5, 6, 8])).eq(1) * 1.0
    X.loc[D.admission_type_id.isin([5, 6, 8]), "emergency_adm"] = np.nan
    X["to_home"] = (D.discharge_disposition_id == 1) * 1.0
    for c in ["race", "payer_code", "medical_specialty"]:
        X[c] = D[c].map(D[c].value_counts(normalize=True))                      # frequency code, NaN kept
    return X, y, {"age", "male"}


def load(name):
    d = "check_data"; os.makedirs(d, exist_ok=True)
    if name == "nhanes":
        X, y, src = S.load_data("smoke_data", False); prot = S.PROTECTED
    else:
        X, y, prot = {"icu": load_icu, "diabetes": load_diabetes}[name](d)
    X = X.astype(float).reset_index(drop=True)
    X = X.clip(X.quantile(.001), X.quantile(.999), axis=1)
    if len(y) > CAP:
        i, _ = train_test_split(np.arange(len(y)), train_size=CAP, stratify=y, random_state=0)
        X, y = X.iloc[i].reset_index(drop=True), y[i]
    return X, y, prot


def pattern_auc(Mtr, ytr, Mte, yte):
    keep = (Mtr.mean(0) > .001) & (Mtr.mean(0) < .999)
    if not keep.any(): return 0.5
    m = LogisticRegression(max_iter=1000).fit(Mtr[:, keep] * 1.0, ytr)
    return roc_auc_score(yte, m.decision_function(Mte[:, keep] * 1.0))


def run(name, out):
    t0 = time.time()
    Xdf, y, prot = load(name)
    S.PROTECTED = prot
    names, sign, _ = S.pick_target_features(Xdf, y, K)
    tc = [Xdf.columns.get_loc(c) for c in names]
    X = Xdf.to_numpy()
    miss = Xdf.isna().mean()
    print(f"[{name}] rows={len(y)} feats={X.shape[1]} prev={y.mean():.3f} NaN={np.isnan(X).mean():.3f} induced on {names}", flush=True)
    dose_rows, real_rows = [], []
    for seed in range(SEEDS):
        tr, te = train_test_split(np.arange(len(y)), test_size=.3, stratify=y, random_state=seed)
        A, B, ya, yb = X[tr], X[te], y[tr], y[te]
        Ma, Mb = np.isnan(A), np.isnan(B)

        # ---- check 2: real missingness, untouched, then stressed at test time
        rng = np.random.default_rng(1000 + seed)
        models = S.fit_all(A, ya, seed, ARGS, rng)
        o1, o0 = 1 - Ma[ya == 1].mean(0), 1 - Ma[ya == 0].mean(0)
        lo = np.minimum(o1, o0)
        dele = np.where(yb[:, None] == 1, 1 - lo / np.maximum(o1, 1e-9), 1 - lo / np.maximum(o0, 1e-9))
        top = np.argsort(-np.abs(o1 - o0))[:3]                    # |flag AUROC - .5| = |o1 - o0| / 2
        E = B.copy(); E[rng.random(B.shape) < dele] = np.nan
        P = B.copy(); P[:, top] = np.nan
        for cond, Z in [("matched", B), ("equalised", E), ("panel_off", P)]:
            pa = pattern_auc(Ma, ya, np.isnan(Z), yb)
            for m, fn in models.items():
                real_rows.append(dict(table=name, seed=seed, condition=cond, method=m, pattern_auroc=pa,
                                      panel=",".join(Xdf.columns[top]), **S.score(yb, fn(Z))))

        # ---- check 1: dose response with an induced outcome link
        rng = np.random.default_rng(seed)
        Ua, Ub = rng.random((len(tr), K)), rng.random((len(te), K))
        for ratio in DOSES:
            S.OUTCOME_RATIO = ratio
            mk = lambda mech, Z, yy, U: U < S.miss_prob(mech, Z[:, tc], yy, 0 if mech == "none" else RATE, 0, 0, 1, sign)
            Ia, Ib = mk("outcome", A, ya, Ua), mk("outcome", B, yb, Ub)
            pa = pattern_auc(Ia, ya, Ib, yb)
            models = S.fit_all(S.apply_mask(A, tc, Ia), ya, seed, ARGS, np.random.default_rng(seed))
            for cond, mech in CONDS:
                Z = S.apply_mask(B, tc, mk(mech, B, yb, Ub))
                for m, fn in models.items():
                    dose_rows.append(dict(table=name, seed=seed, ratio=ratio, condition=cond, method=m,
                                          pattern_auroc=pa, **S.score(yb, fn(Z))))
        pd.DataFrame(dose_rows).to_csv(f"{out}/{name}_dose.csv", index=False)
        pd.DataFrame(real_rows).to_csv(f"{out}/{name}_real.csv", index=False)
        print(f"[{name}] seed {seed} done {time.time()-t0:.0f}s", flush=True)


def summarise(out):
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    res = {}
    for name in ["nhanes", "icu", "diabetes"]:
        if not os.path.exists(f"{out}/{name}_dose.csv"): continue
        D, R = pd.read_csv(f"{out}/{name}_dose.csv"), pd.read_csv(f"{out}/{name}_real.csv")
        print(f"\n================ {name} ================  seeds={D.seed.nunique()}")
        tab, broke = [], {}
        for ratio in DOSES:
            W = D[D.ratio == ratio].pivot_table(index=["condition", "seed"], columns="method", values="brier")
            b = lambda c, m: S.beats(W.loc[c][m].to_numpy(), W.loc[c]["native"].to_numpy())
            matched = [m for m in CHALLENGERS if b("matched", m)]
            flip = [f"{c}:{m}" for c in PLAUSIBLE for m in CHALLENGERS if b(c, m)]
            broke[ratio] = bool(flip and not matched)
            row = dict(ratio=ratio, pattern_auroc=D[D.ratio == ratio].pattern_auroc.mean())
            for c, _ in CONDS:
                row[f"{c}: iter gain"] = (W.loc[c]["native"] - W.loc[c]["iterative"]).mean()
            row.update(matched_losers=",".join(matched), break_=broke[ratio], flips=",".join(flip),
                       fix_helps=",".join(c for c in PLAUSIBLE if b(c, "native_aug")))
            tab.append(row)
        T = pd.DataFrame(tab); print(T.round(4).to_string(index=False))
        bp = None
        for r in reversed(DOSES):                                  # strongest to weakest
            if not broke[r]: break
            bp = float(T.loc[T.ratio == r, "pattern_auroc"].iloc[0])
        real = R[R.condition == "matched"].groupby("seed").pattern_auroc.first()
        print(f"breaking point = {bp}   real informativeness = {real.mean():.3f} (sd {real.std():.3f})")
        print("real-missingness stress; panel_off =", R.panel.value_counts().index[0])
        print(R.groupby("condition").pattern_auroc.mean().round(3).to_dict())
        for met in ["brier", "ece", "auroc"]:
            print(met.upper()); print(R.pivot_table(index="method", columns="condition", values=met).round(4).to_string())
        W = R.pivot_table(index=["condition", "seed"], columns="method", values="brier")
        rb = {c: [m for m in CHALLENGERS + ["native_aug"] if S.beats(W.loc[c][m].to_numpy(), W.loc[c]["native"].to_numpy())]
              for c in ["matched", "equalised", "panel_off"]}
        print("beats native on real missingness:", rb)
        res[name] = dict(breaking_point=bp, real_informativeness=float(real.mean()),
                         reaches=bool(bp is not None and real.mean() >= bp), real_stress_beats_native=rb)
    res["VERDICT"] = "GO" if any(v["reaches"] for v in res.values()) else "STOP"
    json.dump(res, open(f"{out}/check_verdict.json", "w"), indent=2)
    print("\n", json.dumps(res, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--table"); p.add_argument("--summarise", action="store_true")
    p.add_argument("--out", default="check_out"); a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.table: run(a.table, a.out)
    if a.summarise: summarise(a.out)
