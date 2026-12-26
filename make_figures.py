#!/usr/bin/env python3
"""
make_figures.py
Draws the result figures of the paper (Figs. 1 and 3 to 7) from the raw result CSVs, at their
printed width (6.4 in), as 600 dpi PNG and vector PDF. Fig. 2 comes from make_method_figure.py.

  python make_figures.py --out out --data data

Fig. 1 needs the NHANES I data, which the loader downloads on first use.
"""
import argparse
import glob
import os

import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
from scipy import stats

W = 6.4
HERE = "out/figures"
# settings shared with make_method_figure.py
FULL, BASE, SMALL, TICK, GREY = 7.2, 8, 7.5, 7, "#6B6B6B"
COLOR = {"native": "#C8401A", "native_distill": "#1F6FB2", "iterative": "#2B2B2B", "median": "#8A8A8A",
         "median_ind": "#8A8A8A", "linear": "#5E8C31", "native_aug": "#B07A00"}
RC = {"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7,
                     "xtick.major.width": .7, "ytick.major.width": .7, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.frameon": False,
                     "axes.titlelocation": "left", "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42}
COL = {"Native": "#C23B1A", "Median": "#8A8A8A", "Median + indicator": "#8A8A8A", "Iterative": "#222222", "Distilled native": "#1F6FB5",
       "Native + masking": "#A87400", "Single-pass": "#568B22"}
MK = {"Native": "o", "Median": "s", "Median + indicator": "P", "Iterative": "^", "Distilled native": "D", "Native + masking": "v", "Single-pass": "X"}
DS = ["NHANES I", "ICU", "Diabetes"]
DN = dict(zip(["nhanes", "icu", "diabetes"], DS))
MN = {"native": "Native", "median": "Median", "median_ind": "Median + indicator", "iterative": "Iterative",
      "linear": "Single-pass", "native_aug": "Native + masking", "native_distill": "Distilled native"}
CN = {"matched": "matched", "to_mcar": "removed", "fully_observed": "observed", "audit_eq": "equalised", "audit_thin": "thinned"}


def style():
    plt.rcParams.update(RC)


def load(out, tag):
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{out}/{tag}_*.csv"))], ignore_index=True)
    return d.assign(dataset=d.table.map(DN), method=d.method.map(MN))


def dose_long(out):
    """Dose experiment and the datasets' own missingness in one long frame, Brier score in points."""
    D = load(out, "dose").assign(kind=lambda d: d.family.map({"outcome": "ratio", "value": "slope"}), value=lambda d: d.dose)
    R = load(out, "real").assign(kind="own", value=0.0)
    A = pd.concat([D, R], ignore_index=True)
    A = A[A.condition.isin(CN)]
    A = A.assign(condition=A.condition.map(CN), brier=A.brier * 1000)
    pa = A[A.condition == "matched"].groupby(["dataset", "kind", "value", "seed"]).pattern_auroc.first().rename("pattern")
    return A.join(pa, on=["dataset", "kind", "value", "seed"])


def differences(out):
    """Difference to native handling with its 95% interval, per serving condition and per held-out ICU unit."""
    rows = []

    def add(d, key, names, panel):
        for k, lab in names.items():
            w = d[d[key] == k].pivot(index="seed", columns="method", values="brier") * 1000
            for m in ["Median", "Iterative", "Native + masking", "Distilled native"]:
                x = w[m] - w["Native"]
                rows.append(dict(panel=panel, row=lab, method=m, diff=x.mean(), lo=x.mean() - ci(x), hi=x.mean() + ci(x)))
    R, U = load(out, "real"), load(out, "unit")
    for ds in DS:
        add(R[R.dataset == ds], "condition", {"matched": "As collected", "more_missing": "More gaps", "new_missing": "New gaps", "panel_off": "Panel off"}, ds)
    add(U[U.condition == "heldout_unit"], "heldout", {1: "Coronary care", 2: "Cardiac surgery recovery", 3: "Medical", 4: "Surgical"}, "ICU units")
    return pd.DataFrame(rows)


def patterns(data_dir, seed=0, dose=0.5, n_show=22):
    """Missing or observed, for the same NHANES test patients under each serving condition and audit set."""
    import mshift_lib as L
    from sklearn.model_selection import train_test_split
    tab = L.load_table("nhanes", data_dir)
    X, y = tab["X"].to_numpy(), tab["y"]
    names, sign = L.pick_targets(tab["X"], y, 4, tab["protected"])
    tc = [tab["X"].columns.get_loc(c) for c in names]
    tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=seed)
    A, B = L.clip_to_train(X[tr], X[te])
    ya, yb = y[tr], y[te]
    rng = np.random.default_rng(seed)
    rng.random((len(ya), 4))
    Ub = rng.random((len(yb), 4))
    mu, sd = np.nanmean(A[:, tc], axis=0), np.nanstd(A[:, tc], axis=0) + 1e-9
    mk = lambda mech, r=0.4: L.apply_mask(B, tc, Ub < L.miss_prob(mech, B[:, tc], yb, r, dose, mu, sd, sign))
    matched, a = mk("outcome"), np.random.default_rng(40_000 + seed)
    sets = {"Matched": matched, "Link removed": mk("mcar"), "Fully observed": mk("none", 0.0), "Link reversed": mk("outcome_rev"),
            "Equalised": L.equalise(matched, yb, a), "Thinned": L.thin_like_equalise(matched, yb, a)}
    pick = np.random.default_rng(3)
    ids = {v: pick.choice(np.where(yb == v)[0], n_show, replace=False) for v in (0, 1)}
    label = {"systolic_blood_pressure": "systolic blood pressure", "pulse_pressure": "pulse pressure", "serum_cholesterol": "cholesterol",
             "physical_activity": "physical activity"}
    return pd.DataFrame([dict(condition=c, outcome=v, patient=i, feature=label.get(names[k], names[k].replace("_", " ")),
                              missing=int(np.isnan(Z[p, tc[k]])), rate=float(np.isnan(Z[yb == v][:, tc]).mean()))
                         for c, Z in sets.items() for v in (0, 1) for i, p in enumerate(ids[v]) for k in range(4)])

def save(fig, name):
    fig.savefig(f"{HERE}/{name}", facecolor="white")
    fig.savefig(f"{HERE}/{name}".replace(".png", ".pdf"), facecolor="white")
    print("saved", name)

def ci(v):
    v = np.asarray(v, float); return stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0

def letter(fig, x, y, a, text):
    fig.text(x, y, a, weight="bold", size=9, va="top"); fig.text(x + .025, y, text, size=8, va="top")

def fig1(data):
    P = patterns(data); names = list(dict.fromkeys(P.condition)); feats = list(dict.fromkeys(P.feature))
    fig = plt.figure(figsize=(W, 3.7)); x0, w, gap = .118, .113, .032
    xs = [x0 + k * (w + gap) + (.028 if k > 3 else 0) for k in range(6)]
    for k, c in enumerate(names):
        g = P[P.condition == c]
        for r, (yv, y0) in enumerate(((0, .535), (1, .205))):
            q = g[g.outcome == yv]; M = q.pivot(index="patient", columns="feature", values="missing")[feats].values
            ax = fig.add_axes([xs[k], y0, w, .265]); ax.set_xlim(0, 4); ax.set_ylim(len(M), 0); ax.axis("off")
            for i in range(len(M)):
                for j in range(4): ax.add_patch(plt.Rectangle((j + .06, i + .1), .88, .8, fc="#3A3A3A" if M[i, j] else "#E4E4E4", ec="none"))
            fig.text(xs[k] + w / 2, y0 - .012, f"{q['rate'].iloc[0]:.0%} missing", ha="center", va="top", size=7, color="#444444")
        fig.text(xs[k] + w / 2, .815, c, ha="center", va="bottom", size=8)
    for y, t in ((.6675, "Patients who\nsurvived"), (.3375, "Patients who\ndied")): fig.text(.004, y, t, va="center", size=8)
    for a, b, t in ((0, 3, "Serving conditions"), (4, 5, "Audit sets")):
        fig.add_artist(Line2D([xs[a], xs[b] + w], [.885, .885], color="#777777", lw=.7)); fig.text((xs[a] + xs[b] + w) / 2, .90, t, ha="center", va="bottom", size=8, weight="bold")
    fig.text(xs[0], .125, "Columns in each block, left to right: " + ", ".join(feats) + ".", size=7, color="#444444", va="top")
    for x, c, t in ((xs[0], "#E4E4E4", "observed"), (xs[0] + .115, "#3A3A3A", "missing")):
        fig.add_artist(plt.Rectangle((x, .018), .0135, .025, fc=c, ec="none", transform=fig.transFigure)); fig.text(x + .02, .030, t, size=7.5, va="center")
    save(fig, "fig1_design.png")

def curves(R, name, specs, methods, ylab, dotted=None, zero=False, share=True):
    fig, axs = plt.subplots(2, 3, figsize=(W, 4.5), sharex=True, sharey="col" if share else False)
    fig.subplots_adjust(left=.092, right=.985, top=.90, bottom=.165, wspace=.24, hspace=.30)
    for r, (cond, metric, a, ttl) in enumerate(specs):
        for c, ds in enumerate(DS):
            ax = axs[r, c]; q = R[(R.dataset == ds) & (R.kind == "ratio")]
            if zero: ax.axhline(0, color="#BBBBBB", lw=.7, zorder=0)
            for m in methods:
                g = q[(q.method == m) & (q.condition == cond)].groupby("value")[metric]; mu = g.mean().sort_index(ascending=False); e = g.apply(ci).loc[mu.index]
                ax.fill_between(mu.index, mu - e, mu + e, color=COL[m], alpha=.18, lw=0)
                ax.plot(mu.index, mu, color=COL[m], marker=MK[m], ms=3.6, lw=1.6 if m == "Native" else 1.2, zorder=4 if m == "Native" else 3)
            if dotted:
                mu = q[(q.method == "Native") & (q.condition == "matched")].groupby("value")[metric].mean().sort_index(ascending=False)
                ax.plot(mu.index, mu, color=COL["Native"], ls=(0, (1.2, 1.6)), lw=1.4, zorder=2)
            ax.set_xlim(1.04, .26); ax.set_xticks([1, .8, .6, .4]); ax.margins(y=.06); 
            if r == 0: ax.set_title(ds, pad=4)
            if c == 0: ax.set_ylabel(ylab[r])
        letter(fig, .008, .985 if r == 0 else .528, a, ttl)
    fig.supxlabel("Missing rate in cases divided by missing rate in non-cases (stronger link to the right)", size=8, y=.073)
    h = [Line2D([], [], color=COL[m], marker=MK[m], ms=4, lw=1.4, label=m) for m in methods]
    if dotted: h.append(Line2D([], [], color=COL["Native"], ls=(0, (1.2, 1.6)), lw=1.4, label=dotted))
    fig.legend(handles=h, loc="lower center", ncols=len(h), bbox_to_anchor=(.52, -.004), handlelength=2.2, columnspacing=1.4)
    save(fig, name)

def configs(R):
    """One row per configuration: alarms, debts and whether it breaks by the paper's rule."""
    rows = []
    for (ds, k, v), g in R.groupby(["dataset", "kind", "value"]):
        b = g.pivot_table(index="seed", columns=["method", "condition"], values="brier")
        d = lambda c: b["Native", c] - b["Iterative", c]
        def beats(m, c): x = b["Native", c] - b[m, c]; return x.mean() > 1 and (x > 0).mean() >= .8
        row = dict(dataset=ds, kind=k, value=v, pattern=g.pattern.mean(), dividend=-d("matched").mean(), gap=d("equalised").mean(), debt_own=d("matched").mean())
        nl, il = (b[m, "equalised"] - b[m, "thinned"] for m in ("Native", "Iterative")); row.update(excess=(nl - il).mean(), drop=nl.mean())
        if k != "own":
            row.update(debt_removed=d("removed").mean(), debt_observed=d("observed").mean(),
                       breaks=not any(beats(m, "matched") for m in ("Median", "Iterative")) and any(beats(m, c) for m in ("Median", "Iterative") for c in ("removed", "observed")))
        rows.append(row)
    return pd.DataFrame(rows)

def fig5(R):
    C = configs(R); Q = C[C.kind != "own"]; own = C[C.kind == "own"]  # debt unknown, drawn at 0
    mk = dict(zip(DS, ("o", "^", "s")))
    fig, axs = plt.subplots(2, 3, figsize=(W, 4.7), sharex="col", sharey="row"); fig.subplots_adjust(left=.092, right=.985, top=.93, bottom=.20, wspace=.10, hspace=.36)
    for c, (al, lab) in enumerate((("pattern", "Pattern informativeness\n(AUROC)"), ("dividend", "Missingness dividend\n(Brier points)"), ("gap", "Audit gap\n(Brier points)"))):
        for r, y in enumerate(("debt_removed", "debt_observed")):
            ax = axs[r, c]; ax.axhline(0, color="#BBBBBB", lw=.7, zorder=0)
            for ds in DS:
                for kd, col in (("ratio", COL["Native"]), ("slope", "#8A8A8A")):
                    q = Q[(Q.dataset == ds) & (Q.kind == kd)]; ax.scatter(q[al], q[y], marker=mk[ds], s=17, color=col, alpha=.85, lw=0, zorder=3)
                if r == 1: o = own[own.dataset == ds]; ax.scatter(o[al], 0 * o[al], marker=mk[ds], s=34, facecolor="none", edgecolor=COL["Distilled native"], lw=1.2, zorder=4)
            ax.margins(.07)
        axs[1, c].set_xlabel(lab)
    for r in (0, 1): axs[r, 0].set_ylabel("Debt (Brier points)")
    letter(fig, .008, .99, "a", "After the link is removed"); letter(fig, .008, .567, "b", "Under full observation")
    h = [Line2D([], [], ls="", marker=mk[d], color="#555555", ms=4.5, label=d) for d in DS]
    h += [Line2D([], [], ls="", marker="o", color=COL["Native"], ms=4.5, label="outcome-linked"), Line2D([], [], ls="", marker="o", color="#8A8A8A", ms=4.5, label="value-linked"),
          Line2D([], [], ls="", marker="o", mfc="none", mec=COL["Distilled native"], mew=1.2, ms=5.5, label="dataset’s own missingness")]
    fig.legend(handles=h, loc="lower center", ncols=6, bbox_to_anchor=(.52, -.004), handletextpad=.2, columnspacing=1.1); save(fig, "fig5_alarms.png")

def fig6(T):
    M = ["Median", "Iterative", "Native + masking", "Distilled native"]
    fig, axs = plt.subplots(1, 4, figsize=(W, 3.35), gridspec_kw=dict(width_ratios=[1.15, 1, 1, 1.25])); fig.subplots_adjust(left=.108, right=.99, top=.90, bottom=.235, wspace=.13)
    fig.subplots_adjust(wspace=.16)
    for k, (ax, ds) in enumerate(zip(axs, DS + ["ICU units"])):
        q = T[T.panel == ds]; rows = list(dict.fromkeys(q.row)); ax.axvline(0, color=COL["Native"], lw=1.1, zorder=1)
        for i, rw in enumerate(rows):
            if i % 2 == 0: ax.axhspan(i - .5, i + .5, color="#F4F4F4", lw=0, zorder=0)
            for j, m in enumerate(M):
                z = q[(q.row == rw) & (q.method == m)].iloc[0]; y = i + (j - 1.5) * .19
                ax.plot([z.lo, z.hi], [y, y], color=COL[m], lw=1.2, zorder=3); ax.plot(z["diff"], y, marker=MK[m], color=COL[m], ms=3.6, ls="", zorder=4)
        ax.set_ylim(len(rows) - .5, -.5); ax.margins(x=.06); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False); ax.set_yticks(range(len(rows)))
        short = {"Cardiac surgery recovery": "Cardiac\nsurgery\nrecovery", "Coronary care": "Coronary\ncare", "As collected": "As collected"}
        if k in (0, 3): ax.set_yticklabels([short.get(r, r) for r in rows], size=7.5)
        else: ax.set_yticklabels([])
        ax.set_title("Held-out ICU unit" if k == 3 else ds, pad=5)
    p = axs[3].get_position(); axs[3].set_position([p.x0 + .066, p.y0, p.width - .066, p.height])
    fig.supxlabel("Brier difference to native handling (points); left of the line is better than native", size=8, y=.10)
    fig.legend(handles=[Line2D([], [], color=COL[m], marker=MK[m], ms=4, lw=1.2, label=m) for m in M], loc="lower center", ncols=4, bbox_to_anchor=(.53, -.005)); save(fig, "fig6_own_missingness.png")

def fig7(R, LAT):
    M = ["Native", "Native + masking", "Distilled native", "Single-pass", "Median", "Median + indicator", "Iterative"]
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.95)); fig.subplots_adjust(left=.08, right=.985, top=.91, bottom=.305, wspace=.2)
    for ax, ds in zip(axs, DS):
        q = R[(R.dataset == ds) & (R.kind == "ratio") & (R.value == .5)].pivot_table(index="seed", columns=["method", "condition"], values="brier")
        for m in M:
            L = (q[m, "removed"] + q[m, "observed"]) / 2 - q["Native", "matched"]; t = LAT[(LAT.dataset == ds) & (LAT.method == m)].b1_p50_ms.mean()
            ax.errorbar(t, L.mean(), yerr=ci(L), color=COL[m], marker=MK[m], ms=5.2, lw=1, mfc="white" if m == "Median + indicator" else COL[m], mew=1)
        ax.set_xscale("log"); ax.set_xlim(.34, 14); ax.set_xticks([.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"]); ax.xaxis.set_minor_formatter(NullFormatter()); ax.set_ylim(0, None); ax.margins(y=.1); ax.set_title(ds, pad=4)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.04)
    axs[0].set_ylabel("Brier loss after shift (points)"); fig.supxlabel("Median serving time for one row (ms, log scale)", size=8, y=.165)
    fig.legend(handles=[Line2D([], [], color=COL[m], marker=MK[m], ms=5, ls="", mfc="white" if m == "Median + indicator" else COL[m], label=m) for m in M], loc="lower center", ncols=4,
               bbox_to_anchor=(.53, -.012), handletextpad=.3, columnspacing=1.6); save(fig, "fig7_cost.png")

def main():
    global HERE
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    ap.add_argument("--data", default="data")
    a = ap.parse_args()
    HERE = f"{a.out}/figures"
    os.makedirs(HERE, exist_ok=True)
    style()
    R, four = dose_long(a.out), ["Native", "Median", "Iterative", "Distilled native"]
    fig1(a.data)
    curves(R, "fig3_dose_response.png", [("removed", "brier", "a", "After the link is removed"), ("observed", "brier", "b", "Features fully observed")],
           four, ["Brier score (points)"] * 2, dotted="Native, validated")
    curves(R, "fig4_calibration.png", [("observed", "citl", "a", "Mean predicted minus observed risk"), ("observed", "ece", "b", "Expected calibration error")],
           four, ["Risk difference", "Calibration error"], zero=True, share=False)
    fig5(R)
    fig6(differences(a.out))
    fig7(R, load(a.out, "latency"))


if __name__ == "__main__":
    main()
