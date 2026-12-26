#!/usr/bin/env python3
"""
make_method_figure.py
Draws the methodology diagram (Figure 2): how data move through the study, through the six
direct handling methods, and through the distilled native model. A schematic: it holds no results.

  python make_method_figure.py --out out
"""
import argparse, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch
from make_figures import style, BASE, SMALL, TICK, COLOR, GREY, FULL

OBS, MISS = "#E4E4E4", "#3A3A3A"
FILL = ["#E9B65C", "#F3D49B", "#D99A2B", "#EFC57C"]          # filled-in values, shades = different values
H = 6.15


def fig_method():
    fig = plt.figure(figsize=(FULL, H)); ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, FULL); ax.set_ylim(0, H); ax.axis("off")

    def grid(x, y, M, c=0.085, gap=0.012, outline=False):
        """matrix with its top-left corner at (x, y); codes 0 observed, 1 missing, 2+ filled, 9 flag off, 8 flag on"""
        for i, r in enumerate(M):
            for j, v in enumerate(r):
                col = OBS if v == 0 else MISS if v in (1, 8) else "white" if v == 9 else FILL[int(v) - 2]
                ax.add_patch(Rectangle((x + j * c, y - (i + 1) * c), c - gap, c - gap, fc=col,
                                       ec=MISS if v in (8, 9) else "none", lw=0.5))
        return x + len(M[0]) * c, y - len(M) * c / 2                       # right edge, mid height

    def arrow(x0, y0, x1, y1, col="black", rad=0, lw=0.9, ls="-"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=lw, color=col, ls=ls,
                                     shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))

    def trees(x, y, col, n=3, s=0.13):
        """n small trees, centred at height y, first one at x; returns the right edge"""
        for k in range(n):
            cx, top = x + s * 0.75 + k * s * 1.92, y + s
            L, R = (cx - s * .55, y), (cx + s * .55, y)
            leaves = [(cx - s * .82, y - s), (cx - s * .28, y - s), (cx + s * .28, y - s), (cx + s * .82, y - s)]
            for a, b in [((cx, top), L), ((cx, top), R), (L, leaves[0]), (L, leaves[1]), (R, leaves[2]), (R, leaves[3])]:
                ax.plot(*zip(a, b), color=col, lw=0.8, solid_capstyle="round", zorder=2)
            for p, r in [((cx, top), .021), (L, .019), (R, .019)] + [(l, .017) for l in leaves]:
                ax.add_patch(Circle(p, r, fc=col, ec="none", zorder=3))
        return x + s * 1.5 + (n - 1) * s * 1.92

    def txt(x, y, s, size=SMALL, col="black", ha="center", va="center", **k):
        ax.text(x, y, s, fontsize=size, color=col, ha=ha, va=va, linespacing=1.15, **k)

    X = np.array([[0, 1, 0, 0, 1], [1, 0, 0, 0, 0], [0, 0, 1, 0, 1], [0, 1, 0, 0, 0]])
    one = lambda M: M[:1]
    med = np.where(X == 1, np.array([4, 2, 5, 3, 3]), 0)     # one median per feature
    var = X.copy(); var[X == 1] = [2, 3, 4, 5, 3, 4]
    flags = np.where(X == 1, 8, 9)
    XM = X.copy(); XM[[0, 1, 2, 3, 3], [0, 3, 1, 2, 4]] = 1
    varM = XM.copy(); varM[XM == 1] = np.resize([2, 4, 3, 5, 3, 2, 4], (XM == 1).sum())

    # ------------------------------------------------------------------ a, the study
    y = 5.50
    txt(0.05, 6.03, "a", BASE + 1, ha="left", fontweight="bold"); txt(0.25, 6.03, "Study", BASE, ha="left")
    c = 0.085
    rs = np.random.default_rng(4)
    T = (rs.random((7, 6)) < 0.12).astype(int)
    r, _ = grid(0.25, y + 0.30, T); txt(0.25 + 3 * c, y - 0.40, "health table", va="top")
    # split
    ax.plot([r + .06, r + .20], [y, y], color="black", lw=.9); ax.plot([r + .20] * 2, [y - .20, y + .22], color="black", lw=.9)
    xt = r + .42
    arrow(r + .20, y + .22, xt - .04, y + .22); arrow(r + .20, y - .20, xt - .04, y - .20)
    txt(xt - .10, y + .36, "70%", TICK, GREY, ha="right"); txt(xt - .10, y - .33, "30%", TICK, GREY, ha="right")
    r1, _ = grid(xt, y + .22 + 2 * c, T[:4]); r2, _ = grid(xt, y - .20 + 1.5 * c, T[4:])
    txt((xt + r1) / 2, y - .40, "train, test", va="top")
    # hide
    xh = 2.45
    arrow(r1 + .06, y + .22, xh - .06, y + .22); arrow(r1 + .06, y - .20, 4.30, y - .20)
    txt((r1 + xh) / 2, y + .27, "hide values", TICK, GREY, va="bottom")
    H1 = T[:4].copy(); H1[:2, :4] = [[1, 0, 1, 1], [1, 1, 0, 1]]; H1[2:, :4] = [[0, 0, 0, 0], [0, 1, 0, 0]]
    r3, _ = grid(xh, y + .22 + 2 * c, H1)
    arrow(r3 + .06, y + .22, 3.42, y + .22); txt((r3 + .06 + 3.42) / 2, y + .27, "fit", TICK, GREY, va="bottom")
    r4 = trees(3.48, y + .22, "black", 3)
    txt(3.83, y + .44, "seven methods", va="bottom")
    txt((r1 + 4.3) / 2, y - .24, "change the missingness", TICK, GREY, va="top")
    # serving sets
    S = [H1[:3], np.where(rs.random((3, 6)) < .4, 1, 0), T[4:]]
    x = 4.37
    for M in S: rr, _ = grid(x, y - .20 + 1.5 * c, M); x = rr + .08
    txt((4.37 + rr) / 2, y - .40, "same test patients, shifted gaps", va="top")
    arrow(r4 + .06, y + .22, 6.12, y + .22); arrow(rr - .30, y - .04, rr - .30, y + .18)
    txt(5.05, y + .27, "score every serving set", TICK, GREY, va="bottom")
    txt(6.18, y + .22, "Brier score\ncalibration\nAUROC", ha="left")

    # ------------------------------------------------------------------ b, six direct methods
    top = 4.72
    ax.plot([0.05, FULL - .05], [top + .12] * 2, color="#CFCFCF", lw=.6)
    txt(0.05, top - .05, "b", BASE + 1, ha="left", fontweight="bold"); txt(0.25, top - .05, "Six direct methods", BASE, ha="left")
    xs = dict(name=1.32, step=2.42, seen=3.34, tree=4.55, s0=5.42)
    txt(3.62, top - .05, "rows the trees see", TICK, GREY); txt(4.86, top - .05, "fit to outcome", TICK, GREY)
    txt(6.30, top - .05, "at serving, one new row", TICK, GREY)
    ys = [top - .37 - .425 * k for k in range(6)]
    mid = (ys[0] + ys[-1]) / 2
    rx, _ = grid(0.25, mid + 2.5 * .1, np.vstack([X, one(X)[:, ::-1]]), c=.1); txt(0.50, mid - .32, "training rows\nwith gaps", va="top")
    bus = 0.98
    ax.plot([rx + .06, bus], [mid, mid], color="black", lw=.9); ax.plot([bus, bus], [ys[0], ys[-1]], color="black", lw=.9)
    rows = [("native", "Native", None, X, None), ("native_aug", "Native + masking", "add a masked copy", None, None),
            ("median", "Median", "fill with median", med, one(med)), ("median_ind", "Median + indicator", "fill, add flags", np.hstack([med, flags]), None),
            ("linear", "Single-pass", "one regression pass", var, one(var)), ("iterative", "Iterative", "regress, 5 rounds", var, one(var))]
    for yk, (key, name, step, M, _) in zip(ys, rows):
        col = COLOR[key]
        arrow(bus, yk, xs["name"] - .06, yk, lw=.8)
        txt(xs["name"], yk + (.075 if step else 0), name, SMALL, col, ha="left", fontweight="bold")
        if step: txt(xs["name"], yk - .075, step, TICK, GREY, ha="left")
        arrow(2.72, yk, 3.02, yk, lw=.8)
        cc = .078
        if key == "native_aug":
            r, _ = grid(3.10, yk + 2 * cc, X, c=cc); txt(r + .055, yk, "+", SMALL); r, _ = grid(r + .12, yk + 2 * cc, XM, c=cc)
        elif key == "median_ind":
            r, _ = grid(3.10, yk + 2 * cc, med, c=cc); r, _ = grid(r + .06, yk + 2 * cc, flags, c=cc)
        else: r, _ = grid(3.10, yk + 2 * cc, M, c=cc)
        arrow(r + .05, yk, 4.50, yk, lw=.8)
        trees(4.56, yk, col)
        # serving chain
        r, _ = grid(5.42, yk + cc / 2, one(X), c=cc)
        if key in ("native", "native_aug"): arrow(r + .04, yk, 6.62, yk, lw=.8)
        else:
            arrow(r + .04, yk, 6.00, yk, lw=.8)
            F = one(med) if key in ("median", "median_ind") else one(var)
            if key == "median_ind":
                r, _ = grid(6.05, yk + cc + .008, F, c=cc); grid(6.05, yk - .008, one(flags), c=cc)
            else: r, _ = grid(6.05, yk + cc / 2, F, c=cc)
            arrow(r + .04, yk, 6.62, yk, lw=.8)
        trees(6.66, yk, col, n=1, s=.12); arrow(6.88, yk, 7.02, yk, lw=.8); txt(7.05, yk, "p", BASE, ha="left", style="italic")

    # ------------------------------------------------------------------ c, distilled native
    t3 = 1.84
    ax.plot([0.05, FULL - .05], [t3 + .12] * 2, color="#CFCFCF", lw=.6)
    txt(0.05, t3 - .05, "c", BASE + 1, ha="left", fontweight="bold"); txt(0.25, t3 - .05, "Distilled native", BASE, COLOR["native_distill"], ha="left", fontweight="bold")
    txt(6.30, t3 - .05, "at serving, one new row", TICK, GREY)
    yu, yl = 1.36, .72                                        # teacher path, student path
    ym = (yu + yl) / 2; cc = .085
    r, _ = grid(0.25, ym + .05 + 4 * cc, X, c=cc); grid(0.25, ym - .05, XM, c=cc)
    txt(0.25 + 2.5 * cc, ym - .45, "training rows\n+ masked copy", va="top")
    ax.plot([r + .06, bus], [ym, ym], color="black", lw=.9); ax.plot([bus, bus], [yu, yl], color="black", lw=.9)
    arrow(bus, yu, 1.98, yu); txt(1.46, yu + .05, "iterative fill", TICK, GREY, va="bottom")
    r, _ = grid(2.05, yu + 2 * cc, varM, c=cc)
    arrow(r + .05, yu, 2.86, yu)
    r = trees(2.92, yu, COLOR["iterative"]); txt(3.27, yu + .19, "teacher, fitted to outcome", SMALL, va="bottom")
    arrow(r + .06, yu, 4.12, yu)
    for k, w in enumerate([.30, .14, .38, .22]):               # predictions of the teacher
        ax.add_patch(Rectangle((4.17, yu + (1 - k) * cc + .006), w, cc - .012, fc=COLOR["iterative"], ec="none"))
    txt(4.17, yu + .19, "its log-odds", SMALL, ha="left", va="bottom")
    arrow(4.43, yu - .22, 4.43, yl + .20); txt(4.49, ym - .01, "target", TICK, GREY, ha="left")
    arrow(bus, yl, 4.02, yl); txt(2.50, yl + .05, "gaps kept, outcome never shown", TICK, GREY, va="bottom")
    trees(4.08, yl, COLOR["native_distill"]); txt(4.43, yl - .19, "student", SMALL, COLOR["native_distill"], va="top")
    r, _ = grid(5.42, yl + .078 / 2, one(X), c=.078); arrow(r + .04, yl, 6.62, yl, lw=.8); txt((r + 6.62) / 2 + .02, yl + .05, "no imputer", TICK, GREY, va="bottom")
    trees(6.66, yl, COLOR["native_distill"], n=1, s=.12); arrow(6.88, yl, 7.02, yl, lw=.8); txt(7.05, yl, "p", BASE, ha="left", style="italic")

    # key
    x = 0.25
    for v, lab, dx in [(0, "observed", .78), (1, "missing", .72), (2, "filled in, shade = value", 1.55), (8, "", .11), (9, "flag, missing or not", 1.35)]:
        grid(x, .125, [[v]], c=.10); txt(x + .14, .08, lab, TICK, GREY, ha="left"); x += dx
    txt(x, .08, "p = predicted risk", TICK, GREY, ha="left")
    return fig


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--out", default="out"); a = a.parse_args()
    style(); F = f"{a.out}/figures"; os.makedirs(F, exist_ok=True)
    fig = fig_method()
    plt.rcParams["savefig.bbox"] = "standard"
    fig.savefig(f"{F}/fig2_method_flow.png", dpi=600); fig.savefig(f"{F}/fig2_method_flow.pdf"); plt.close(fig)
