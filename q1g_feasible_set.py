"""
Q1(g): feasible set of the problem in (f) with the equality constraint of (c):

    minimise f_0(x)  s.t.  f_i(x) <= 0 (i = 1, 2, 3),  Ax = b

with
    f_1(x) = x1 + x2 - 3/2
    f_2(x) = -x1/4 + x2 - 2
    f_3(x) = sin(4 x1) + x1^2/3 + 5 x1/6 - x2 + 1     (non-convex)
    A = [1.5, 1],  b = 0.5.

Left panel: the feasible set in R^2.  Right panel: the constraints restricted
to the line Ax = b, as functions of x1.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from q1b_newton import f_0
from q1d_feasible_set import line
from q1f_constraints import fs


def on_line(f, x1):
    """Constraint f restricted to the line Ax = b, as a function of x1."""
    return f(np.array([x1, line(x1)]))


def max_constraint(x1):
    return max(on_line(f, x1) for f in fs)


def feasible_intervals(lo=-5.0, hi=5.0, n=20001):
    """
    Intervals of x1 on Ax = b where all f_i <= 0.  f_3 is not convex, so sign
    changes of max_i f_i are located on a fine grid and refined with brentq.
    """
    x1 = np.linspace(lo, hi, n)
    g = np.array([max_constraint(t) for t in x1])
    ends = [brentq(max_constraint, x1[k], x1[k + 1])
            for k in np.nonzero(np.sign(g[:-1]) != np.sign(g[1:]))[0]]
    if g[0] <= 0:
        ends.insert(0, lo)
    if g[-1] <= 0:
        ends.append(hi)
    assert ends, "feasible set is empty"
    return [(ends[k], ends[k + 1]) for k in range(0, len(ends), 2)]


if __name__ == "__main__":
    # ========================================================================
    # Computation
    # ========================================================================
    intervals = feasible_intervals()

    # f_3 on the line has second derivative 2/3 - 16 sin(4 x1): it is
    # non-convex where this is negative, i.e. where sin(4 x1) > 1/24
    a, c = intervals[0]
    t = np.linspace(a, c, 20001)
    ncvx_seg = t[2 / 3 - 16 * np.sin(4 * t) < 0]

    # Minimiser of f_0 on the line (part (c)) and the resulting optimum
    x1_c = brentq(lambda s: np.gradient([f_0(np.array([s + d, line(s + d)]))
                                         for d in (-1e-6, 0, 1e-6)], 1e-6)[1], -2, 2)
    x1_opt = min(max(x1_c, a), c)

    # ========================================================================
    # Results
    # ========================================================================
    print(f"{len(intervals)} feasible segment(s) on Ax = b:")
    for x_lo, x_hi in intervals:
        p_lo, p_hi = np.array([x_lo, line(x_lo)]), np.array([x_hi, line(x_hi)])
        print(f"  x1 in [{x_lo:.4f}, {x_hi:.4f}]:  from {p_lo} to {p_hi}")
        for k, fi in enumerate(fs, 1):
            print(f"    f_{k}: {fi(p_lo):+.4f} at left end, {fi(p_hi):+.4f} at right end")
    if ncvx_seg.size:
        print(f"  f_3 restricted to the line is non-convex for x1 in "
              f"[{ncvx_seg.min():.4f}, {ncvx_seg.max():.4f}] of the segment")
    print(f"  minimiser of f_0 on the line: x1 = {x1_c:.4f}"
          f"  ->  optimum at x1 = {x1_opt:.4f}, x = {[x1_opt, line(x1_opt)]}")

    # ========================================================================
    # Figure 6: feasible set and constraints along Ax = b (images/Q1g.png)
    # ========================================================================
    plt.rcParams.update({"font.size": 10})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.9),
                                 gridspec_kw={"width_ratios": [1.15, 1]})

    # (a) Feasible set in R^2
    x1 = np.linspace(-3.2, 1.4, 800)
    x2 = np.linspace(-0.6, 2.8, 800)
    X1, X2 = np.meshgrid(x1, x2)
    X = np.array([X1, X2])
    ineq = np.all([fi(X) <= 0 for fi in fs], axis=0)
    ax.contour(X1, X2, f_0(X), levels=12, colors="0.85", linewidths=0.6)
    ax.contourf(X1, X2, ineq.astype(float), levels=[0.5, 1.5], colors=["C0"], alpha=0.2)
    ax.plot(x1, 1.5 - x1, color="C1", lw=1, label=r"$f_1(x)=0$")
    ax.plot(x1, 2 + 0.25 * x1, color="C2", lw=1, label=r"$f_2(x)=0$")
    ax.plot(x1, np.sin(4 * x1) + x1**2 / 3 + 5 * x1 / 6 + 1, color="C4", lw=1,
            label=r"$f_3(x)=0$")
    ax.plot(x1, line(x1), "k--", lw=0.8, label=r"$Ax=b$")
    for k, (a, c) in enumerate(intervals):
        ax.plot([a, c], [line(a), line(c)], color="C3", lw=3.5, solid_capstyle="round",
                label="feasible set" if k == 0 else None)
        ax.plot([a, c], [line(a), line(c)], "o", color="C3", ms=5)
        ax.annotate(f"({a:.3f}, {line(a):.3f})", (a, line(a)), textcoords="offset points",
                    xytext=(-6, 6), ha="right", fontsize=8, color="C3")
        ax.annotate(f"({c:.3f}, {line(c):.3f})", (c, line(c)), textcoords="offset points",
                    xytext=(6, -10), ha="left", fontsize=8, color="C3")
    ax.fill([], [], color="C0", alpha=0.2, label=r"$f_i(x)\leq 0$")
    ax.set_xlim(x1[0], x1[-1])
    ax.set_ylim(x2[0], x2[-1])
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_aspect("equal")
    ax.set_title("(a) feasible set", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=8,
              framealpha=1)

    # (b) Constraints along the line Ax = b
    s = np.linspace(-1.6, 0.6, 600)
    for k, fi in enumerate(fs, 1):
        bx.plot(s, [on_line(fi, t) for t in s], color=["C1", "C2", "C4"][k - 1], lw=1.2,
                label=rf"$f_{k}(x_1,\ 0.5-1.5x_1)$")
    bx.axhline(0, color="k", lw=0.6)
    for k, (a, c) in enumerate(intervals):
        bx.axvspan(a, c, color="C3", alpha=0.15, label="feasible set" if k == 0 else None)
    bx.set_xlim(s[0], s[-1])
    bx.set_xticks(np.arange(-1.5, 0.75, 0.5))
    bx.set_ylim(-3, 3)
    bx.set_xlabel(r"$x_1$")
    bx.set_ylabel(r"$f_i$ on $Ax=b$")
    bx.set_title(r"(b) constraints along $Ax=b$", fontsize=10)
    bx.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8,
              framealpha=1)

    fig.tight_layout()
    fig.savefig("images/Q1g.png", dpi=300, bbox_inches="tight")
    plt.show()
