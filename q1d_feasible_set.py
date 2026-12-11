"""
Q1(d): plot the feasible set of

    minimise f_0(x)  s.t.  f_i(x) <= 0 (i = 1, 2, 3),  Ax = b

with
    f_1(x) = x1 + x2 - 3/2
    f_2(x) = -x1/4 + x2 - 2
    f_3(x) = x1^2/3 + 5 x1/6 - x2 + 1
    A = [1.5, 1],  b = 0.5.
"""
import numpy as np
import matplotlib.pyplot as plt
from q1b_newton import f_0

A = np.array([[1.5, 1.0]])
b = np.array([0.5])


def f_1(x):
    return x[0] + x[1] - 1.5


def f_2(x):
    return -0.25 * x[0] + x[1] - 2.0


def f_3(x):
    return x[0]**2 / 3 + 5 * x[0] / 6 - x[1] + 1.0


# Gradients and Hessians, and the constraint lists used by the barrier method:
# fs[i], grad_fs[i] and hess_fs[i] all refer to the same constraint.
def grad_f_1(x):
    return np.array([1.0, 1.0])


def grad_f_2(x):
    return np.array([-0.25, 1.0])


def grad_f_3(x):
    return np.array([2 * x[0] / 3 + 5 / 6, -1.0])


def hess_affine(x):
    """Hessian of an affine constraint."""
    return np.zeros((2, 2))


def hess_f_3(x):
    return np.array([[2 / 3, 0.0],
                     [0.0,   0.0]])


fs = [f_1, f_2, f_3]
grad_fs = [grad_f_1, grad_f_2, grad_f_3]
hess_fs = [hess_affine, hess_affine, hess_f_3]


def line(x1):
    """x2 on the equality constraint Ax = b."""
    return (b[0] - A[0, 0] * x1) / A[0, 1]


def feasible_segment():
    """
    Endpoints of the feasible set {x : Ax = b, f_i(x) <= 0}.

    On the line x2 = 0.5 - 1.5 x1 each constraint becomes a condition on x1:
      f_1:  -x1/2 - 1 <= 0                   ->  x1 >= -2
      f_2:  -7 x1/4 - 3/2 <= 0               ->  x1 >= -6/7
      f_3:  x1^2/3 + 7 x1/3 + 1/2 <= 0       ->  x1 between the roots of 2x1^2 + 14x1 + 3
    """
    r3 = np.sort(np.roots([2.0, 14.0, 3.0]))
    lo = max(-2.0, -6.0 / 7.0, r3[0])
    hi = r3[1]
    assert lo < hi, "feasible set is empty"
    return np.array([lo, line(lo)]), np.array([hi, line(hi)])


if __name__ == "__main__":
    # ========================================================================
    # Computation
    # ========================================================================
    p_lo, p_hi = feasible_segment()

    # ========================================================================
    # Results
    # ========================================================================
    print(f"Feasible segment from {p_lo} to {p_hi}")
    for name, fi in [("f_1", f_1), ("f_2", f_2), ("f_3", f_3)]:
        print(f"  {name}: {fi(p_lo):+.4f} at left end, {fi(p_hi):+.4f} at right end")

    # ========================================================================
    # Figure 3: feasible set of Q1(d) (images/Q1d.png)
    # ========================================================================
    plt.rcParams.update({"font.size": 10})
    x1 = np.linspace(-3.2, 1.4, 600)
    x2 = np.linspace(-0.4, 2.8, 600)
    X1, X2 = np.meshgrid(x1, x2)
    X = np.array([X1, X2])

    fig, ax = plt.subplots(figsize=(5.2, 4.0))

    # Level sets of f_0 for context
    ax.contour(X1, X2, f_0(X), levels=12, colors="0.8", linewidths=0.6)

    # Region where all three inequality constraints hold
    ineq = (f_1(X) <= 0) & (f_2(X) <= 0) & (f_3(X) <= 0)
    ax.contourf(X1, X2, ineq.astype(float), levels=[0.5, 1.5], colors=["C0"], alpha=0.2)

    # Constraint boundaries f_i(x) = 0
    ax.plot(x1, 1.5 - x1, color="C1", lw=1.2, label=r"$f_1(x)=0$")
    ax.plot(x1, 2 + 0.25 * x1, color="C2", lw=1.2, label=r"$f_2(x)=0$")
    ax.plot(x1, x1**2 / 3 + 5 * x1 / 6 + 1, color="C4", lw=1.2, label=r"$f_3(x)=0$")
    ax.plot(x1, line(x1), "k--", lw=1, label=r"$Ax=b$")

    # Feasible set: segment of Ax = b inside the shaded region
    ax.plot([p_lo[0], p_hi[0]], [p_lo[1], p_hi[1]], color="C3", lw=3.5,
            solid_capstyle="round", label="feasible set")
    ax.plot(*np.array([p_lo, p_hi]).T, "o", color="C3", ms=5)
    ax.annotate(f"({p_lo[0]:.3f}, {p_lo[1]:.3f})", p_lo, textcoords="offset points",
                xytext=(-6, 6), ha="right", fontsize=8, color="C3")
    ax.annotate(f"({p_hi[0]:.3f}, {p_hi[1]:.3f})", p_hi, textcoords="offset points",
                xytext=(6, -10), ha="left", fontsize=8, color="C3")

    # Proxy entry so the shaded region appears in the legend
    ax.fill([], [], color="C0", alpha=0.2, label=r"$f_i(x)\leq 0,\ i=1,2,3$")

    ax.set_xlim(x1[0], x1[-1])
    ax.set_ylim(x2[0], x2[-1])
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_aspect("equal")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8, framealpha=1)
    fig.savefig("images/Q1d.png", dpi=300, bbox_inches="tight")
    plt.show()
