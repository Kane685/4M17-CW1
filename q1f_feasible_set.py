"""
Q1(f): plot the feasible set of

    minimise f_0(x)  s.t.  f_i(x) <= 0 (i = 1, 2, 3)

with
    f_1(x) = x1 + x2 - 3/2
    f_2(x) = -x1/4 + x2 - 2
    f_3(x) = sin(4 x1) + x1^2/3 + 5 x1/6 - x2 + 1     (non-convex)
"""
import numpy as np
import matplotlib.pyplot as plt
from q1b_newton import f_0
from q1d_feasible_set import f_1, f_2, grad_f_1, grad_f_2, hess_affine


def f_3(x):
    """Non-convex replacement for f_3 of Q1(d)."""
    return np.sin(4 * x[0]) + x[0]**2 / 3 + 5 * x[0] / 6 - x[1] + 1.0


def grad_f_3(x):
    return np.array([4 * np.cos(4 * x[0]) + 2 * x[0] / 3 + 5 / 6, -1.0])


def hess_f_3(x):
    """Indefinite wherever sin(4 x1) > 1/24, so f_3 is not convex."""
    return np.array([[-16 * np.sin(4 * x[0]) + 2 / 3, 0.0],
                     [0.0,                            0.0]])


# Constraint lists used by the barrier method (f_1 and f_2 as in Q1(d))
fs = [f_1, f_2, f_3]
grad_fs = [grad_f_1, grad_f_2, grad_f_3]
hess_fs = [hess_affine, hess_affine, hess_f_3]


def boundary_3(x1):
    """x2 on the curve f_3(x) = 0."""
    return np.sin(4 * x1) + x1**2 / 3 + 5 * x1 / 6 + 1.0


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 10})
    x1 = np.linspace(-3.2, 1.4, 800)
    x2 = np.linspace(-0.6, 2.8, 800)
    X1, X2 = np.meshgrid(x1, x2)
    X = np.array([X1, X2])

    fig, ax = plt.subplots(figsize=(5.2, 4.0))

    # Level sets of f_0 for context
    ax.contour(X1, X2, f_0(X), levels=12, colors="0.8", linewidths=0.6)

    # Feasible set: region where all three inequality constraints hold
    ineq = (f_1(X) <= 0) & (f_2(X) <= 0) & (f_3(X) <= 0)
    ax.contourf(X1, X2, ineq.astype(float), levels=[0.5, 1.5], colors=["C0"], alpha=0.25)

    # Constraint boundaries f_i(x) = 0
    ax.plot(x1, 1.5 - x1, color="C1", lw=1.2, label=r"$f_1(x)=0$")
    ax.plot(x1, 2 + 0.25 * x1, color="C2", lw=1.2, label=r"$f_2(x)=0$")
    ax.plot(x1, boundary_3(x1), color="C4", lw=1.2, label=r"$f_3(x)=0$")

    # Proxy entry so the shaded region appears in the legend
    ax.fill([], [], color="C0", alpha=0.25, label=r"feasible set")

    ax.set_xlim(x1[0], x1[-1])
    ax.set_ylim(x2[0], x2[-1])
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_aspect("equal")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8, framealpha=1)
    fig.savefig("images/Q1f.png", dpi=300, bbox_inches="tight")
    plt.show()
