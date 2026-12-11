"""
Barrier method without the equality constraint:

    minimise f_0(x)  s.t.  f_i(x) <= 0,  i = 1, 2, 3

with the non-convex constraint f_3(x) = sin(4 x1) + x1^2/3 + 5 x1/6 - x2 + 1.

"No equality constraint" is passed as an A with zero rows (shape (0, 2)),
so the KKT system in newton_eq reduces to the plain Newton step H dx = -g.
"""
import numpy as np
from newton_eq import get_starting
from barrier import barrier, phase1


def f0(x):
    """f_0(x) = log(e^{x1/2} + e^{x2}) + 1/2 ||x||_2^2."""
    return np.log(np.exp(0.5 * x[0]) + np.exp(x[1])) + 0.5 * (x[0]**2 + x[1]**2)


def grad_f0(x):
    """Gradient of f_0 (report eq. 2)."""
    a, b = np.exp(0.5 * x[0]), np.exp(x[1])
    s = a + b
    return np.array([0.5 * a / s + x[0],
                     b / s + x[1]])


def hess_f0(x):
    """Hessian of f_0 (report eq. 3)."""
    a, b = np.exp(0.5 * x[0]), np.exp(x[1])
    s = a + b
    c = a * b / s**2
    return np.array([[1.0 + 0.25 * c, -0.5 * c],
                     [-0.5 * c,       1.0 + c]])


if __name__ == "__main__":
    # Inequality constraints f_i(x) <= 0
    fs = [lambda x: x[0] + x[1] - 1.5,                                        # f_1
          lambda x: -0.25 * x[0] + x[1] - 2.0,                                # f_2
          lambda x: np.sin(4 * x[0]) + x[0]**2 / 3 + 5 * x[0] / 6 - x[1] + 1.0]  # f_3
    grad_fs = [lambda x: np.array([1.0, 1.0]),
               lambda x: np.array([-0.25, 1.0]),
               lambda x: np.array([4 * np.cos(4 * x[0]) + 2 * x[0] / 3 + 5 / 6, -1.0])]
    hess_fs = [lambda x: np.zeros((2, 2)),
               lambda x: np.zeros((2, 2)),
               lambda x: np.array([[-16 * np.sin(4 * x[0]) + 2 / 3, 0.0],   # f_3 is not convex
                                   [0.0,                            0.0]])]

    m = len(fs)
    A = np.zeros((0, 2))               # no equality constraint
    b = np.zeros(0)

    # ---------------- Starting point ----------------
    # get_starting with an empty A returns x = 0, where f_3 = 1 > 0, so phase I
    # is needed.  Phase I is only run if the start is not strictly feasible.
    x_init = get_starting(A, b)
    f_init = np.array([fi(x_init) for fi in fs])
    print(f"start x = {x_init},  f_i(x) = {f_init}")
    if np.all(f_init < 0):
        x0 = x_init
        print("  strictly feasible: phase I skipped")
    else:
        x0, s, hist1 = phase1(x_init, A, b, fs, grad_fs, hess_fs, return_history=True)
        print(f"  phase I: x = {x0},  s* = {s:.6f},"
              f"  {len(hist1['t'])} outer iterations, {hist1['newton'].sum()} Newton steps")
        if s >= 0:
            raise SystemExit("s* >= 0: the problem has no strictly feasible point.")

    # ---------------- Barrier method ----------------
    x_star, hist = barrier(x0, A, b, f0, grad_f0, hess_f0, fs, grad_fs, hess_fs,
                           return_history=True)
    t_final = hist["t"][-1]
    print("Barrier method")
    print(f"  x* = {x_star},  f_0(x*) = {f0(x_star):.8f}")
    print(f"  f_i(x*) = {[float(fi(x_star)) for fi in fs]}")
    print(f"  {len(hist['t'])} outer iterations, {hist['newton'].sum()} Newton steps,"
          f"  final m/t = {m / t_final:.1e}")

    # ---------------- Checks ----------------
    # f_3 is not convex, so the barrier method only guarantees a local
    # solution.  Compare with SLSQP started from a grid of points, and check
    # stationarity of the Lagrangian with lambda_i = -1 / (t f_i(x*)).
    from scipy.optimize import minimize
    cons = [{"type": "ineq", "fun": lambda x, fi=fi: -fi(x)} for fi in fs]
    local = []
    with np.errstate(all="ignore"):    # SLSQP may probe far-away points where exp overflows
        for s1 in np.linspace(-3, 1, 9):
            for s2 in np.linspace(-0.5, 2, 6):
                res = minimize(f0, [s1, s2], jac=grad_f0, constraints=cons, method="SLSQP",
                               options={"ftol": 1e-14, "maxiter": 500})
                if res.success and np.all([fi(res.x) <= 1e-8 for fi in fs]):
                    if not any(np.allclose(res.x, xl, atol=1e-4) for xl in local):
                        local.append(res.x)
    local.sort(key=f0)
    print("Checks")
    print("  local minima found by SLSQP from a grid of starts:")
    for xl in local:
        print(f"    x = {xl},  f_0 = {f0(xl):.6f}")
    x_ref = local[0]
    print(f"  |x* - best SLSQP| = {np.abs(x_star - x_ref).max():.1e},"
          f"  f_0(x*) - f_0(best) = {f0(x_star) - f0(x_ref):.1e}")
    lam = np.array([-1.0 / (t_final * fi(x_star)) for fi in fs])
    r = grad_f0(x_star) + sum(l * gi(x_star) for l, gi in zip(lam, grad_fs))
    print(f"  lambda = {lam}")
    print(f"  ||grad L|| = ||grad f_0 + sum lambda_i grad f_i|| = {np.linalg.norm(r):.1e}")

    # ---------------- Figure ----------------
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10})

    x1 = np.linspace(-3.2, 1.4, 800)
    x2 = np.linspace(-0.6, 2.8, 800)
    X1, X2 = np.meshgrid(x1, x2)
    X = np.array([X1, X2])
    ineq = np.all([fi(X) <= 0 for fi in fs], axis=0)

    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.contour(X1, X2, f0(X), levels=12, colors="0.85", linewidths=0.6)
    ax.contourf(X1, X2, ineq.astype(float), levels=[0.5, 1.5], colors=["C0"], alpha=0.2)
    ax.plot(x1, 1.5 - x1, color="C1", lw=1, label=r"$f_1(x)=0$")
    ax.plot(x1, 2 + 0.25 * x1, color="C2", lw=1, label=r"$f_2(x)=0$")
    ax.plot(x1, np.sin(4 * x1) + x1**2 / 3 + 5 * x1 / 6 + 1, color="C4", lw=1,
            label=r"$f_3(x)=0$")
    if not np.all(f_init < 0):
        p1 = hist1["x"][:, :2]         # drop s from z = (x, s)
        ax.plot(p1[:, 0], p1[:, 1], "s-", color="C7", ms=4, lw=1, label="phase I centres")
    ax.plot(hist["x"][:, 0], hist["x"][:, 1], "o-", color="C3", ms=4, lw=1,
            label="phase II centres")
    ax.plot(*x_star, "*", color="C3", ms=12, label=r"$x^\star$")
    ax.fill([], [], color="C0", alpha=0.2, label="feasible set")
    ax.set_xlim(x1[0], x1[-1])
    ax.set_ylim(x2[0], x2[-1])
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_aspect("equal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8, framealpha=1)
    fig.savefig("images/Q1f_path.png", dpi=300, bbox_inches="tight")
    plt.show()
