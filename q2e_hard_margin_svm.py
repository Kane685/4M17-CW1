"""
Q2(e): hard-margin SVM trained with the barrier method of Question 1.

    minimise    1/2 ||w||^2
    subject to  f_i(w, b) = 1 - y_i (w^T x_i + b) <= 0,   i = 1, ..., m

Variables z = (w, b) in R^3.  All constraints are affine and there is no
equality constraint, so A has zero rows.
"""
import numpy as np
from q1e_barrier import barrier, phase1

A = np.zeros((0, 3))                   # no equality constraint
b_eq = np.zeros(0)


def f0(z):
    """Objective 1/2 ||w||^2 (b is not penalised)."""
    return 0.5 * (z[0]**2 + z[1]**2)


def grad_f0(z):
    return np.array([z[0], z[1], 0.0])


def hess_f0(z):
    return np.diag([1.0, 1.0, 0.0])


def make_constraints(X, y):
    """
    Hard-margin constraints f_i(z) = 1 - y_i (w^T x_i + b) <= 0 for z = (w, b),
    with gradient -y_i (x_i, 1) and zero Hessian.  Works for any dimension of x.
    """
    d = X.shape[1]
    fs      = [lambda z, xi=xi, yi=yi: 1.0 - yi * (xi @ z[:d] + z[d]) for xi, yi in zip(X, y)]
    grad_fs = [lambda z, xi=xi, yi=yi: -yi * np.r_[xi, 1.0] for xi, yi in zip(X, y)]
    Z = np.zeros((d + 1, d + 1))
    hess_fs = [lambda z: Z] * len(y)
    return fs, grad_fs, hess_fs


def load_training_data(path="part_e_training_data.csv"):
    """Q2(e) training data: columns x_1, x_2, y with y in {-1, 1}."""
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    return data[:, :2], data[:, 2]


if __name__ == "__main__":
    # ========================================================================
    # Computation
    # ========================================================================
    X, y = load_training_data()
    m = len(y)
    fs, grad_fs, hess_fs = make_constraints(X, y)

    # ---------------- Phase I ----------------
    # z = 0 gives f_i = 1 > 0, so phase I is needed.  If the data are separable,
    # scaling (w, b) up makes every f_i -> -inf, so the phase I problem is
    # unbounded below.  The bound ||z|| <= r, written as 1/2 (||z||^2 - r^2) <= 0,
    # keeps it bounded; any point with s < 0 is strictly feasible for the SVM,
    # whatever r is.
    r = 10.0
    fs1      = fs + [lambda z: 0.5 * (z @ z - r**2)]
    grad_fs1 = grad_fs + [lambda z: z.copy()]
    hess_fs1 = hess_fs + [lambda z: np.eye(3)]
    z0, s, hist1 = phase1(np.zeros(3), A, b_eq, fs1, grad_fs1, hess_fs1, return_history=True)
    if s >= 0:
        raise SystemExit("s* >= 0: no strictly feasible point found (data not separable?)")

    # ---------------- Phase II: the SVM ----------------
    z, hist2 = barrier(z0, A, b_eq, f0, grad_f0, hess_f0, fs, grad_fs, hess_fs,
                       return_history=True)
    w, b = z[:2], z[2]
    t_final = hist2["t"][-1]

    # ---------------- Classification of the test points ----------------
    X_test = np.array([[-2.0, 0.5], [3.0, 0.0]])
    scores = X_test @ w + b

    # ---------------- Support vectors and checks ----------------
    # Dual estimates lambda_i = -1/(t f_i).  Support vectors have f_i = 0 and
    # lambda_i > 0; every other point has lambda_i ~ 0.  KKT stationarity gives
    # w = sum_i lambda_i y_i x_i and sum_i lambda_i y_i = 0.
    f_val = np.array([fi(z) for fi in fs])
    lam = -1.0 / (t_final * f_val)
    sv = lam > 1e-3 * lam.max()

    # Independent check with SciPy's SLSQP
    from scipy.optimize import minimize
    res = minimize(f0, np.zeros(3), jac=grad_f0, method="SLSQP",
                   constraints=[{"type": "ineq", "fun": lambda z: y * (X @ z[:2] + z[2]) - 1}],
                   options={"ftol": 1e-14, "maxiter": 500})

    # ========================================================================
    # Results
    # ========================================================================
    print(f"{m} training points: {np.sum(y == 1)} with y = +1, {np.sum(y == -1)} with y = -1")
    print("Phase I")
    print(f"  z = {z0},  s* = {s:.4f},  {len(hist1['t'])} outer iterations,"
          f" {hist1['newton'].sum()} Newton steps")
    print("Phase II")
    print(f"  w = {w},  b = {b:.6f}")
    print(f"  {len(hist2['t'])} outer iterations, {hist2['newton'].sum()} Newton steps,"
          f"  final m/t = {m / t_final:.1e}")
    print(f"  margin 1/||w|| = {1 / np.linalg.norm(w):.6f}"
          f"  (width between the two margin lines 2/||w|| = {2 / np.linalg.norm(w):.6f})")
    for xt, score in zip(X_test, scores):
        print(f"  x = {xt}:  w^T x + b = {score:+.4f}  ->  y = {int(np.sign(score)):+d}")
    print("Support vectors (y_i (w^T x_i + b) = 1):")
    for i in np.nonzero(sv)[0]:
        print(f"  i = {i:2d}: x = {X[i]}, y = {y[i]:+.0f},"
              f"  y(w^T x + b) = {1 - f_val[i]:.6f},  lambda = {lam[i]:.4f}")
    print(f"  largest lambda among the other points: {lam[~sv].max():.1e}")
    print(f"  min y_i (w^T x_i + b) over all points = {np.min(1 - f_val):.6f}")
    print(f"  ||w - sum lambda_i y_i x_i|| = {np.linalg.norm(w - (lam * y) @ X):.1e},"
          f"  sum lambda_i y_i = {lam @ y:.1e}")
    print(f"  dual objective sum(lambda) - 1/2||w||^2 = {lam.sum() - f0(z):.6f},"
          f"  primal 1/2||w||^2 = {f0(z):.6f}")
    print(f"  SLSQP: w = {res.x[:2]}, b = {res.x[2]:.6f},  |z - z_SLSQP| = {np.abs(z - res.x).max():.1e}")

    # ========================================================================
    # Figure 7: data, hyperplane, margins and support vectors (images/Q2e.png)
    # ========================================================================
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10})
    fig, ax = plt.subplots(figsize=(5.6, 4.4))

    pad = 1.0
    lo = np.minimum(X.min(0), X_test.min(0)) - pad
    hi = np.maximum(X.max(0), X_test.max(0)) + pad
    x1 = np.linspace(lo[0], hi[0], 200)
    for c, ls, lab in [(0, "-", r"$w^\top x + b = 0$"), (1, "--", r"$w^\top x + b = \pm 1$"),
                       (-1, "--", None)]:
        ax.plot(x1, (c - b - w[0] * x1) / w[1], "k", ls=ls, lw=1.2 if c == 0 else 0.8, label=lab)

    ax.scatter(*X[y == 1].T, marker="o", color="C0", label=r"$y = +1$", zorder=3)
    ax.scatter(*X[y == -1].T, marker="s", color="C3", label=r"$y = -1$", zorder=3)
    ax.scatter(*X[sv].T, s=150, facecolors="none", edgecolors="k", lw=1.2,
               label="support vectors", zorder=4)
    for xt in X_test:
        yt = np.sign(w @ xt + b)
        ax.scatter(*xt, marker="*", s=180, color="C0" if yt > 0 else "C3", edgecolors="k",
                   zorder=5)
        ax.annotate(f"({xt[0]:g}, {xt[1]:g})", xt, textcoords="offset points", xytext=(6, 6),
                    fontsize=8)
    ax.scatter([], [], marker="*", s=120, color="0.6", edgecolors="k", label="test points")

    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_aspect("equal")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8, framealpha=1)
    fig.savefig("images/Q2e.png", dpi=300, bbox_inches="tight")
    plt.show()
