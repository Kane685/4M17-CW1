"""
Q2(f): soft-margin SVM trained with the barrier method of Question 1.

    minimise    1/2 ||w||^2 + c ||xi||_1
    subject to  y_i (w^T x_i + b) >= 1 - xi_i,   xi >= 0

Variables z = (w, b, xi) in R^{2 + 1 + m}.  All 2m constraints are affine:

    f_i(z)     = 1 - xi_i - y_i (w^T x_i + b) <= 0      (margin)
    f_{m+i}(z) = -xi_i                        <= 0      (xi_i >= 0)

Since xi >= 0, ||xi||_1 = sum_i xi_i, so the objective is smooth.  A strictly
feasible point is available directly (w = 0, b = 0, xi_i = 2), so no phase I
is needed.
"""
import numpy as np
from q1e_barrier import barrier


def train_soft_svm(X, y, c, **kw):
    """
    Train the soft-margin SVM with parameter c.  Returns w, b, xi and the dual
    estimates lambda_i = -1/(t f_i) of the margin constraints.

    The objective grows in proportion to c, so the defaults are scaled by c:
    eps = 1e-6 max(1, c) (a relative tolerance) and t0 = 1/max(1, c).  With an
    absolute tolerance, large c drives t so high that 1/f_i^2 in the barrier
    Hessian reaches ~1e22 and the centering steps stop converging, and with
    t0 = 1 the first centering needs over 50 Newton steps.
    """
    kw.setdefault("eps", 1e-6 * max(1.0, c))
    kw.setdefault("t", 1.0 / max(1.0, c))
    m, d = X.shape
    N = d + 1 + m                      # z = (w, b, xi)
    iw, ib, ixi = slice(0, d), d, slice(d + 1, N)

    def f0(z):
        return 0.5 * z[iw] @ z[iw] + c * z[ixi].sum()

    def grad_f0(z):
        g = np.zeros(N)
        g[iw] = z[iw]
        g[ixi] = c
        return g

    H0 = np.zeros((N, N))
    H0[iw, iw] = np.eye(d)
    hess_f0 = lambda z: H0

    fs, grad_fs = [], []
    for i in range(m):
        gi = np.zeros(N)                                    # gradient of the margin constraint
        gi[iw], gi[ib], gi[d + 1 + i] = -y[i] * X[i], -y[i], -1.0
        fs.append(lambda z, i=i: 1.0 - z[d + 1 + i] - y[i] * (X[i] @ z[iw] + z[ib]))
        grad_fs.append(lambda z, gi=gi: gi)
    for i in range(m):
        gi = np.zeros(N)                                    # gradient of -xi_i
        gi[d + 1 + i] = -1.0
        fs.append(lambda z, i=i: -z[d + 1 + i])
        grad_fs.append(lambda z, gi=gi: gi)
    Z = np.zeros((N, N))
    hess_fs = [lambda z: Z] * (2 * m)                       # all constraints are affine

    A = np.zeros((0, N))                                    # no equality constraint
    b_eq = np.zeros(0)
    z0 = np.r_[np.zeros(d + 1), 2.0 * np.ones(m)]           # strictly feasible start
    z, hist = barrier(z0, A, b_eq, f0, grad_f0, hess_f0, fs, grad_fs, hess_fs,
                      return_history=True, **kw)
    t = hist["t"][-1]
    lam = np.array([-1.0 / (t * fs[i](z)) for i in range(m)])
    return z[iw], z[ib], z[ixi], lam, hist


def report(X, y, c, w, b, xi, lam, hist):
    margin_val = y * (X @ w + b)
    sv = lam > 1e-4 * lam.max()
    print(f"c = {c:g}:  w = {w},  b = {b:.4f},  margin 1/||w|| = {1 / np.linalg.norm(w):.4f}")
    print(f"  {len(hist['t'])} outer iterations, {hist['newton'].sum()} Newton steps")
    print(f"  support vectors (lambda > 0): {np.sum(sv)},"
          f"  inside margin (xi > 0): {np.sum(xi > 1e-6)},"
          f"  misclassified (xi > 1): {np.sum(margin_val < 0)}")
    print(f"  max lambda / c = {lam.max() / c:.4f} (<= 1 up to the barrier tolerance),"
          f"  ||w - sum lambda_i y_i x_i|| = {np.linalg.norm(w - (lam * y) @ X):.1e}")


if __name__ == "__main__":
    # ========================================================================
    # Computation
    # ========================================================================
    from q2e_hard_margin_svm import load_training_data
    X, y = load_training_data()

    # Data with one outlier: a y = +1 point inside the y = -1 cluster
    x_out = np.array([-1.5, -1.0])
    X_o, y_o = np.vstack([X, x_out]), np.r_[y, 1.0]
    data = {"original data": (X, y), "with an outlier": (X_o, y_o)}

    cs = [0.05, 1.0, 100.0]
    results = {(name, c): train_soft_svm(Xd, yd, c)
               for name, (Xd, yd) in data.items() for c in cs}

    # Independent check with SciPy's SLSQP for one case
    from scipy.optimize import minimize
    c = 1.0
    m = len(y_o)
    obj = lambda z: 0.5 * z[:2] @ z[:2] + c * z[3:].sum()
    cons = [{"type": "ineq", "fun": lambda z: y_o * (X_o @ z[:2] + z[2]) - 1 + z[3:]},
            {"type": "ineq", "fun": lambda z: z[3:]}]
    res = minimize(obj, np.r_[0, 0, 0, 2 * np.ones(m)], constraints=cons, method="SLSQP",
                   options={"ftol": 1e-14, "maxiter": 1000})

    # ========================================================================
    # Results
    # ========================================================================
    for name, (Xd, yd) in data.items():
        print(f"===== {name} =====")
        for c in cs:
            report(Xd, yd, c, *results[name, c])

    # For separable data and large c the solution is the hard-margin SVM
    w, b = results["original data", 100.0][:2]
    print(f"c = 100 on the original data vs hard margin (q2e_hard_margin_svm.py): w = {w}, b = {b:.6f}")

    w, b = results["with an outlier", 1.0][:2]
    print(f"SLSQP check (outlier, c = 1): |w - w_SLSQP| = {np.abs(w - res.x[:2]).max():.1e},"
          f"  |b - b_SLSQP| = {abs(b - res.x[2]):.1e}")
