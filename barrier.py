import numpy as np
from newton_eq import newton_eq, get_starting

def make_barrier(f0, grad_f0, hess_f0, fs, grad_fs, hess_fs):
    """Return f(x, t), grad(x, t), hess(x, t) of t*f0(x) - sum(log(-f_i(x)))."""
    def f(x, t):
        fx = np.array([fi(x) for fi in fs])
        if np.any(fx >= 0):          # outside the domain of the barrier
            return np.inf
        return t * f0(x) - np.sum(np.log(-fx))

    def grad(x, t):
        g = t * grad_f0(x)
        for fi, gi in zip(fs, grad_fs):
            g = g + gi(x) / (-fi(x))
        return g

    def hess(x, t):
        H = t * hess_f0(x)
        for fi, gi, hi in zip(fs, grad_fs, hess_fs):
            fx, gx = fi(x), gi(x)
            H = H + np.outer(gx, gx) / fx**2 + hi(x) / (-fx)
        return H

    return f, grad, hess


def barrier(x_0, A, b, f0, grad_f0, hess_f0, fs, grad_fs, hess_fs,
            eps=1e-6, alpha=0.1, beta=0.5, mu=15, t=1.0, max_it=50,
            return_history=False):
    """
    Barrier method for min f0(x) s.t. f_i(x) <= 0, Ax = b.
    x_0 must be strictly feasible (all f_i(x_0) < 0) and satisfy A x_0 = b.

    If return_history is True, also return a dict with, for each outer
    iteration k: the centre x*(t_k) ("x", with x_0 prepended), t_k ("t") and
    the number of Newton steps used for that centering ("newton").
    """
    m = len(fs)                      # number of inequality constraints
    f, grad, hess = make_barrier(f0, grad_f0, hess_f0, fs, grad_fs, hess_fs)
    x = np.array(x_0, dtype=float)
    history = {"x": [x.copy()], "t": [], "newton": []}
    for it_out in range(max_it):
        # Centering step, warm-started from the previous centre
        x, n_newton = newton_eq(x, A, b, lambda z: f(z, t), lambda z: grad(z, t),
                                lambda z: hess(z, t), eps=eps, alpha=alpha, beta=beta)
        history["x"].append(x.copy())
        history["t"].append(t)
        history["newton"].append(n_newton)
        if m / t <= eps:
            break
        t *= mu
    else:
        print("Warning: maximum outer iteration limit reached")

    if return_history:
        history = {k: np.array(v) for k, v in history.items()}
        return x, history
    return x

def phase1(x0, A, b, fs, grad_fs, hess_fs, return_history=False, **kw):
    """
    Solve min s s.t. f_i(x) <= s, Ax = b. Returns (x, s), or (x, s, history)
    if return_history is True (history["x"] then holds z = (x, s)).
    """
    n = len(x0)
    A1 = np.hstack([A, np.zeros((A.shape[0], 1))])        # [A 0]

    f0      = lambda z: z[-1]                              # objective s
    grad_f0 = lambda z: np.r_[np.zeros(n), 1.0]
    hess_f0 = lambda z: np.zeros((n + 1, n + 1))

    gs      = [lambda z, fi=fi: fi(z[:n]) - z[-1] for fi in fs]
    grad_gs = [lambda z, gi=gi: np.r_[gi(z[:n]), -1.0] for gi in grad_fs]
    hess_gs = [lambda z, hi=hi: np.pad(hi(z[:n]), ((0, 1), (0, 1))) for hi in hess_fs]

    s0 = max(fi(x0) for fi in fs) + 1                      # strictly feasible start
    z, history = barrier(np.r_[x0, s0], A1, b, f0, grad_f0, hess_f0, gs, grad_gs, hess_gs,
                         return_history=True, **kw)
    if return_history:
        return z[:n], z[-1], history
    return z[:n], z[-1]

if __name__ == "__main__":
    # Objective f_0 from Q1(a), with its gradient and Hessian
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
        c = a * b / s**2  # = e^{x1/2 + x2} / (e^{x1/2} + e^{x2})^2
        return np.array([[1.0 + 0.25 * c, -0.5 * c],
                         [-0.5 * c,       1.0 + c]])

    # Inequality constraints of Q1(d), each of the form f_i(x) <= 0.
    # fs[i], grad_fs[i] and hess_fs[i] all refer to the same constraint.
    fs = [lambda x: x[0] + x[1] - 1.5,                           # f_1
          lambda x: -0.25 * x[0] + x[1] - 2.0,                   # f_2
          lambda x: x[0]**2 / 3 + 5 * x[0] / 6 - x[1] + 1.0]     # f_3

    grad_fs = [lambda x: np.array([1.0, 1.0]),                   # grad f_1
               lambda x: np.array([-0.25, 1.0]),                 # grad f_2
               lambda x: np.array([2 * x[0] / 3 + 5 / 6, -1.0])] # grad f_3

    hess_fs = [lambda x: np.zeros((2, 2)),                       # f_1 is affine
               lambda x: np.zeros((2, 2)),                       # f_2 is affine
               lambda x: np.array([[2 / 3, 0.0],                 # hess f_3
                                   [0.0,   0.0]])]
    
    m = len(fs)
    A = np.array([[1.5, 1]])
    b = np.array([0.5])

    # ---------------- Phase I: find a strictly feasible point ----------------
    x_init = get_starting(A, b)        # satisfies Ax = b, but not f_3(x) <= 0
    x0, s, hist1 = phase1(x_init, A, b, fs, grad_fs, hess_fs, return_history=True)
    print("Phase I")
    print(f"  start x = {x_init},  f_i(x) = {np.round([fi(x_init) for fi in fs], 4)}")
    print(f"  x = {x0},  s* = {s:.6f}")
    print(f"  {len(hist1['t'])} outer iterations, {hist1['newton'].sum()} Newton steps")
    if s >= 0:
        raise SystemExit("s* >= 0: the problem has no strictly feasible point.")

    # ---------------- Phase II: solve the original problem -------------------
    x_star, hist2 = barrier(x0, A, b, f0, grad_f0, hess_f0, fs, grad_fs, hess_fs,
                            return_history=True)
    t_final = hist2["t"][-1]
    print("Phase II")
    print(f"  x* = {x_star},  f_0(x*) = {f0(x_star):.8f}")
    print(f"  f_i(x*) = {[float(fi(x_star)) for fi in fs]},  Ax* - b = {A @ x_star - b}")
    print(f"  {len(hist2['t'])} outer iterations, {hist2['newton'].sum()} Newton steps,"
          f"  final m/t = {m / t_final:.1e}")

    # ---------------- Checks ----------------
    # (1) Analytic answers from part (d): on the line x2 = 0.5 - 1.5 x1 the
    #     feasible set is a segment whose right end lies on f_3 = 0, and f_0
    #     decreases towards it, so x* is that end point.  Phase I's optimum is
    #     where f_2 = f_3 on the line, i.e. the larger root of 4x1^2 + 49x1 + 24.
    x1_r = (-7 + np.sqrt(43)) / 2
    x_an = np.array([x1_r, 0.5 - 1.5 * x1_r])
    x1_p = (-49 + np.sqrt(2017)) / 8
    s_an = -7 * x1_p / 4 - 1.5
    print("Checks")
    print(f"  phase I:  analytic s* = {s_an:.6f},  barrier - analytic = {s - s_an:.1e}")
    print(f"  phase II: analytic x* = {x_an},  |x* - x_an| = {np.abs(x_star - x_an).max():.1e}")
    print(f"            f_0(x*) - p* = {f0(x_star) - f0(x_an):.1e}  (<= m/t = {m / t_final:.1e})")

    # (2) Dual variables from the central path: lambda_i = -1 / (t f_i(x*)).
    #     They should be positive, satisfy sum_i lambda_i (-f_i) = m/t, and,
    #     together with some nu, make the Lagrangian stationary.
    lam = np.array([-1.0 / (t_final * fi(x_star)) for fi in fs])
    r = grad_f0(x_star) + sum(l * gi(x_star) for l, gi in zip(lam, grad_fs))
    nu = np.linalg.lstsq(A.T, -r, rcond=None)[0]
    print(f"  lambda = {lam},  nu = {nu}")
    print(f"  duality gap sum(lambda_i * -f_i) = {sum(l * -fi(x_star) for l, fi in zip(lam, fs)):.1e}")
    print(f"  ||grad L|| = ||grad f_0 + sum lambda_i grad f_i + A^T nu|| = {np.linalg.norm(r + A.T @ nu):.1e}")

    # ---------------- Figures ----------------
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10})

    # (a) Central paths of phase I and phase II on the feasible set
    x1 = np.linspace(-1.3, 0.6, 500)
    x2 = np.linspace(-0.1, 2.1, 500)
    X1, X2 = np.meshgrid(x1, x2)
    X = np.array([X1, X2])
    ineq = np.all([fi(X) <= 0 for fi in fs], axis=0)

    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.contour(X1, X2, f0(X), levels=12, colors="0.85", linewidths=0.6)
    ax.contourf(X1, X2, ineq.astype(float), levels=[0.5, 1.5], colors=["C0"], alpha=0.2)
    ax.plot(x1, 1.5 - x1, color="C1", lw=1, label=r"$f_1(x)=0$")
    ax.plot(x1, 2 + 0.25 * x1, color="C2", lw=1, label=r"$f_2(x)=0$")
    ax.plot(x1, x1**2 / 3 + 5 * x1 / 6 + 1, color="C4", lw=1, label=r"$f_3(x)=0$")
    ax.plot(x1, 0.5 - 1.5 * x1, "k--", lw=0.8, label=r"$Ax=b$")
    p1 = hist1["x"][:, :2]             # drop s from z = (x, s)
    ax.plot(p1[:, 0], p1[:, 1], "s-", color="C7", ms=4, lw=1, label="phase I centres")
    ax.plot(hist2["x"][:, 0], hist2["x"][:, 1], "o-", color="C3", ms=4, lw=1,
            label="phase II centres")
    ax.plot(*x_star, "*", color="C3", ms=12, label=r"$x^\star$")
    ax.annotate(r"$x^{(0)}$", x_init, textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.set_xlim(x1[0], x1[-1])
    ax.set_ylim(x2[0], x2[-1])
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_aspect("equal")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8, framealpha=1)
    fig.savefig("images/Q1e_path.png", dpi=300, bbox_inches="tight")

    # (b) Duality gap m/t against cumulative Newton steps
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    for hist, label, style in [(hist1, "phase I", "s-"), (hist2, "phase II", "o-")]:
        newton_cum = np.cumsum(hist["newton"])
        ax.step(newton_cum, m / hist["t"], style, where="post", ms=4, label=label)
    ax.axhline(1e-6, color="0.5", ls=":", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("cumulative Newton steps")
    ax.set_ylabel(r"duality gap $m/t$")
    ax.legend()
    ax.grid(True, which="major", alpha=0.3)
    fig.savefig("images/Q1e_gap.png", dpi=300, bbox_inches="tight")
    plt.show()

