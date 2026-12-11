"""
Correctness checks quoted in the report for Q1(a) and Q1(c).

(a) Gradient and Hessian of f_0 against central finite differences.
(c) KKT residual of the equality-constrained solution, and an independent
    grid search over the 1-D problem obtained by eliminating x_2.
"""
import numpy as np

from newton_eq import newton_eq, get_starting, KKT

# Same f_0, gradient and Hessian as in newton.py / newton_eq.py

def f_0(x):
    """
    Objective function: f_0(x) = log(e^{x1/2} + e^{x2}) + 1/2 ||x||_2^2.
    """
    return np.log(np.exp(0.5 * x[0]) + np.exp(x[1])) + 0.5 * (x[0]**2 + x[1]**2)


def grad_f_0(x):
    """
    Gradient of f_0 (report eq. 2).
    """
    a, b = np.exp(0.5 * x[0]), np.exp(x[1])
    s = a + b
    return np.array([0.5 * a / s + x[0],
                     b / s + x[1]])


def hess_f_0(x):
    """
    Hessian of f_0 (report eq. 3).
    """
    a, b = np.exp(0.5 * x[0]), np.exp(x[1])
    s = a + b
    c = a * b / s**2  # = e^{x1/2 + x2} / (e^{x1/2} + e^{x2})^2
    return np.array([[1.0 + 0.25 * c, -0.5 * c],
                     [-0.5 * c,       1.0 + c]])


def check_derivatives(n_points=100, h=1e-5, seed=0):
    """
    Compare grad_f_0 with central differences of f_0, and hess_f_0 with
    central differences of grad_f_0, at random points in [-3, 3]^2.

    Returns the largest absolute discrepancy for the gradient and the Hessian.
    """
    rng = np.random.default_rng(seed)
    E = np.eye(2)
    err_g = err_H = 0.0
    for _ in range(n_points):
        x = rng.uniform(-3, 3, size=2)
        g_fd = np.array([(f_0(x + h * e) - f_0(x - h * e)) / (2 * h) for e in E])
        # Column j of the Hessian is the derivative of the gradient along e_j
        H_fd = np.column_stack([(grad_f_0(x + h * e) - grad_f_0(x - h * e)) / (2 * h)
                                for e in E])
        err_g = max(err_g, np.abs(g_fd - grad_f_0(x)).max())
        err_H = max(err_H, np.abs(H_fd - hess_f_0(x)).max())
    return err_g, err_H


def check_equality_solution(A, b):
    """
    Solve min f_0 s.t. Ax = b with newton_eq, then check the solution:
      * feasibility ||Ax* - b||,
      * KKT residual ||grad f_0(x*) + A^T nu*||, with nu* the least-squares fit,
      * the decrement lambda^2/2 at x*,
      * an independent grid search over min_{x1} f_0(x1, (b - A[0,0] x1) / A[0,1]),
        which uses only f_0 (no gradient, Hessian or KKT system).
    Assumes A is 1x2, as in Q1(c).
    """
    x_star, _ = newton_eq(get_starting(A, b), A, b, f_0, grad_f_0, hess_f_0, eps=1e-6)

    # KKT stationarity: grad f_0(x*) must lie in the range of A^T
    g = grad_f_0(x_star)
    nu = np.linalg.lstsq(A.T, -g, rcond=None)[0]
    kkt_res = np.linalg.norm(g + A.T @ nu)

    # Newton decrement at the returned point
    H = hess_f_0(x_star)
    dx = KKT(H, A, g)
    lmbda_sq_half = 0.5 * dx @ H @ dx

    # Independent check: eliminate x2 = (b - a1 x1) / a2 and search over x1
    x1 = np.linspace(-2, 2, 4_000_001)  # spacing 1e-6
    x2 = (b[0] - A[0, 0] * x1) / A[0, 1]
    phi = f_0(np.array([x1, x2]))
    i = phi.argmin()
    x_grid = np.array([x1[i], x2[i]])

    return {
        "x_star": x_star,
        "f_star": f_0(x_star),
        "feasibility": np.linalg.norm(A @ x_star - b),
        "nu_star": nu,
        "kkt_residual": kkt_res,
        "lambda_sq_half": lmbda_sq_half,
        "x_grid": x_grid,
        "f_grid": phi[i],
    }


if __name__ == "__main__":
    print("Q1(a): finite-difference check (100 random points in [-3, 3]^2, h = 1e-5)")
    err_g, err_H = check_derivatives()
    print(f"  max |grad error| = {err_g:.2e}")
    print(f"  max |Hess error| = {err_H:.2e}")

    print("\nQ1(c): checks on the equality-constrained solution")
    A = np.array([[1.5, 1.0]])
    b = np.array([0.5])
    r = check_equality_solution(A, b)
    print(f"  x*                      = {r['x_star']},  f_0(x*) = {r['f_star']:.10f}")
    print(f"  ||Ax* - b||             = {r['feasibility']:.2e}")
    print(f"  nu*                     = {r['nu_star'][0]:.4f}")
    print(f"  ||grad f_0 + A^T nu*||  = {r['kkt_residual']:.2e}")
    print(f"  lambda^2/2 at x*        = {r['lambda_sq_half']:.2e}")
    print(f"  grid-search minimiser   = {r['x_grid']},  f_0 = {r['f_grid']:.10f}")
    print(f"  |x* - x_grid|           = {np.abs(r['x_star'] - r['x_grid']).max():.2e}")
    print(f"  f_0(x*) - f_grid        = {r['f_star'] - r['f_grid']:.2e}")
