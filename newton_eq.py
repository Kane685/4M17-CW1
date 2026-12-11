import numpy as np

def line_search(x, delta_x, f, grad_f, alpha=0.1, beta=0.5, max_it=25):
    """
    Backtracking line search.

    Parameters
    ----------
    x : array_like, shape (n,)
        Current point.
    delta_x : array_like, shape (n,)
        Descent direction.
    f : callable
        Objective function; f(x) -> scalar.
    grad_f : callable
        Gradient; grad_f(x) -> array_like shape (n,).
    alpha : float,
        Sufficient decrease parameter (0 < alpha < 0.5).
    beta : float,
        Shrinkage factor (0 < beta < 1).
    max_it : int,
        Maximum number of backtracking steps.

    Returns
    -------
    t : float
        Step size
    """
    t = 1

    # Precompute some constants
    fx = f(x)
    grad_fx_delta_x = np.dot(grad_f(x), delta_x)

    # Check delta_x is a descent direction
    if grad_fx_delta_x >= 0:
        raise RuntimeError("delta_x isn't a descent direction!")

    # Backtracking loop
    for it in range(max_it):
        if f(x + t * delta_x) <= fx + alpha * t * grad_fx_delta_x:
            break
        t *= beta
    else:
        print("Warning: maximum line search iteration limit reached")

    return t


def newton_eq(x_0, A, b, f, grad_f, hess_f, eps=1e-6, alpha=0.1, beta=0.5, max_it=50,
           return_iterates=False):
    """
    Newton's method for equalty constraint with backtracking line search.

    Parameters
    ----------
    x_0 : array_like, shape (n,)
        Initial point for the iteration.
    f : callable
        Objective function; f(x) → float.
    grad_f : callable
        Gradient function; grad_f(x) → ndarray of shape (n,).
    hess_f : callable
        Hessian function; hess_f(x) → ndarray of shape (n, n).
    eps : float, optional
        Stopping tolerance based on the Newton decrement λ(x). The solver stops when λ(x)^2 / 2 ≤ eps.
    alpha : float, optional
        Backtracking line search sufficient decrease parameter (0 < alpha < 0.5).
    beta : float, optional
        Backtracking line search shrinkage factor (0 < beta < 1).
    max_it : int, optional
        Maximum number of Newton iterations.
    A, b: array
        Equalty constraint Ax = b
    return_iterates : bool, optional
        If True, also return the sequence of iterates x_0, x_1, ..., x_k.

    Returns
    -------
    x : ndarray, shape (n,)
        The estimated minimiser of f.
    it : int
        Number of Newton iterations performed.
    iterates : ndarray, shape (it + 1, n)
        Only returned if return_iterates is True: every iterate, starting at x_0.
    """
    x = np.array(x_0, dtype=float)
    iterates = [x.copy()]

    for it in range(0, max_it):

        # Precompute gradient and Hessian
        g = grad_f(x)
        H = hess_f(x)

        # Newton step
        delta_x = KKT(H, A, g)

        # Newton decrement
        lmbda_sq = np.dot(delta_x, H @ delta_x)

        if lmbda_sq / 2 <= eps:
            break

        t = line_search(x, delta_x, f, grad_f, alpha, beta)

        x += t * delta_x
        iterates.append(x.copy())
    else:
        print("Warning: maximum Newton iteration limit reached")

    if return_iterates:
        return x, it, np.array(iterates)
    return x, it

def get_starting(A, b):
    """
    Get starting point with the smallest ℓ2 norm when Ax = b

    Input is matrix A and vector b

    Return x = Aᵀ(AAᵀ)⁻¹b
    """
    A = np.atleast_2d(np.asarray(A, dtype=float)) # make sure A is matrix
    b = np.atleast_1d(np.asarray(b, dtype=float)) # make sure b is vector
    return A.T @ np.linalg.solve(A @ A.T, b)

def KKT(P, A, q):
    """
    Find optimal condition by using KKT 

        [ P  A^T ] [ dx ]   [ -q ]
        [ A   0  ] [ w  ] = [  0 ]

    Input is Hessian P, gradient q and constraint matrix A

    Return newton step
    """
    P = np.atleast_2d(np.asarray(P, dtype=float))
    A = np.atleast_2d(np.asarray(A, dtype=float))
    q = np.atleast_1d(np.asarray(q, dtype=float))
    n, p = P.shape[0], A.shape[0]

    K = np.block([[P, A.T],
                  [A, np.zeros((p, p))]])
    rhs = np.concatenate([-q, np.zeros(p)])

    sol = np.linalg.solve(K, rhs)
    return sol[:n]


if __name__ == "__main__":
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

    # Starting point
    A = np.array([[1.5, 1]])
    b = np.array([0.5])
    x0 = get_starting(A, b)

    # Solve using Newton's method
    x_star, it, xs = newton_eq(x0, A, b, f_0, grad_f_0, hess_f_0, eps=1e-6,
                            return_iterates=True)

    print(f"Initial point:      {x0}")
    print(f"Converged in:       {it} iterations")
    print(f"Optimal solution:   {x_star}")
    print(f"Optimal value:      {f_0(x_star)}")
    for k, xk in enumerate(xs):
        print(f"  x_{k} = {xk},  f_0(x_{k}) = {f_0(xk):.6f}")

    # Plot the iterate sequence over level sets of f_0, with the constraint Ax = b
    import matplotlib.pyplot as plt

    x1 = np.linspace(-1.0, 1.5, 400)
    x2 = np.linspace(-1.5, 1.0, 400)
    X1, X2 = np.meshgrid(x1, x2)
    F = f_0(np.array([X1, X2]))  # f_0 works elementwise on the grid

    # Small figure size so the text stays legible when shrunk to ~5.5 cm in the report
    plt.rcParams.update({"font.size": 10})
    fig, ax = plt.subplots(figsize=(4, 3.8))
    cs = ax.contour(X1, X2, F, levels=14, cmap="viridis", linewidths=0.8)
    ax.clabel(cs, inline=True, fontsize=7, fmt="%.2f")
    ax.plot(x1, (b[0] - A[0, 0] * x1) / A[0, 1], "k--", linewidth=1, label=r"$Ax = b$")
    ax.plot(xs[:, 0], xs[:, 1], "o-", color="C3", markersize=5, label="Newton iterates")
    ax.annotate(r"$x^{(0)}$", xs[0], textcoords="offset points", xytext=(6, 6), color="C3")
    ax.annotate(rf"$x^{{({len(xs) - 1})}} \approx x^\star$", xs[-1],
                textcoords="offset points", xytext=(10, 0), ha="left", va="center", color="C3")
    ax.set_xlim(x1[0], x1[-1])
    ax.set_ylim(x2[0], x2[-1])
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_aspect("equal")
    ax.legend(loc="upper right", framealpha=1)
    fig.savefig("images/Q1c.png", dpi=300, bbox_inches="tight")
    plt.show()
