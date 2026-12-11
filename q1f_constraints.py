"""
Q1(f): constraints of the problem

    minimise f_0(x)  s.t.  f_i(x) <= 0 (i = 1, 2, 3)

with
    f_1(x) = x1 + x2 - 3/2
    f_2(x) = -x1/4 + x2 - 2
    f_3(x) = sin(4 x1) + x1^2/3 + 5 x1/6 - x2 + 1     (non-convex)
"""
import numpy as np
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
