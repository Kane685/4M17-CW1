# 4M17 Coursework 1: Convex optimisation solver and support vector machines

This folder contains the code for both questions of the coursework:

- **Question 1**: Newton's method, equality-constrained Newton's method and the log-barrier method with phase I.
- **Question 2**: hard-margin and soft-margin support vector machines (SVMs) trained with the barrier method from Question 1.

Every script is self-contained. It prints the numbers quoted in the report and saves the figures used in the report to `images/`.

The `__main__` block of each script is split into up to three parts, marked by `# ====` comment banners:

- **Computation** solves the problem and runs the checks, without printing anything.
- **Results** prints the numbers quoted in the report.
- **Figure** draws the figure used in the report. Each Figure banner gives the figure number in the report and the image file.

## Requirements

Python 3 with:

| Package | Used for |
|---|---|
| `numpy` | everything |
| `matplotlib` | all figures |
| `scipy` | `brentq` root finding in `q1g_feasible_set.py`; SLSQP cross-checks in `q1f_barrier.py`, `q2e_hard_margin_svm.py` and `q2f_soft_margin_svm.py` |
| `scikit-learn` | breast cancer data set and the reference `SVC` solver in `q2g_c_sweep.py` |

Install with `pip install numpy scipy matplotlib scikit-learn`.

## How to run

Run each script from this folder, because paths such as `images/` and `part_e_training_data.csv` are relative to it:

```bash
python q1ac_checks.py           # Q1(a), Q1(c): correctness checks
python q1b_newton.py            # Q1(b): Newton's method
python q1c_newton_eq.py         # Q1(c): equality-constrained Newton's method
python q1d_feasible_set.py      # Q1(d): feasible set
python q1e_barrier.py           # Q1(e): barrier method with phase I
python q1f_barrier.py           # Q1(f): barrier method without Ax = b
python q1g_feasible_set.py      # Q1(g): feasible set with Ax = b restored
python q2e_hard_margin_svm.py   # Q2(e): hard-margin SVM
python q2f_soft_margin_svm.py   # Q2(f): soft-margin SVM, effect of c with an outlier
python q2g_c_sweep.py           # Q2(g): sweep over c (reads the cached results)
python q2g_hyperplanes.py       # Q2(g): hyperplanes for selected c
```

Each file name starts with the part of the question it belongs to (`q1e_...` is Question 1(e)), followed by what it does.

All scripts finish within seconds, except `q2g_c_sweep.py --rerun` (about 5 minutes, see below).

## Overview by question

| Question | Files | Figures (report figure number) |
|---|---|---|
| Q1(a) | `q1ac_checks.py` | none |
| Q1(b) | `q1b_newton.py` | `Q1b.png` (Fig. 1) |
| Q1(c) | `q1c_newton_eq.py`, `q1ac_checks.py` | `Q1c.png` (Fig. 2) |
| Q1(d) | `q1d_feasible_set.py` | `Q1d.png` (Fig. 3) |
| Q1(e) | `q1e_barrier.py` | `Q1e_path.png` (Fig. 4) |
| Q1(f) | `q1f_constraints.py`, `q1f_barrier.py` | `Q1f_path.png` (Fig. 5) |
| Q1(g) | `q1g_feasible_set.py` | `Q1g.png` (Fig. 6) |
| Q1(h), (i) | none (theory) | none |
| Q2(a)–(d) | none (theory) | none |
| Q2(e) | `q2e_hard_margin_svm.py` | `Q2e.png` (Fig. 7) |
| Q2(f) | `q2f_soft_margin_svm.py` | none |
| Q2(g) | `q2f_soft_margin_svm.py`, `q2g_c_sweep.py`, `q2g_hyperplanes.py` | `Q2g_sweep.png` (Fig. 8), `Q2g_hyperplanes.png` (Fig. 9) |
| Q2(h) | none (theory; the numerical check uses the output of `q2e_hard_margin_svm.py`) | none |

All figures are saved in `images/`.

## Solver modules

These files define the solvers. The other scripts import them.

### `q1b_newton.py`: unconstrained Newton's method (Q1(b))

The solver provided on Moodle. Two changes were made: the plotting code in `__main__` saves the figure, and the objective of Question 1 is defined at module level so that the other scripts can import it.

- `line_search(x, delta_x, f, grad_f, alpha=0.1, beta=0.5, max_it=25)`: backtracking line search. Returns the step size $t$.
- `newton(x_0, f, grad_f, hess_f, eps=1e-6, alpha=0.1, beta=0.5, max_it=50, return_iterates=False)`: Newton's method, stopped when $\lambda(x)^2/2 \le \epsilon$. Returns `(x, it)`, or `(x, it, iterates)`.
- `f_0(x)`, `grad_f_0(x)`, `hess_f_0(x)`: the objective $f_0$ of Question 1, with its gradient and Hessian. These work elementwise on arrays of points, which the plotting code uses.

Running it minimises $f_0(x) = \log(e^{x_1/2} + e^{x_2}) + \tfrac12\|x\|^2$ from $x^{(0)} = (-1.5, 1)$, prints the iterates and saves `images/Q1b.png`.

### `q1c_newton_eq.py`: equality-constrained Newton's method (Q1(c))

- `newton_eq(x_0, A, b, f, grad_f, hess_f, eps=1e-6, alpha=0.1, beta=0.5, max_it=50, return_iterates=False)`: computes each step by solving the KKT system $\begin{bmatrix} H & A^\top \\ A & 0 \end{bmatrix} \begin{bmatrix} \Delta x \\ \nu \end{bmatrix} = \begin{bmatrix} -g \\ 0 \end{bmatrix}$. Returns `(x, it)`, or `(x, it, iterates)`.
- `KKT(P, A, q)`: assembles and solves the KKT system above and returns $\Delta x$.
- `get_starting(A, b)`: minimum-norm feasible point $x = A^\top(AA^\top)^{-1}b$.
- `line_search` is imported from `q1b_newton.py`.

**No equality constraint.** Pass `A = np.zeros((0, n))` and `b = np.zeros(0)`, which is an $A$ with zero rows. The KKT system then reduces to the unconstrained step $H\,\Delta x = -g$, so the same solver covers both cases. An all-zero $A$ with one row would make the KKT matrix singular.

Running it minimises $f_0$ subject to $1.5x_1 + x_2 = 0.5$ and saves `images/Q1c.png`.

### `q1e_barrier.py`: barrier method and phase I (Q1(e))

- `make_barrier(f0, grad_f0, hess_f0, fs, grad_fs, hess_fs)`: returns functions for the value, gradient and Hessian of $t f_0(x) - \sum_i \log(-f_i(x))$. The value is $+\infty$ outside the domain, so the line search never leaves it.
- `barrier(x_0, A, b, f0, grad_f0, hess_f0, fs, grad_fs, hess_fs, eps=1e-6, alpha=0.1, beta=0.5, mu=15, t=1.0, max_it=50, return_history=False)`: barrier method. Each centering step calls `newton_eq`, warm-started from the previous centre. The method stops when $m/t \le \epsilon$. The history records the centres, the values of $t$ and the number of Newton steps per centering.
- `phase1(x0, A, b, fs, grad_fs, hess_fs, return_history=False, **kw)`: solves $\min s$ s.t. $f_i(x) \le s$, $Ax = b$ by calling `barrier` on $z = (x, s)$, starting from $s_0 = \max_i f_i(x_0) + 1$. Returns `(x, s)`, or `(x, s, history)`. If $s < 0$, then $x$ is strictly feasible for the original problem.

**Interface.** Inequality constraints are passed as three parallel lists of functions: `fs[i]` is $f_i$, `grad_fs[i]` is $\nabla f_i$ and `hess_fs[i]` is $\nabla^2 f_i$. The same code therefore handles any number of constraints.

Running it solves the problem of Q1(d) and (e): phase I, then the barrier method. It checks the result against the analytic solution, prints the dual variables $\lambda_i = -1/(t f_i)$ and the duality gap, and saves `images/Q1e_path.png`, which shows the central paths of both phases.

### `q2f_soft_margin_svm.py`: soft-margin SVM (Q2(f), (g))

- `train_soft_svm(X, y, c, **kw)`: solves $\min \tfrac12\|w\|^2 + c\sum_i \xi_i$ s.t. $y_i(w^\top x_i + b) \ge 1 - \xi_i$, $\xi \succeq 0$ with `barrier`. Returns `w, b, xi, lam, hist`, where `lam` contains the dual variables of the margin constraints.
  - The variable is $z = (w, b, \xi)$. There are $2m$ affine constraints and no equality constraint.
  - $w = 0$, $b = 0$, $\xi_i = 2$ is strictly feasible, so no phase I is needed.
  - Because the objective grows with $c$, the defaults are $\epsilon = 10^{-6}\max(1, c)$ and $t^{(0)} = 1/\max(1, c)$. With an absolute tolerance, large $c$ makes the barrier Hessian badly conditioned. Both defaults can be overridden through `**kw`.

Running it is a check of the solver only and produces no figure. It trains the soft-margin SVM on the Q2(e) data, with and without an added outlier, for $c = 0.05, 1, 100$, confirms that large $c$ recovers the hard-margin solution on the separable data, and checks one case against SciPy's SLSQP.

## Question-specific scripts

### `q1ac_checks.py`: correctness checks (Q1(a), (c))

- `check_derivatives()`: compares the analytic gradient and Hessian of $f_0$ with central finite differences at 100 random points.
- `check_equality_solution(A, b)`: for the Q1(c) solution, computes the KKT residual $\|\nabla f_0(x^\star) + A^\top \nu^\star\|$ and the multiplier $\nu^\star$. It also performs an independent grid search over the one-dimensional problem obtained by eliminating $x_2$.

### `q1d_feasible_set.py`: feasible set of Q1(d)

Defines the constraint data of Q1(d), which `q1e_barrier.py` and the other `q1*_feasible_set.py` scripts import: `A`, `b`, `line(x1)` (the line $Ax = b$), `f_1`, `f_2`, `f_3` with their gradients and Hessians, and the lists `fs`, `grad_fs`, `hess_fs`.

When run, it computes the feasible segment on the line $Ax = b$ analytically. It runs from $(-0.857, 1.786)$, where $f_2$ is active, to $(-0.221, 0.832)$, where $f_3$ is active. The script plots this segment, the constraint boundaries and the level sets of $f_0$, and saves `images/Q1d.png`.

### `q1f_constraints.py`, `q1f_barrier.py`: non-convex constraint, no equality constraint (Q1(f))

In Q1(f) $f_3$ is replaced by $\sin(4x_1) + \tfrac13 x_1^2 + \tfrac56 x_1 - x_2 + 1$ and $Ax = b$ is removed.

- `q1f_constraints.py` is a module only, with no `__main__`. It defines the new `f_3`, its gradient and Hessian, and the lists `fs`, `grad_fs`, `hess_fs`, reusing `f_1` and `f_2` from `q1d_feasible_set.py`.
- `q1f_barrier.py` runs phase I and the barrier method with `A = np.zeros((0, 2))`. It checks the result against SLSQP started from a grid of points, which finds both local minima. It also records every Newton iterate, to show that they all lie where $f_3$ is locally convex, and restarts phase II inside the left-hand lobe to show that this gives the inferior local minimum. It saves `images/Q1f_path.png`, which shows the feasible set and both central paths.

### `q1g_feasible_set.py`: feasible set of Q1(g)

Adds $Ax = b$ back to the problem of Q1(f), importing the line from `q1d_feasible_set.py` and the constraints from `q1f_constraints.py`. It finds the feasible segment on the line by bisection (`brentq`), which gives $x_1 \in [-0.857, -0.0801]$. It also prints the optimum and the interval on which $f_3$ is non-convex along the line, and saves `images/Q1g.png`. That figure has two panels: the feasible set in the plane, and the constraints restricted to the line.

### `q2e_hard_margin_svm.py`: hard-margin SVM (Q2(e))

Trains the hard-margin SVM on `part_e_training_data.csv`, which has 20 points in $\mathbb{R}^2$, with $z = (w, b)$ and `A = np.zeros((0, 3))`.

- `make_constraints(X, y)`: hard-margin constraints $1 - y_i(w^\top x_i + b) \le 0$ as lists for `barrier`, for data of any dimension. `q2g_c_sweep.py` also uses them.
- `load_training_data()`: reads `part_e_training_data.csv`. `q2f_soft_margin_svm.py` also uses it.

- **Phase I.** The data are separable, so the phase I problem is unbounded below. It is therefore solved with the extra constraint $\|z\| \le 10$, which does not affect the result.
- **Output.** The script prints $w$, $b$, the margin $1/\|w\|$, the classification of $(-2, 0.5)$ and $(3, 0)$, the support vectors and their dual variables.
- **Checks.** It verifies $w = \sum_i \lambda_i y_i x_i$ and $\sum_i \lambda_i y_i = 0$, and compares the primal and dual objectives (used in Q2(h)) and the solution from SLSQP.
- **Figure.** It saves `images/Q2e.png`.

### `q2g_c_sweep.py`: soft-margin SVM for a range of $c$ (Q2(g))

- **Data.** The Wisconsin breast cancer data set from scikit-learn, restricted to two features (`mean concave points`, `mean texture`). Benign is $+1$ and malignant is $-1$. The data are split at random (seed 0) into 341 training, 114 validation and 114 test samples. Both features are standardised with the training statistics.
- `load_split(return_scaler=False)`: returns the three sets, and optionally the training mean and standard deviation.
- `phase1_hard_margin(X, y)`: applies `phase1` to the hard-margin constraints from `q2e_hard_margin_svm.make_constraints`. It returns $s^\star = 1$, which shows the data are not linearly separable.
- `sweep(...)`: trains `train_soft_svm` for 13 values of $c$ from $10^{-3}$ to $10^{3}$. For each value it records the margin, support vectors, margin violations, training misclassifications and train, validation and test accuracy.
- `choose_c(res)`: selects $c$ by validation accuracy, taking the smallest $c$ among ties.

When run, it also checks every solution against scikit-learn's `SVC` (linear kernel, $C = c$). The results are cached in `q2g_c_sweep_results.npz`. Running the script without arguments reads the cache and redraws `images/Q2g_sweep.png`. Running `python q2g_c_sweep.py --rerun` retrains everything, which takes about 5 minutes.

### `q2g_hyperplanes.py`: soft-margin hyperplanes (Q2(g))

Reads `q2g_c_sweep_results.npz` and draws the hyperplanes and margins directly in the plane of the two features, in original units. It produces one panel per $c$ in `C_SHOW` (default $0.01, 0.1, 1000$), marks the chosen $c$, and saves `images/Q2g_hyperplanes.png`.

## Data and cached results

| File | Contents |
|---|---|
| `part_e_training_data.csv` | Q2(e) training data from Moodle: columns `x_1, x_2, y` with $y \in \{-1, 1\}$ |
| `q2g_c_sweep_results.npz` | Q2(g) sweep results, written by `q2g_c_sweep.py --rerun` and read by `q2g_c_sweep.py` and `q2g_hyperplanes.py` |

## Dependencies between files

Each file imports from the files listed after the arrow.

```
q1ac_checks.py          <- q1b_newton.py, q1c_newton_eq.py
q1c_newton_eq.py        <- q1b_newton.py   (line_search, f_0 and its derivatives)
q1d_feasible_set.py     <- q1b_newton.py   (f_0, for the contour plot)
q1e_barrier.py          <- q1c_newton_eq.py   (__main__ also uses q1b_newton.py, q1d_feasible_set.py)
q1f_constraints.py      <- q1d_feasible_set.py
q1f_barrier.py          <- q1b_newton.py, q1c_newton_eq.py, q1e_barrier.py, q1f_constraints.py
q1g_feasible_set.py     <- q1b_newton.py, q1d_feasible_set.py, q1f_constraints.py
q2e_hard_margin_svm.py  <- q1e_barrier.py
q2f_soft_margin_svm.py  <- q1e_barrier.py   (__main__ also uses q2e_hard_margin_svm.py)
q2g_c_sweep.py          <- q1e_barrier.py, q2e_hard_margin_svm.py, q2f_soft_margin_svm.py
q2g_hyperplanes.py      <- q2g_c_sweep.py
```

## Performance note

The barrier method loops over the constraint functions in Python to assemble the Hessian, and solves a dense KKT system at every Newton step. For Q2(g) this means 344 variables and 682 constraints, and each fit takes about 20 to 35 seconds. Q1(i) of the report discusses this bottleneck and how sparse or iterative linear solvers would scale better.
