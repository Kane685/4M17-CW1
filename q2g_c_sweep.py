"""
Q2(g): soft-margin SVM on two features of the Wisconsin breast cancer data set
(mean concave points and mean texture) for a range of c, with a
train / validation / test split used to choose c.

The results are cached in q2g_c_sweep_results.npz; run with --rerun to retrain.
"""
import sys
import time
import numpy as np
from sklearn.datasets import load_breast_cancer
from q2f_soft_margin_svm import train_soft_svm
from q1e_barrier import phase1
from q2e_hard_margin_svm import make_constraints

FEATURES = ["mean concave points", "mean texture"]
CS = np.logspace(-3, 3, 13)              # c = 0.001, 0.003, ..., 1000
SEED = 0
CACHE = "q2g_c_sweep_results.npz"


def load_split(return_scaler=False):
    """
    The two features of all 569 samples, split 60/20/20 at random and
    standardised with the training mean and standard deviation.
    Labels: benign = +1, malignant = -1.
    """
    data = load_breast_cancer()
    cols = [list(data.feature_names).index(f) for f in FEATURES]
    X = data.data[:, cols]
    y = np.where(data.target == 1, 1.0, -1.0)
    idx = np.random.default_rng(SEED).permutation(len(y))
    n = len(y)
    tr, va, te = idx[:int(0.6 * n)], idx[int(0.6 * n):int(0.8 * n)], idx[int(0.8 * n):]
    mean, std = X[tr].mean(0), X[tr].std(0)
    Xs = (X - mean) / std
    split = (Xs[tr], y[tr]), (Xs[va], y[va]), (Xs[te], y[te])
    return (*split, (mean, std)) if return_scaler else split


def phase1_hard_margin(X, y):
    """
    Phase I of Q1(e) applied to the hard-margin constraints
    1 - y_i (w^T x_i + b) <= s.  Returns s*: s* = 1 if the data are not
    linearly separable (w = 0, b = 0 is then optimal); if they are separable
    the problem is unbounded below.
    """
    d = X.shape[1]
    fs, grad_fs, hess_fs = make_constraints(X, y)
    return phase1(np.zeros(d + 1), np.zeros((0, d + 1)), np.zeros(0), fs, grad_fs, hess_fs)[1]


def sweep(train, val, test):
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = train, val, test
    keys = ["c", "margin", "n_sv", "n_inside", "n_mis_train",
            "acc_train", "acc_val", "acc_test", "time", "newton"]
    res = {k: [] for k in keys}
    W, B = [], []
    for c in CS:
        t0 = time.time()
        w, b, xi, lam, hist = train_soft_svm(X_tr, y_tr, c)
        dt = time.time() - t0
        acc = lambda X, y: np.mean(np.sign(X @ w + b) == y)
        # Support vectors: points on or inside the margin, y_i (w^T x_i + b) <= 1.
        # (Counting lambda_i > tol instead overcounts for large c, where the
        # tolerance eps grows with c and lambda_i of inactive points stays above tol.)
        margin_val = y_tr * (X_tr @ w + b)
        vals = [c, 1 / np.linalg.norm(w), np.sum(margin_val <= 1 + 1e-6), np.sum(xi > 1e-5),
                np.sum(margin_val < 0), acc(X_tr, y_tr), acc(X_va, y_va),
                acc(X_te, y_te), dt, hist["newton"].sum()]
        for k, v in zip(keys, vals):
            res[k].append(v)
        W.append(w)
        B.append(b)
        print(f"c = {c:9.4f}: margin = {vals[1]:.4f}, SV = {vals[2]:3d}, xi > 0: {vals[3]:3d},"
              f" misclassified = {vals[4]:2d}, acc train/val/test = "
              f"{vals[5]:.4f}/{vals[6]:.4f}/{vals[7]:.4f}  ({dt:.0f} s, {vals[9]} Newton)",
              flush=True)
    res = {k: np.array(v) for k, v in res.items()}
    res["w"], res["b"] = np.array(W), np.array(B)
    return res


def choose_c(res):
    """Highest validation accuracy; among ties the smallest c (widest margin)."""
    return np.flatnonzero(res["acc_val"] == res["acc_val"].max())[0]


if __name__ == "__main__":
    # ========================================================================
    # Computation
    # ========================================================================
    train, val, test = load_split()
    X_all = np.vstack([train[0], val[0], test[0]])
    y_all = np.r_[train[1], val[1], test[1]]

    # Phase I on the hard-margin constraints: s* = 1 means not linearly separable
    s_all, s_train = phase1_hard_margin(X_all, y_all), phase1_hard_margin(*train)

    # Train for every c (or read the cached results), then choose c on the validation set
    if "--rerun" in sys.argv:
        res = sweep(train, val, test)
        np.savez(CACHE, **res)
    else:
        res = dict(np.load(CACHE))
    best = choose_c(res)
    c_star = res["c"][best]
    n_te = len(test[1])

    # Independent check: scikit-learn's linear SVC solves the same problem with C = c
    from sklearn.svm import SVC
    dw = max(np.abs(w - SVC(kernel="linear", C=c, tol=1e-10, max_iter=10**8)
                    .fit(*train).coef_[0]).max() for c, w in zip(res["c"], res["w"]))

    # ========================================================================
    # Results
    # ========================================================================
    print(f"{len(y_all)} samples, benign (+1) / malignant (-1) = "
          f"{np.sum(y_all == 1)} / {np.sum(y_all == -1)};"
          f" train / validation / test = {len(train[1])} / {len(val[1])} / {len(test[1])}")
    print(f"phase I on the hard-margin constraints: s* = {s_all:.6f}"
          f" (all data), {s_train:.6f} (training set)")
    print(f"Chosen c = {c_star:g} (validation accuracy {res['acc_val'][best]:.4f}),"
          f" test accuracy {res['acc_test'][best]:.4f},"
          f" {round((1 - res['acc_test'][best]) * n_te)} of {n_te} test points misclassified")
    print(f"max |w - w_sklearn| over all c = {dw:.1e}")

    # ========================================================================
    # Figure 8: effect of c (images/Q2g_sweep.png)
    # ========================================================================
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 3.8))

    ax.semilogx(res["c"], res["n_sv"], "o-", color="C0", label="support vectors")
    ax.semilogx(res["c"], res["n_inside"], "s-", color="C1", label=r"margin violations ($\xi_i > 0$)")
    ax.semilogx(res["c"], res["n_mis_train"], "^-", color="C3", label="misclassified (train)")
    ax.set_xlabel(r"$c$")
    ax.set_ylabel("number of training points")
    ax2 = ax.twinx()
    ax2.semilogx(res["c"], res["margin"], "k--", lw=1.2, label=r"margin $1/\|w\|$")
    ax2.set_ylabel(r"margin $1/\|w\|$")
    ax2.set_yscale("log")
    from matplotlib.ticker import FixedLocator, NullLocator, FormatStrFormatter
    ax2.yaxis.set_major_locator(FixedLocator([0.4, 0.6, 1, 2, 4]))
    ax2.yaxis.set_minor_locator(NullLocator())
    ax2.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right", framealpha=1)
    ax.set_title("(a) margin and training points", fontsize=10)

    for key, style, lab in [("acc_train", "o-", "train"), ("acc_val", "s-", "validation"),
                            ("acc_test", "^--", "test")]:
        bx.semilogx(res["c"], res[key], style, label=lab)
    bx.axvline(c_star, color="0.5", ls=":", lw=1.2, label=rf"chosen $c = {c_star:.3g}$")
    bx.set_xlabel(r"$c$")
    bx.set_ylabel("accuracy")
    bx.legend(fontsize=8, loc="lower right", framealpha=1)
    bx.set_title("(b) accuracy", fontsize=10)

    fig.tight_layout(w_pad=4)          # room for the right-hand axis of (a)
    fig.savefig("images/Q2g_sweep.png", dpi=300, bbox_inches="tight")
    plt.show()
