"""
Q2(g): plot the soft-margin hyperplanes found in q2g_c_sweep.py directly in the
plane of the two features (in their original units).

One row of panels, one per value of c in C_SHOW, each showing the training
data, the hyperplane, the margin (shaded) and the misclassified training
points (circled).  The panel of the c chosen on the validation set is marked.

Reads the cached results in q2g_c_sweep_results.npz (run q2g_c_sweep.py --rerun first).
"""
import numpy as np
import matplotlib.pyplot as plt
from q2g_c_sweep import load_split, choose_c, FEATURES, CACHE

C_SHOW = [0.01, 0.1, 1000.0]       # c = 1 is omitted: its hyperplane almost coincides with c = 1000


def line_original_units(w, b, mean, std, level, x1):
    """
    Points x2(x1) on w^T z + b = level, where z = (x - mean)/std are the
    standardised features and x the original ones.
    """
    # w1 (x1 - m1)/s1 + w2 (x2 - m2)/s2 + b = level
    return mean[1] + std[1] / w[1] * (level - b - w[0] * (x1 - mean[0]) / std[0])


if __name__ == "__main__":
    # ========================================================================
    # Computation
    # ========================================================================
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te), (mean, std) = load_split(return_scaler=True)
    res = dict(np.load(CACHE))
    best = choose_c(res)
    to_orig = lambda Z: Z * std + mean

    P_all = to_orig(np.vstack([X_tr, X_va, X_te]))
    lo, hi = P_all.min(0), P_all.max(0)
    pad = 0.05 * (hi - lo)
    x1 = np.linspace(lo[0] - pad[0], hi[0] + pad[0], 300)
    P_tr = to_orig(X_tr)

    # ========================================================================
    # Figure 9: hyperplanes for selected c (images/Q2g_hyperplanes.png)
    # ========================================================================
    plt.rcParams.update({"font.size": 10})
    n = len(C_SHOW)
    fig, axes = plt.subplots(1, n, figsize=(3.7 * n, 3.9), sharex=True, sharey=True)
    for ax, c, tag in zip(axes, C_SHOW, "abcd"):
        k = int(np.argmin(np.abs(np.log10(res["c"]) - np.log10(c))))
        w, b = res["w"][k], res["b"][k]
        lower = line_original_units(w, b, mean, std, -1, x1)
        upper = line_original_units(w, b, mean, std, 1, x1)
        ax.fill_between(x1, np.minimum(lower, upper), np.maximum(lower, upper),
                        color="0.88", zorder=0, label="margin")
        ax.plot(x1, line_original_units(w, b, mean, std, 0, x1), "k", lw=1.4, label="hyperplane")
        for cls, col, name in [(1, "C0", "benign"), (-1, "C3", "malignant")]:
            sel = y_tr == cls
            ax.scatter(*P_tr[sel].T, s=12, color=col, alpha=0.6, edgecolors="none",
                       label=name, zorder=3)
        wrong = np.sign(X_tr @ w + b) != y_tr
        ax.scatter(*P_tr[wrong].T, s=60, facecolors="none", edgecolors="k", lw=0.9,
                   label="misclassified", zorder=4)
        chosen = " (chosen)" if k == best else ""
        ax.set_title(f"({tag}) $c = {res['c'][k]:g}${chosen}\nmargin {res['margin'][k]:.2f}, "
                     f"accuracy {100 * res['acc_train'][k]:.1f} / {100 * res['acc_val'][k]:.1f}"
                     f" / {100 * res['acc_test'][k]:.1f}%", fontsize=9,
                     fontweight="bold" if chosen else "normal")
        ax.set_xlim(x1[0], x1[-1])
        ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    for ax in axes:
        ax.set_xlabel(FEATURES[0])
    axes[0].set_ylabel(FEATURES[1])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig("images/Q2g_hyperplanes.png", dpi=300, bbox_inches="tight")
    plt.show()
