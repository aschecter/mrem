"""
Structural modality tests on the per-developer coefficient cloud from the
hierarchical REM fit. Tests whether the cloud is statistically multimodal
without using any model-imposed class labels.

Two tests, applied to univariate projections:
  - Hartigan's dip test (diptest package): test of unimodality
  - Silverman's bandwidth test: smaller bandwidth needed for multimodality

Projections tested:
  - Each individual coefficient column
  - First few principal components
  - Each side's PC1
"""
from __future__ import annotations
import sys
import numpy as np
import pandas as pd
import diptest
from sklearn.decomposition import PCA

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "py_outputs_mrem"


def silverman_bandwidth_test(x: np.ndarray, n_boot: int = 200,
                             seed: int = 42) -> float:
    """Silverman bandwidth test of unimodality via parametric bootstrap.
    Null: f is unimodal. Compute critical bandwidth h_crit (smallest h
    such that KDE_{h} has exactly 1 mode). Test stat = h_crit. p-value
    via bootstrap from rescaled-to-h_crit-bandwidth-Gaussian-mixture.
    Smaller h_crit relative to bootstrap -> reject unimodality.

    Simplified version: just return h_crit and the empirical SD ratio
    (h_crit / sd(x)). This is a heuristic; full bootstrap is expensive."""
    rng = np.random.default_rng(seed)
    sd = float(np.std(x))
    n = len(x)
    # Find smallest h with 1 mode by bisection
    def n_modes(x_data, h):
        grid = np.linspace(np.min(x_data) - 3 * h, np.max(x_data) + 3 * h, 500)
        # KDE with Gaussian kernel
        diffs = (grid[:, None] - x_data[None, :]) / h
        f = np.exp(-0.5 * diffs * diffs).sum(axis=1) / (n * h * np.sqrt(2 * np.pi))
        # Count local maxima
        modes = 0
        for i in range(1, len(grid) - 1):
            if f[i] > f[i - 1] and f[i] > f[i + 1]:
                modes += 1
        return modes

    h_lo, h_hi = 1e-4 * sd, 5 * sd
    for _ in range(40):
        h_mid = 0.5 * (h_lo + h_hi)
        if n_modes(x, h_mid) <= 1:
            h_hi = h_mid
        else:
            h_lo = h_mid
    h_crit = h_hi
    return float(h_crit), float(sd), float(h_crit / sd)


def main():
    print(f"Loading per-dev coefficients from {OUT_DIR}/ ...")
    bdev = pd.read_csv(f"{OUT_DIR}/hier_beta_dev.csv")
    adev = pd.read_csv(f"{OUT_DIR}/hier_alpha_dev.csv")

    combined = pd.concat([bdev, adev], axis=1)
    pred_names = list(combined.columns)
    X = combined.values

    print(f"D = {X.shape[0]}, P = {X.shape[1]}")
    print()

    # --- Test 1: Hartigan's dip on each predictor's per-dev distribution ---
    print("=" * 80)
    print("HARTIGAN'S DIP TEST (per-coefficient marginal distributions)")
    print("=" * 80)
    print("H0: distribution is unimodal. Reject if p < 0.05.")
    print()
    rows = []
    for j, name in enumerate(pred_names):
        col = X[:, j]
        try:
            d, p = diptest.diptest(col)
            rows.append((name, d, p, "MULTIMODAL" if p < 0.05 else "unimodal"))
        except Exception as e:
            rows.append((name, np.nan, np.nan, f"err: {e}"))
    dip_df = pd.DataFrame(rows, columns=["predictor", "dip_stat", "p_value", "verdict"])
    dip_df = dip_df.sort_values("p_value").reset_index(drop=True)
    with pd.option_context("display.float_format", "{:.4f}".format):
        print(dip_df.to_string(index=False))
    n_multi = (dip_df["p_value"] < 0.05).sum()
    print(f"\n{n_multi} / {len(dip_df)} predictor marginals reject unimodality at p<0.05.")

    # --- Test 2: Hartigan's dip on principal components ---
    print("\n" + "=" * 80)
    print("HARTIGAN'S DIP TEST (top principal components of per-dev cloud)")
    print("=" * 80)
    Xs = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)
    pca = PCA(n_components=min(8, X.shape[1]))
    Z = pca.fit_transform(Xs)
    print(f"Variance explained by top 8 PCs: {pca.explained_variance_ratio_.round(3)}")
    print(f"Cumulative: {pca.explained_variance_ratio_.cumsum().round(3)}")
    print()
    rows = []
    for k in range(Z.shape[1]):
        d, p = diptest.diptest(Z[:, k])
        rows.append((f"PC{k+1}", float(pca.explained_variance_ratio_[k]),
                     d, p, "MULTIMODAL" if p < 0.05 else "unimodal"))
    pc_df = pd.DataFrame(rows, columns=["component", "var_ratio", "dip_stat", "p_value", "verdict"])
    with pd.option_context("display.float_format", "{:.4f}".format):
        print(pc_df.to_string(index=False))

    # --- Test 3: Silverman bandwidth heuristic on top PCs ---
    print("\n" + "=" * 80)
    print("SILVERMAN BANDWIDTH HEURISTIC (top PCs)")
    print("=" * 80)
    print("h_crit / sd: smaller ratio -> harder to fit unimodal KDE -> multimodal evidence.")
    print("Reference: Gaussian gives ratio ~0.9; bimodal mixture gives much smaller ratio.")
    print()
    rows = []
    for k in range(min(5, Z.shape[1])):
        h_crit, sd, ratio = silverman_bandwidth_test(Z[:, k])
        rows.append((f"PC{k+1}", h_crit, sd, ratio,
                     "MULTIMODAL" if ratio < 0.5 else
                     ("possibly bimodal" if ratio < 0.7 else "unimodal-like")))
    sil_df = pd.DataFrame(rows, columns=["component", "h_crit", "sd", "ratio", "verdict"])
    with pd.option_context("display.float_format", "{:.4f}".format):
        print(sil_df.to_string(index=False))

    # Save
    dip_df.to_csv(f"{OUT_DIR}/modality_dip_per_predictor.csv", index=False)
    pc_df.to_csv(f"{OUT_DIR}/modality_dip_pc.csv", index=False)
    sil_df.to_csv(f"{OUT_DIR}/modality_silverman_pc.csv", index=False)

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    n_pred_multi = (dip_df["p_value"] < 0.05).sum()
    n_pc_multi = (pc_df["p_value"] < 0.05).sum()
    print(f"Predictor-level dip tests: {n_pred_multi} / {len(dip_df)} reject unimodality")
    print(f"PC-level dip tests:        {n_pc_multi} / {len(pc_df)} reject unimodality")

    if n_pred_multi == 0 and n_pc_multi == 0:
        print("\nVERDICT: No detectable multimodality in the per-dev coefficient cloud.")
        print("The cloud is consistent with continuous heterogeneity (a single broad")
        print("distribution rather than discrete kinds).")
        print("Caveat: hierarchical-REM shrinkage compresses cloud and could mask")
        print("real multimodality.")
    elif n_pred_multi >= 3 or n_pc_multi >= 1:
        print("\nVERDICT: Detectable multimodality on multiple dimensions of the cloud.")
        print("Discrete-types interpretation has structural support beyond MREM's K=2 partition.")
    else:
        print("\nVERDICT: Limited multimodality evidence — borderline.")
        print("Cloud may be approximately continuous with minor irregularities.")


if __name__ == "__main__":
    main()
