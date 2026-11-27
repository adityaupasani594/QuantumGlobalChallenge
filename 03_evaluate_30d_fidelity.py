"""
Q-Aug — Stage 3B: Comprehensive Full 30-D Statistical Fidelity & Diversity Suite

Evaluates 30-dimensional synthetic fraud samples (Q-Aug vs Classical GAN vs SMOTE)
against unseen real fraud transactions (data/prepared/fraud_fidelity_holdout.csv)
across ALL 30 features (V1..V28, Time, Amount).

Metrics Computed:
1. Per-feature Kolmogorov-Smirnov (KS) statistic & p-value (alpha=0.05 pass rate)
2. Per-feature Wasserstein distance (Earth Mover's Distance) & Mean 30D Wasserstein
3. 30-Dimensional Multivariate Maximum Mean Discrepancy (MMD) with multi-scale RBF
4. Mean Absolute Error in feature means & standard deviation ratios (std_gen / std_real)
5. 30x30 Pairwise feature correlation matrix absolute difference (Mean & Max)
6. Synthetic Sample Diversity: Average pairwise Euclidean distance within synthetic samples
   vs within real fraud samples (diversity ratio to test mode collapse)

Outputs:
- results/tables/fidelity_30d_results.csv
- results/tables/fidelity_30d_summary.json
- results/figures/fidelity_30d_ks_wasserstein.png
- results/figures/fidelity_30d_correlation_heatmaps.png
- results/figures/fidelity_30d_feature_distributions.png
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# pyrefly: ignore [missing-import]
import joblib
# pyrefly: ignore [missing-import]
import matplotlib.pyplot as plt
# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
import pandas as pd
# pyrefly: ignore [missing-import]
from scipy import stats
# pyrefly: ignore [missing-import]
from scipy.spatial.distance import pdist

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
PREPARED_DIR = DATA_DIR / "prepared"
AUGMENTED_DIR = DATA_DIR / "augmented"
RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

HOLDOUT_CSV = PREPARED_DIR / "fraud_fidelity_holdout.csv"
SCALER_PATH = PREPARED_DIR / "minmax_scaler.joblib"
FEATURES_PATH = PREPARED_DIR / "selected_qubit_features.json"

QAUG_SYNTH_CSV = AUGMENTED_DIR / "qaug_synthetic_fraud_30d.csv"
CGAN_SYNTH_CSV = AUGMENTED_DIR / "cgan_synthetic_fraud_30d.csv"
SMOTE_TRAIN_CSV = AUGMENTED_DIR / "train_smote.csv"
RAW_TRAIN_CSV = AUGMENTED_DIR / "train_no_aug.csv"


def compute_multiscale_rbf_mmd(
    x_real: np.ndarray,
    x_gen: np.ndarray,
    gammas: list[float] | None = None,
) -> float:
    if gammas is None:
        gammas = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]

    n = x_real.shape[0]
    m = x_gen.shape[0]

    def pairwise_sq_dists(a, b):
        return np.sum(a**2, axis=1, keepdims=True) + np.sum(b**2, axis=1, keepdims=True).T - 2 * np.dot(a, b.T)

    d_xx = pairwise_sq_dists(x_real, x_real)
    d_yy = pairwise_sq_dists(x_gen, x_gen)
    d_xy = pairwise_sq_dists(x_real, x_gen)

    np.fill_diagonal(d_xx, np.inf)
    np.fill_diagonal(d_yy, np.inf)

    mmd_total = 0.0
    for g in gammas:
        k_xx = np.where(np.isinf(d_xx), 0.0, np.exp(-g * d_xx))
        k_yy = np.where(np.isinf(d_yy), 0.0, np.exp(-g * d_yy))
        k_xy = np.exp(-g * d_xy)

        term_xx = np.sum(k_xx) / (n * (n - 1))
        term_yy = np.sum(k_yy) / (m * (m - 1))
        term_xy = 2.0 * np.sum(k_xy) / (n * m)

        mmd_total += (term_xx + term_yy - term_xy)

    return float(np.sqrt(max(0.0, mmd_total)))


def compute_sample_diversity(samples_norm: np.ndarray) -> float:
    """Computes mean pairwise Euclidean distance in normalized 30D space."""
    distances = pdist(samples_norm, metric="euclidean")
    return float(np.mean(distances))


def evaluate_method_30d(
    method_name: str,
    real_norm: np.ndarray,
    gen_norm: np.ndarray,
    all_features: list[str],
) -> dict[str, Any]:
    n_features = len(all_features)
    ks_stats = []
    ks_pvals = []
    wasserstein_dists = []
    passed_ks_005 = 0

    real_means = real_norm.mean(axis=0)
    gen_means = gen_norm.mean(axis=0)
    mean_abs_diff = float(np.mean(np.abs(real_means - gen_means)))

    real_stds = real_norm.std(axis=0)
    gen_stds = gen_norm.std(axis=0)
    std_ratios = gen_stds / (real_stds + 1e-8)
    mean_std_ratio = float(np.mean(std_ratios))

    per_feature_records = []
    for i, col in enumerate(all_features):
        r_col = real_norm[:, i]
        g_col = gen_norm[:, i]

        ks_res = stats.ks_2samp(r_col, g_col)
        w_dist = stats.wasserstein_distance(r_col, g_col)
        passed = bool(ks_res.pvalue >= 0.05)
        if passed:
            passed_ks_005 += 1

        ks_stats.append(float(ks_res.statistic))
        ks_pvals.append(float(ks_res.pvalue))
        wasserstein_dists.append(float(w_dist))

        per_feature_records.append({
            "method": method_name,
            "feature": col,
            "ks_statistic": float(ks_res.statistic),
            "ks_pvalue": float(ks_res.pvalue),
            "passed_ks_005": passed,
            "wasserstein_distance": float(w_dist),
            "real_mean": float(real_means[i]),
            "gen_mean": float(gen_means[i]),
            "real_std": float(real_stds[i]),
            "gen_std": float(gen_stds[i]),
            "std_ratio": float(std_ratios[i]),
        })

    # Correlation Matrix
    corr_real = np.nan_to_num(np.corrcoef(real_norm, rowvar=False))
    corr_gen = np.nan_to_num(np.corrcoef(gen_norm, rowvar=False))
    corr_diff = np.abs(corr_real - corr_gen)
    mean_corr_diff = float(np.mean(corr_diff))
    max_corr_diff = float(np.max(corr_diff))

    # 30D Multivariate MMD
    mmd_30d = compute_multiscale_rbf_mmd(real_norm, gen_norm)

    # Diversity
    diversity_real = compute_sample_diversity(real_norm)
    diversity_gen = compute_sample_diversity(gen_norm)
    diversity_ratio = float(diversity_gen / (diversity_real + 1e-8))

    summary = {
        "method": method_name,
        "mean_ks_statistic": float(np.mean(ks_stats)),
        "max_ks_statistic": float(np.max(ks_stats)),
        "n_passed_ks_005": passed_ks_005,
        "prop_passed_ks_005": float(passed_ks_005 / n_features),
        "mean_wasserstein_distance": float(np.mean(wasserstein_dists)),
        "max_wasserstein_distance": float(np.max(wasserstein_dists)),
        "mean_abs_mean_diff": mean_abs_diff,
        "mean_std_ratio": mean_std_ratio,
        "mean_correlation_diff": mean_corr_diff,
        "max_correlation_diff": max_corr_diff,
        "multivariate_30d_mmd": mmd_30d,
        "sample_diversity_gen": diversity_gen,
        "sample_diversity_real": diversity_real,
        "diversity_ratio": diversity_ratio,
        "per_feature_records": per_feature_records,
        "corr_real": corr_real,
        "corr_gen": corr_gen,
        "corr_diff": corr_diff,
    }
    return summary


def run_30d_fidelity_evaluation():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("STAGE 3B: FULL 30-D STATISTICAL FIDELITY & DIVERSITY SUITE")
    print("=" * 80)

    # 1. Load holdout real fraud data (strictly unseen)
    holdout_df = pd.read_csv(HOLDOUT_CSV)
    scaler = joblib.load(SCALER_PATH)

    with FEATURES_PATH.open("r") as f:
        feature_cfg = json.load(f)
    all_features = feature_cfg["all_features"]
    core_features = feature_cfg["features"]

    scaled_holdout = scaler.transform(holdout_df[all_features])
    real_holdout_norm = np.clip(scaled_holdout, 0.0, 1.0)
    print(f"Loaded {len(real_holdout_norm)} unseen holdout real fraud transactions (30 features).")

    # 2. Load generated 30D datasets
    qaug_df = pd.read_csv(QAUG_SYNTH_CSV)
    cgan_df = pd.read_csv(CGAN_SYNTH_CSV)

    qaug_norm = np.clip(scaler.transform(qaug_df[all_features]), 0.0, 1.0)
    cgan_norm = np.clip(scaler.transform(cgan_df[all_features]), 0.0, 1.0)

    # Extract SMOTE synthetic samples from train_smote
    raw_train_df = pd.read_csv(RAW_TRAIN_CSV)
    smote_train_df = pd.read_csv(SMOTE_TRAIN_CSV)
    smote_synth_df = smote_train_df.iloc[len(raw_train_df):]
    smote_norm = np.clip(scaler.transform(smote_synth_df[all_features]), 0.0, 1.0)

    # 3. Evaluate each method across all 30 features
    print("\nComputing full 30-D statistical metrics for Q-Aug...")
    qaug_eval = evaluate_method_30d("Q-Aug (Proposed)", real_holdout_norm, qaug_norm, all_features)

    print("Computing full 30-D statistical metrics for Classical GAN...")
    cgan_eval = evaluate_method_30d("Classical GAN", real_holdout_norm, cgan_norm, all_features)

    print("Computing full 30-D statistical metrics for SMOTE...")
    smote_eval = evaluate_method_30d("SMOTE", real_holdout_norm, smote_norm, all_features)

    # 4. Print Summary Comparison Table
    methods = [qaug_eval, cgan_eval, smote_eval]
    summary_rows = []
    for m in methods:
        summary_rows.append({
            "Method": m["method"],
            "Mean KS (30D)": f"{m['mean_ks_statistic']:.4f}",
            "KS Pass (alpha=0.05)": f"{m['n_passed_ks_005']}/30 ({m['prop_passed_ks_005']*100:.1f}%)",
            "Mean Wasserstein": f"{m['mean_wasserstein_distance']:.4f}",
            "30D MMD (RBF)": f"{m['multivariate_30d_mmd']:.4f}",
            "Mean Corr Diff": f"{m['mean_correlation_diff']:.4f}",
            "Mean Std Ratio": f"{m['mean_std_ratio']:.4f}",
            "Diversity Ratio": f"{m['diversity_ratio']:.4f}",
        })

    summary_df = pd.DataFrame(summary_rows)
    print("\n" + "=" * 90)
    print("FULL 30-DIMENSIONAL STATISTICAL FIDELITY BENCHMARK (VS UNSEEN HOLDOUT FRAUD)")
    print("=" * 90)
    print(summary_df.to_string(index=False))

    # Save detailed per-feature table
    all_feature_records = qaug_eval["per_feature_records"] + cgan_eval["per_feature_records"] + smote_eval["per_feature_records"]
    feat_df = pd.DataFrame(all_feature_records)
    feat_df.to_csv(TABLES_DIR / "fidelity_30d_results.csv", index=False)

    summary_json = {
        "evaluation_dataset": "data/prepared/fraud_fidelity_holdout.csv",
        "n_holdout_samples": len(real_holdout_norm),
        "n_features": 30,
        "methods": {
            "qaug": {k: v for k, v in qaug_eval.items() if not isinstance(v, (np.ndarray, list))},
            "classical_gan": {k: v for k, v in cgan_eval.items() if not isinstance(v, (np.ndarray, list))},
            "smote": {k: v for k, v in smote_eval.items() if not isinstance(v, (np.ndarray, list))},
        }
    }
    with (TABLES_DIR / "fidelity_30d_summary.json").open("w") as f:
        json.dump(summary_json, f, indent=2)

    # 5. Diagnostic Plots

    # Plot 1: KS Statistic & Wasserstein Distance across all 30 features
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 9), sharex=True)
    x = np.arange(len(all_features))
    width = 0.28

    q_ks = [r["ks_statistic"] for r in qaug_eval["per_feature_records"]]
    c_ks = [r["ks_statistic"] for r in cgan_eval["per_feature_records"]]
    s_ks = [r["ks_statistic"] for r in smote_eval["per_feature_records"]]

    ax1.bar(x - width, q_ks, width, label=f"Q-Aug (Mean={qaug_eval['mean_ks_statistic']:.3f})", color="#2ca02c", alpha=0.9)
    ax1.bar(x, c_ks, width, label=f"Classical GAN (Mean={cgan_eval['mean_ks_statistic']:.3f})", color="#d62728", alpha=0.9)
    ax1.bar(x + width, s_ks, width, label=f"SMOTE (Mean={smote_eval['mean_ks_statistic']:.3f})", color="#1f77b4", alpha=0.9)
    ax1.axhline(0.15, color="gray", linestyle=":", label="High Fidelity Threshold (0.15)")
    ax1.set_ylabel("KS Statistic (lower is better)", fontsize=11, fontweight="bold")
    ax1.set_title("Full 30-Feature Kolmogorov-Smirnov Statistic vs Unseen Real Fraud", fontsize=12, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=10)
    ax1.grid(True, axis="y", alpha=0.3)

    q_w = [r["wasserstein_distance"] for r in qaug_eval["per_feature_records"]]
    c_w = [r["wasserstein_distance"] for r in cgan_eval["per_feature_records"]]
    s_w = [r["wasserstein_distance"] for r in smote_eval["per_feature_records"]]

    ax2.bar(x - width, q_w, width, label=f"Q-Aug (Mean={qaug_eval['mean_wasserstein_distance']:.3f})", color="#2ca02c", alpha=0.9)
    ax2.bar(x, c_w, width, label=f"Classical GAN (Mean={cgan_eval['mean_wasserstein_distance']:.3f})", color="#d62728", alpha=0.9)
    ax2.bar(x + width, s_w, width, label=f"SMOTE (Mean={smote_eval['mean_wasserstein_distance']:.3f})", color="#1f77b4", alpha=0.9)
    ax2.set_ylabel("Wasserstein Distance (lower is better)", fontsize=11, fontweight="bold")
    ax2.set_title("Full 30-Feature Wasserstein (Earth Mover's) Distance vs Unseen Real Fraud", fontsize=12, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(all_features, rotation=45, fontsize=9, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=10)
    ax2.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fidelity_30d_ks_wasserstein.png", dpi=300)
    plt.close(fig)

    # Plot 2: 30x30 Correlation Heatmaps
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 6))

    im1 = ax1.imshow(qaug_eval["corr_real"], cmap="coolwarm", vmin=-1, vmax=1)
    ax1.set_title("Real Holdout Fraud Correlation (30x30)", fontsize=11, fontweight="bold")
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    im2 = ax2.imshow(qaug_eval["corr_gen"], cmap="coolwarm", vmin=-1, vmax=1)
    ax2.set_title("Q-Aug Synthetic Fraud Correlation (30x30)", fontsize=11, fontweight="bold")
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    im3 = ax3.imshow(qaug_eval["corr_diff"], cmap="viridis", vmin=0, vmax=0.3)
    ax3.set_title(f"Absolute Difference (Mean Error={qaug_eval['mean_correlation_diff']:.3f})", fontsize=11, fontweight="bold")
    plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)

    for ax in [ax1, ax2, ax3]:
        ax.set_xticks(range(0, 30, 3))
        ax.set_yticks(range(0, 30, 3))
        ax.set_xticklabels([all_features[i] for i in range(0, 30, 3)], fontsize=8)
        ax.set_yticklabels([all_features[i] for i in range(0, 30, 3)], fontsize=8)

    plt.suptitle("30-Dimensional Pairwise Feature Correlation Matrix Preservation (Q-Aug vs Real Holdout)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fidelity_30d_correlation_heatmaps.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Plot 3: Feature Distribution Overlays (Top Fraud Discriminators)
    top_plot_features = ["V17", "V14", "V12", "V10", "V4", "V11", "V16", "Amount"]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    axes = axes.flatten()

    for idx, feat in enumerate(top_plot_features):
        ax = axes[idx]
        f_idx = all_features.index(feat)
        r_vals = np.sort(real_holdout_norm[:, f_idx])
        q_vals = np.sort(qaug_norm[:, f_idx])
        s_vals = np.sort(smote_norm[:, f_idx])

        r_ecdf = np.arange(1, len(r_vals) + 1) / len(r_vals)
        q_ecdf = np.arange(1, len(q_vals) + 1) / len(q_vals)
        s_ecdf = np.arange(1, len(s_vals) + 1) / len(s_vals)

        ax.plot(r_vals, r_ecdf, label="Real Holdout", color="black", linewidth=2.5)
        ax.plot(q_vals, q_ecdf, label="Q-Aug", color="#2ca02c", linestyle="--", linewidth=2.0)
        ax.plot(s_vals, s_ecdf, label="SMOTE", color="#1f77b4", linestyle=":", linewidth=2.0)
        ax.set_title(f"{feat} Distribution", fontsize=11, fontweight="bold")
        ax.set_xlabel("Normalized Value", fontsize=9)
        ax.set_ylabel("Cumulative Prob", fontsize=9)
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(loc="upper left", fontsize=9)

    plt.suptitle("Empirical Cumulative Distribution Functions (Real Holdout vs Q-Aug vs SMOTE)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fidelity_30d_feature_distributions.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("\n" + "=" * 80)
    print("STAGE 3B EVALUATION COMPLETE")
    print("=" * 80)
    print(f"Results saved to: {TABLES_DIR / 'fidelity_30d_results.csv'}")
    print(f"Summary saved to: {TABLES_DIR / 'fidelity_30d_summary.json'}")
    print(f"Figures saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    run_30d_fidelity_evaluation()
