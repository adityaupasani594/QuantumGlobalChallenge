"""
Q-Aug — Stage 2: Final Unseen Fidelity Evaluation on Holdout Data.

Evaluates the frozen run_002 generator against data/prepared/fraud_fidelity_holdout.csv.

Outputs:
- models/qgan/final_fidelity/fidelity_results.csv
- models/qgan/final_fidelity/fidelity_summary.json
- models/qgan/final_fidelity/correlation_real.csv
- models/qgan/final_fidelity/correlation_generated.csv
- models/qgan/final_fidelity/generated_holdout_eval.csv
- models/qgan/final_fidelity/plots/feature_ecdf_distributions.png
- models/qgan/final_fidelity/plots/correlation_heatmaps.png
- models/qgan/final_fidelity/plots/ks_statistic_comparison.png
"""

from __future__ import annotations

import json
import random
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
import pennylane as qml
# pyrefly: ignore [missing-import]
from scipy import stats
# pyrefly: ignore [missing-import]
import torch
# pyrefly: ignore [missing-import]
import torch.nn as nn

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
PREPARED_DIR = DATA_DIR / "prepared"
MODEL_DIR = PROJECT_DIR / "models" / "qgan"
EXP_DIR = MODEL_DIR / "experiments"
FINAL_DIR = MODEL_DIR / "final_fidelity"
PLOTS_DIR = FINAL_DIR / "plots"

HOLDOUT_CSV = PREPARED_DIR / "fraud_fidelity_holdout.csv"
SCALER_PATH = PREPARED_DIR / "minmax_scaler.joblib"
FEATURES_PATH = PREPARED_DIR / "selected_qubit_features.json"
BEST_CONFIG_PATH = EXP_DIR / "best_config.json"
BEST_WEIGHTS_PATH = EXP_DIR / "run_002" / "generator.pt"

EVAL_SAMPLES = 500
EVAL_SEED = 142
N_QUBITS = 8


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class QuantumGenerator(nn.Module):
    def __init__(self, n_qubits: int = 8, n_layers: int = 2):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(inputs, weights):
            qml.AngleEmbedding(
                inputs * torch.pi,
                wires=range(n_qubits),
                rotation="Y",
            )
            for layer in range(n_layers):
                for wire in range(n_qubits):
                    qml.RY(weights[layer, wire, 0], wires=wire)
                    qml.RZ(weights[layer, wire, 1], wires=wire)

                for wire in range(n_qubits - 1):
                    qml.CNOT(wires=[wire, wire + 1])
                qml.CNOT(wires=[n_qubits - 1, 0])

            return [qml.expval(qml.PauliZ(w)) for w in range(n_qubits)]

        weight_shapes = {"weights": (n_layers, n_qubits, 2)}
        self.quantum_layer = qml.qnn.TorchLayer(circuit, weight_shapes)

        self.decoder = nn.Sequential(
            nn.Linear(n_qubits, n_qubits),
            nn.Tanh(),
            nn.Linear(n_qubits, n_qubits),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        q_out = self.quantum_layer(z)
        return self.decoder(q_out)


def compute_multiscale_rbf_mmd(
    x_real: np.ndarray,
    x_gen: np.ndarray,
    gammas: list[float] | None = None,
) -> float:
    if gammas is None:
        gammas = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]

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


def main():
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("STAGE 2: FINAL UNSEEN FIDELITY EVALUATION ON HOLDOUT FRAUD DATA")
    print("=" * 80)

    # 1. Load holdout data and scale
    holdout_df = pd.read_csv(HOLDOUT_CSV)
    scaler = joblib.load(SCALER_PATH)
    with FEATURES_PATH.open("r") as f:
        feature_config = json.load(f)
    features = feature_config["features"]
    all_features = feature_config["all_features"]

    scaled_all = scaler.transform(holdout_df[all_features])
    scaled_holdout_df = pd.DataFrame(scaled_all, columns=all_features)
    X_holdout = scaled_holdout_df[features].to_numpy(dtype=np.float32)
    X_holdout = np.clip(X_holdout, 0.0, 1.0)
    print(f"Loaded {len(X_holdout)} unseen holdout fraud samples across {len(features)} features.")

    # 2. Load frozen run_002 generator
    with BEST_CONFIG_PATH.open("r") as f:
        best_cfg = json.load(f)

    generator = QuantumGenerator(n_qubits=N_QUBITS, n_layers=best_cfg["n_layers"])
    generator.load_state_dict(torch.load(BEST_WEIGHTS_PATH, map_location="cpu"))
    generator.eval()
    print(f"Loaded frozen generator from {BEST_WEIGHTS_PATH} (Run ID: {best_cfg['best_run_id']})")

    # 3. Generate synthetic evaluation samples with fixed seed
    set_seed(EVAL_SEED)
    with torch.no_grad():
        z_eval = torch.rand((EVAL_SAMPLES, N_QUBITS), dtype=torch.float32)
        gen_samples = generator(z_eval).cpu().numpy()

    gen_df = pd.DataFrame(gen_samples, columns=features)
    gen_df.to_csv(FINAL_DIR / "generated_holdout_eval.csv", index=False)

    # 4. Feature-by-feature evaluation
    feature_rows = []
    ks_stats_list = []
    ks_pvals_list = []
    passed_ks_count = 0

    real_means = X_holdout.mean(axis=0)
    gen_means = gen_samples.mean(axis=0)
    real_stds = X_holdout.std(axis=0)
    gen_stds = gen_samples.std(axis=0)
    std_ratios = gen_stds / (real_stds + 1e-8)

    print("\n=== FEATURE-BY-FEATURE STATISTICAL BREAKDOWN (HOLDOUT) ===")
    print(f"{'Feature':<8} | {'Real Mean':<10} | {'Gen Mean':<10} | {'Real Std':<10} | {'Gen Std':<10} | {'Std Ratio':<10} | {'KS Stat':<8} | {'KS p-val':<8} | {'Mann-Whitney p':<14} | {'Passed'}")
    print("-" * 115)

    for i, col in enumerate(features):
        r_col = X_holdout[:, i]
        g_col = gen_samples[:, i]

        ks_res = stats.ks_2samp(r_col, g_col)
        mw_res = stats.mannwhitneyu(r_col, g_col, alternative="two-sided")

        passed = bool(ks_res.pvalue >= 0.05)
        if passed:
            passed_ks_count += 1

        ks_stats_list.append(float(ks_res.statistic))
        ks_pvals_list.append(float(ks_res.pvalue))

        row = {
            "feature": col,
            "real_mean": float(real_means[i]),
            "gen_mean": float(gen_means[i]),
            "real_std": float(real_stds[i]),
            "gen_std": float(gen_stds[i]),
            "std_ratio": float(std_ratios[i]),
            "mean_abs_diff": float(abs(real_means[i] - gen_means[i])),
            "ks_stat": float(ks_res.statistic),
            "ks_pval": float(ks_res.pvalue),
            "mannwhitney_stat": float(mw_res.statistic),
            "mannwhitney_pval": float(mw_res.pvalue),
            "passed_ks_005": passed,
        }
        feature_rows.append(row)
        print(
            f"{col:<8} | {real_means[i]:<10.4f} | {gen_means[i]:<10.4f} | {real_stds[i]:<10.4f} | {gen_stds[i]:<10.4f} | "
            f"{std_ratios[i]:<10.4f} | {ks_res.statistic:<8.4f} | {ks_res.pvalue:<8.4e} | {mw_res.pvalue:<14.4e} | {'YES' if passed else 'NO'}"
        )

    results_df = pd.DataFrame(feature_rows)
    results_df.to_csv(FINAL_DIR / "fidelity_results.csv", index=False)

    # 5. Multivariate & Correlation Preservation
    corr_real = np.corrcoef(X_holdout, rowvar=False)
    corr_gen = np.corrcoef(gen_samples, rowvar=False)
    corr_real = np.nan_to_num(corr_real, nan=0.0)
    corr_gen = np.nan_to_num(corr_gen, nan=0.0)

    corr_real_df = pd.DataFrame(corr_real, index=features, columns=features)
    corr_gen_df = pd.DataFrame(corr_gen, index=features, columns=features)
    corr_real_df.to_csv(FINAL_DIR / "correlation_real.csv")
    corr_gen_df.to_csv(FINAL_DIR / "correlation_generated.csv")

    corr_diff = np.abs(corr_real - corr_gen)
    mean_corr_diff = float(np.mean(corr_diff))
    max_corr_diff = float(np.max(corr_diff))

    # MMD
    mmd_holdout = compute_multiscale_rbf_mmd(X_holdout, gen_samples)
    mean_ks_holdout = float(np.mean(ks_stats_list))
    prop_passed_ks = float(passed_ks_count / len(features))

    # Training-side comparison
    train_mean_ks = float(best_cfg["mean_ks_stat"])
    train_mmd = float(best_cfg["mmd_rbf"])
    train_passed = int(best_cfg["n_passed_ks_005"])
    train_mean_corr = float(best_cfg["mean_corr_diff"])
    train_max_corr = float(best_cfg["max_corr_diff"])

    # Pass/Fail Criteria for Stage 3:
    # 1. Mean KS statistic <= 0.15 on unseen holdout
    # 2. At least 50% (4/8) of features pass KS at alpha=0.05
    # 3. Standard deviation ratios within [0.75, 1.25] (no mode collapse)
    # 4. Mean absolute correlation error <= 0.10
    # 5. MMD <= 0.30
    pass_ks_stat = bool(mean_ks_holdout <= 0.15)
    pass_ks_count = bool(passed_ks_count >= 4)
    pass_std_ratio = bool(all(0.75 <= r <= 1.25 for r in std_ratios))
    pass_corr = bool(mean_corr_diff <= 0.10)
    pass_mmd = bool(mmd_holdout <= 0.30)

    overall_pass = bool(pass_ks_stat and pass_ks_count and pass_std_ratio and pass_corr and pass_mmd)

    summary = {
        "status": "PASS" if overall_pass else "FAIL",
        "evaluation_dataset": "data/prepared/fraud_fidelity_holdout.csv",
        "holdout_samples": len(X_holdout),
        "generated_eval_samples": EVAL_SAMPLES,
        "evaluation_seed": EVAL_SEED,
        "selected_features": features,
        "holdout_metrics": {
            "mean_ks_statistic": mean_ks_holdout,
            "n_passed_ks_005": passed_ks_count,
            "prop_passed_ks_005": prop_passed_ks,
            "mmd_rbf": mmd_holdout,
            "mean_corr_diff": mean_corr_diff,
            "max_corr_diff": max_corr_diff,
            "mean_std_ratio": float(np.mean(std_ratios)),
            "std_ratio_min": float(np.min(std_ratios)),
            "std_ratio_max": float(np.max(std_ratios)),
        },
        "training_side_comparison": {
            "train_mean_ks": train_mean_ks,
            "holdout_mean_ks": mean_ks_holdout,
            "train_n_passed_ks": train_passed,
            "holdout_n_passed_ks": passed_ks_count,
            "train_mmd": train_mmd,
            "holdout_mmd": mmd_holdout,
            "train_mean_corr_diff": train_mean_corr,
            "holdout_mean_corr_diff": mean_corr_diff,
            "train_max_corr_diff": train_max_corr,
            "holdout_max_corr_diff": max_corr_diff,
        },
        "criteria_checks": {
            "mean_ks_lte_0_15": pass_ks_stat,
            "at_least_4_ks_passes": pass_ks_count,
            "std_ratios_bounded_0_75_to_1_25": pass_std_ratio,
            "mean_corr_diff_lte_0_10": pass_corr,
            "mmd_lte_0_30": pass_mmd,
        },
        "recommendation": (
            "The frozen run_002 generator generalizes robustly to unseen holdout fraud data "
            "with high distributional fidelity and preserved covariance structure. "
            "Ready to proceed to Stage 3 (conditional reassembly / augmentation pipeline)."
            if overall_pass else
            "The generator did not meet all holdout criteria. Requires targeted investigation."
        )
    }

    with (FINAL_DIR / "fidelity_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    # 6. Generate Diagnostic Plots
    print("\nGenerating diagnostic plots in models/qgan/final_fidelity/plots/ ...")

    # Plot 1: ECDFs for each of the 8 features
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes = axes.flatten()
    for i, col in enumerate(features):
        ax = axes[i]
        r_sorted = np.sort(X_holdout[:, i])
        g_sorted = np.sort(gen_samples[:, i])
        r_ecdf = np.arange(1, len(r_sorted) + 1) / len(r_sorted)
        g_ecdf = np.arange(1, len(g_sorted) + 1) / len(g_sorted)

        ax.plot(r_sorted, r_ecdf, label="Holdout Real", color="#1f77b4", linewidth=2.0)
        ax.plot(g_sorted, g_ecdf, label="Generated QGAN", color="#ff7f0e", linestyle="--", linewidth=2.0)
        ax.set_title(f"{col} (KS={results_df.loc[i, 'ks_stat']:.3f}, p={results_df.loc[i, 'ks_pval']:.3f})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Normalized Value", fontsize=9)
        ax.set_ylabel("Cumulative Prob", fontsize=9)
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend(loc="upper left", fontsize=9)

    plt.suptitle("Stage 2: Feature-by-Feature Empirical CDF (Real Holdout vs Generated)", fontsize=14, fontweight="bold", y=1.00)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "feature_ecdf_distributions.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Correlation Heatmaps
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5.5))
    im1 = ax1.imshow(corr_real, cmap="coolwarm", vmin=-1, vmax=1)
    ax1.set_title("Real Holdout Correlation", fontsize=12, fontweight="bold")
    ax1.set_xticks(range(len(features)))
    ax1.set_yticks(range(len(features)))
    ax1.set_xticklabels(features, rotation=45)
    ax1.set_yticklabels(features)
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    im2 = ax2.imshow(corr_gen, cmap="coolwarm", vmin=-1, vmax=1)
    ax2.set_title("Generated Correlation", fontsize=12, fontweight="bold")
    ax2.set_xticks(range(len(features)))
    ax2.set_yticks(range(len(features)))
    ax2.set_xticklabels(features, rotation=45)
    ax2.set_yticklabels(features)
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    im3 = ax3.imshow(corr_diff, cmap="viridis", vmin=0, vmax=0.3)
    ax3.set_title(f"Absolute Difference (Mean={mean_corr_diff:.3f})", fontsize=12, fontweight="bold")
    ax3.set_xticks(range(len(features)))
    ax3.set_yticks(range(len(features)))
    ax3.set_xticklabels(features, rotation=45)
    ax3.set_yticklabels(features)
    plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)

    plt.suptitle("Stage 2: Pairwise Feature Correlation Preservation", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "correlation_heatmaps.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Plot 3: KS Statistic Comparison by feature (Training-side vs Holdout-side)
    with (EXP_DIR / "results.csv").open("r") as f:
        exp_df = pd.read_csv(f)
    train_row = exp_df[exp_df["run_id"] == "run_002"].iloc[0]
    train_ks_by_feat = [train_row[f"{c}_ks_stat"] for c in features]
    holdout_ks_by_feat = results_df["ks_stat"].tolist()

    x = np.arange(len(features))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    rects1 = ax.bar(x - width/2, train_ks_by_feat, width, label="Training Real (run_002)", color="#2ca02c")
    rects2 = ax.bar(x + width/2, holdout_ks_by_feat, width, label="Unseen Holdout Real", color="#1f77b4")
    ax.axhline(0.10, color="gray", linestyle=":", label="High Fidelity Threshold (0.10)")
    ax.set_ylabel("KS Statistic (lower is better)", fontsize=11)
    ax.set_title("Kolmogorov-Smirnov Statistic by Feature (Train vs Holdout Generalization)", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(features, fontsize=10)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "ks_statistic_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("\n" + "=" * 80)
    print(f"FINAL ASSESSMENT: {summary['status']}")
    print("=" * 80)
    print(f"Summary saved to: {FINAL_DIR / 'fidelity_summary.json'}")
    print(f"Results saved to: {FINAL_DIR / 'fidelity_results.csv'}")
    print(f"Plots saved to:   {PLOTS_DIR}")


if __name__ == "__main__":
    main()
