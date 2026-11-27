#!/usr/bin/env python3
"""
Generate simple, slide-ready viva figures in `viva figures/`.
Strictly focused on VQC ablations, generative comparison with existing methods,
NISQ noise robustness, and QGAN training — no downstream classification or fold CV.
"""

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="talk", font_scale=0.95)
plt.rcParams.update({
    "figure.dpi": 200,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
})

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "viva figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fig1_vqc_ablation():
    """VQC Feature Map & Depth Ablation (Composite Fidelity Error)."""
    df = pd.read_csv(ROOT / "results/tables/ablation_feature_maps_and_depth.csv")
    df = df.sort_values("composite_score", ascending=True)

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    colors = [
        "#1D4ED8" if eid == "angle_y_L4"
        else ("#3B82F6" if eid in ("angle_plus_zz_map_L2", "angle_y_L3") else "#94A3B8")
        for eid in df["exp_id"]
    ]
    labels = (
        df["name"]
        .str.replace("Angle-Y Only", "Angle-RY Only", regex=False)
        .str.replace("Angle-Y +", "Angle-RY +", regex=False)
        .str.replace("Feature Map", "Map", regex=False)
    )

    bars = ax.barh(labels, df["composite_score"], color=colors, height=0.62, edgecolor="white")
    for b in bars:
        ax.text(
            b.get_width() + 0.006,
            b.get_y() + b.get_height() / 2,
            f"{b.get_width():.3f}",
            va="center", fontsize=10, fontweight="bold",
        )

    ax.set_xlabel("Composite Fidelity Error (Lower is Better)")
    ax.set_title("VQC Ablation Study: Feature Maps & Circuit Depth")
    ax.set_xlim(0, 0.50)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "01_vqc_ablation_feature_maps_depth.png")
    plt.close(fig)


def fig2_vqc_hyperparam_search():
    """VQC Hyperparameter & Feature Subset Search."""
    df = pd.read_csv(ROOT / "results/tables/qgan_search_results.csv")
    df = df.sort_values("composite_score", ascending=True).reset_index(drop=True)
    df["label"] = (
        df["search_id"]
        + ": "
        + df["feature_subset"].str.upper()
        + " ("
        + df["n_qubits"].astype(str) + "Q, "
        + df["n_layers"].astype(str) + "L, h="
        + df["decoder_hidden_dim"].astype(str) + ", bs="
        + df["batch_size"].astype(str) + ")"
    )

    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    y = np.arange(len(df))
    colors = ["#1D4ED8" if i == 0 else "#64748B" for i in range(len(df))]
    bars = ax.barh(y, df["composite_score"], color=colors, height=0.62, edgecolor="white")
    ax.set_yticks(y)
    ax.set_yticklabels(df["label"], fontsize=10)
    for b in bars:
        ax.text(
            b.get_width() + 0.005,
            b.get_y() + b.get_height() / 2,
            f"{b.get_width():.3f}",
            va="center", fontsize=10, fontweight="bold",
        )

    ax.set_xlabel("Composite Fidelity Error (Lower is Better)")
    ax.set_title("VQC Architecture & Hyperparameter Search")
    ax.set_xlim(0, 0.42)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "02_vqc_architecture_search.png")
    plt.close(fig)


def fig3_comparison_existing_methods():
    """Comparison with Existing Methods (Q-Aug vs Classical GAN vs SMOTE)."""
    with open(ROOT / "results/tables/fidelity_30d_summary.json") as f:
        fid = json.load(f)["methods"]

    methods = [
        ("Q-Aug (Proposed)", fid["qaug"], "#2563EB"),
        ("Classical GAN", fid["classical_gan"], "#EF4444"),
        ("SMOTE", fid["smote"], "#F59E0B"),
    ]
    metrics = [
        ("mean_ks_statistic", "Mean KS (↓)"),
        ("multivariate_30d_mmd", "30D MMD (↓)"),
        ("mean_correlation_diff", "Corr Diff (↓)"),
        ("diversity_ratio", "Diversity (↑)"),
    ]

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    x = np.arange(len(metrics))
    w = 0.25

    for i, (name, data, color) in enumerate(methods):
        vals = [data[k] for k, _ in metrics]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=name, color=color, edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.015,
                f"{v:.2f}",
                ha="center", va="bottom", fontsize=9.5, fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metrics])
    ax.set_ylabel("Metric Value")
    ax.set_ylim(0, 1.08)
    ax.set_title("30D Generative Fidelity: Q-Aug vs Existing Methods")
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig.savefig(OUT_DIR / "03_comparison_with_existing_methods.png")
    plt.close(fig)


def fig4_reassembly_ablation():
    """Manifold Reassembly Paradigm Ablation (Generative Fidelity Only)."""
    df = pd.read_csv(ROOT / "results/ablation_results.csv").sort_values("mmd_30d", ascending=True)
    labels = df["paradigm"].str.replace("_", " ")

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x = np.arange(len(df))
    w = 0.35

    b1 = ax.bar(x - w / 2, df["mean_ks_30d"], w, label="30D Mean KS (↓)", color="#2563EB")
    b2 = ax.bar(x + w / 2, df["mmd_30d"], w, label="30D MMD (↓)", color="#0EA5E9")

    for grp in (b1, b2):
        for b in grp:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.01,
                f"{b.get_height():.3f}",
                ha="center", va="bottom", fontsize=9, fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Error Metric (Lower is Better)")
    ax.set_ylim(0, 0.56)
    ax.set_title("Manifold Reassembly Ablation (30D Generative Fidelity)")
    ax.legend(loc="upper left", ncol=2)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "04_reassembly_ablation.png")
    plt.close(fig)


def fig5_nisq_noise_robustness():
    """NISQ Depolarizing Noise Robustness."""
    df = pd.read_csv(ROOT / "results/tables/noise_simulation_results.csv")

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(df["gate_error_percent"], df["mean_ks_statistic"], marker="o", linewidth=2.5, markersize=8, color="#10B981", label="Mean KS (↓)")
    ax.plot(df["gate_error_percent"], df["mmd_rbf"], marker="s", linewidth=2.5, markersize=8, color="#F59E0B", label="RBF MMD (↓)")

    ax.set_xlabel("Depolarizing Gate Error (%)")
    ax.set_ylabel("Generative Fidelity Error")
    ax.set_ylim(0.08, 0.22)
    ax.set_title("NISQ Hardware Noise Robustness (0% to 5% Gate Error)")
    ax.legend(loc="center right")
    plt.tight_layout()
    fig.savefig(OUT_DIR / "05_nisq_noise_robustness.png")
    plt.close(fig)


def fig6_qgan_training_loss():
    """VQC QGAN Generator & Discriminator Training Loss."""
    df = pd.read_csv(ROOT / "models/qgan/training_history.csv")

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(df["epoch"], df["generator_loss"], linewidth=2.0, color="#2563EB", label="Quantum Generator Loss")
    ax.plot(df["epoch"], df["discriminator_loss"], linewidth=2.0, color="#EF4444", alpha=0.85, label="Classical Discriminator Loss")

    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("Binary Cross-Entropy Loss")
    ax.set_title("Hybrid QGAN Training Convergence (300 Epochs)")
    ax.legend(loc="upper right")
    plt.tight_layout()
    fig.savefig(OUT_DIR / "06_qgan_training_loss.png")
    plt.close(fig)


if __name__ == "__main__":
    fig1_vqc_ablation()
    fig2_vqc_hyperparam_search()
    fig3_comparison_existing_methods()
    fig4_reassembly_ablation()
    fig5_nisq_noise_robustness()
    fig6_qgan_training_loss()
    print(f"Generated 6 simple viva figures in {OUT_DIR}")
