#!/usr/bin/env python3
"""
Compile Q-Aug experimental results and generate publication-quality matplotlib figures.

Reads directly from the project's CSV and JSON result artifacts and saves 6 figures
to `results/compiled_figures/`.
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

# Global publication styling
sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
plt.rcParams.update({
    "figure.dpi": 200,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.titlesize": 12,
    "axes.labelsize": 10.5,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
})

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results" / "compiled_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PALETTE = {
    "Q-Aug": "#2563EB",       # Royal Blue
    "Q-Aug 4L": "#1D4ED8",    # Deep Blue
    "Q-Aug 2L": "#3B82F6",    # Bright Blue
    "SMOTE": "#F59E0B",       # Amber
    "ADASYN": "#10B981",      # Emerald
    "Classical GAN": "#EF4444",  # Red
    "No Augmentation": "#6B7280", # Slate Gray
    "Product VQC": "#8B5CF6", # Violet
}


def plot_01_generative_fidelity():
    """Figure 1: 30D Generative Fidelity & Reassembly Paradigm Ablation."""
    with open(ROOT / "results/tables/fidelity_30d_summary.json") as f:
        fid = json.load(f)["methods"]

    methods = [
        ("Q-Aug (Proposed)", fid["qaug"], PALETTE["Q-Aug"]),
        ("Classical GAN", fid["classical_gan"], PALETTE["Classical GAN"]),
        ("SMOTE", fid["smote"], PALETTE["SMOTE"]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Normalized 30D Fidelity Metrics
    ax = axes[0]
    metric_keys = [
        ("mean_ks_statistic", "Mean KS (↓)"),
        ("mean_wasserstein_distance", "Wasserstein (↓)"),
        ("multivariate_30d_mmd", "30D MMD (↓)"),
        ("mean_correlation_diff", "Corr Diff (↓)"),
        ("diversity_ratio", "Diversity Ratio (↑)"),
    ]
    x = np.arange(len(metric_keys))
    width = 0.25

    for idx, (label, data, color) in enumerate(methods):
        vals = [data[k] for k, _ in metric_keys]
        bars = ax.bar(x + (idx - 1) * width, vals, width, label=label, color=color, edgecolor="white", linewidth=0.7)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.015,
                f"{v:.3f}" if v < 0.1 else f"{v:.2f}",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold", rotation=0,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metric_keys], fontsize=9.5)
    ax.set_ylabel("Metric Value")
    ax.set_ylim(0, 1.08)
    ax.set_title("A. 30-Dimensional Holdout Fidelity & Diversity (n=99)")
    ax.legend(loc="upper left", fontsize=9)

    # Panel B: Reassembly Paradigm Ablation (results/ablation_results.csv)
    ax2 = axes[1]
    ab = pd.read_csv(ROOT / "results/ablation_results.csv").sort_values("mean_cv_auprc", ascending=True)
    y_pos = np.arange(len(ab))
    colors = ["#2563EB" if "kNN" in p else "#64748B" for p in ab["paradigm"]]
    bars2 = ax2.barh(
        y_pos, ab["mean_cv_auprc"], xerr=ab["std_cv_auprc"],
        color=colors, alpha=0.9, capsize=4, edgecolor="white", height=0.58
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(ab["paradigm"].str.replace("_", " "), fontsize=9.5)
    ax2.set_xlabel("5-Fold CV AUPRC (Mean ± Std)")
    ax2.set_xlim(0.78, 0.90)
    ax2.set_title("B. Manifold Reassembly Paradigm Ablation")
    for bar, mean_v, div_v in zip(bars2, ab["mean_cv_auprc"], ab["diversity_ratio"]):
        ax2.text(
            mean_v + 0.002, bar.get_y() + bar.get_height() / 2 + 0.14,
            f"AUPRC: {mean_v:.4f} | Div: {div_v:.2f}",
            va="center", ha="left", fontsize=8, color="#1E293B"
        )

    fig.suptitle("Q-Aug Generative Realism & Manifold Reassembly Performance", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "01_generative_fidelity_comparison.png")
    plt.close(fig)


def plot_02_downstream_benchmarks_and_cv():
    """Figure 2: 5-Fold Stratified CV & Random Stratified Split Benchmarks."""
    cv = pd.read_csv(ROOT / "results/tables/classifier_5fold_cv_results.csv")
    rnd = pd.read_csv(ROOT / "results/tables/classifier_benchmark_random_split.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Panel A: 5-Fold Stratified CV AUPRC
    ax = axes[0]
    cv_sorted = cv.sort_values("mean_auprc", ascending=True)
    y = np.arange(len(cv_sorted))
    colors = [PALETTE.get(c, "#6B7280") for c in cv_sorted["condition"]]
    bars = ax.barh(y, cv_sorted["mean_auprc"], xerr=cv_sorted["std_auprc"], color=colors, capsize=4, height=0.58)
    ax.set_yticks(y)
    ax.set_yticklabels(cv_sorted["condition"], fontsize=10)
    ax.set_xlabel("5-Fold Stratified CV AUPRC (Mean ± Std)")
    ax.set_xlim(0.80, 0.90)
    ax.set_title("A. 5-Fold Stratified Cross-Validation (XGBoost)")
    for bar, m, s in zip(bars, cv_sorted["mean_auprc"], cv_sorted["std_auprc"]):
        ax.text(m + s + 0.002, bar.get_y() + bar.get_height() / 2, f"{m:.4f} ± {s:.4f}", va="center", fontsize=8.5, fontweight="bold")
    ax.annotate(
        "Wilcoxon Q-Aug vs SMOTE: p = 0.0312",
        xy=(0.8553, 4), xytext=(0.805, 0.5),
        fontsize=8.5, bbox=dict(boxstyle="round,pad=0.3", fc="#EFF6FF", ec="#2563EB", alpha=0.9),
    )

    # Panel B: Random Stratified Test Split (AUPRC for XGBoost vs Random Forest)
    ax2 = axes[1]
    cond_order = ["No Augmentation", "SMOTE", "ADASYN", "Classical GAN", "Q-Aug"]
    x = np.arange(len(cond_order))
    w = 0.35
    xgb_vals = [rnd[(rnd["condition"] == c) & (rnd["classifier"] == "XGBoost")]["auprc"].values[0] for c in cond_order]
    rf_vals = [rnd[(rnd["condition"] == c) & (rnd["classifier"] == "Random Forest")]["auprc"].values[0] for c in cond_order]

    b1 = ax2.bar(x - w / 2, xgb_vals, w, label="XGBoost", color="#1D4ED8", alpha=0.9)
    b2 = ax2.bar(x + w / 2, rf_vals, w, label="Random Forest", color="#0EA5E9", alpha=0.85)
    for bars_grp in (b1, b2):
        for b in bars_grp:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.002, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7.8)

    ax2.set_xticks(x)
    ax2.set_xticklabels(cond_order, rotation=15, ha="right", fontsize=9.5)
    ax2.set_ylabel("Test AUPRC")
    ax2.set_ylim(0.82, 0.90)
    ax2.set_title("B. Random Stratified IID Test Split (56,962 txns)")
    ax2.legend(loc="lower right", fontsize=9)

    fig.suptitle("Downstream Classification Benchmarks (IID & 5-Fold CV)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "02_downstream_benchmarks_and_cv.png")
    plt.close(fig)


def plot_03_temporal_shift_and_breakthrough():
    """Figure 3: Temporal Distribution Shift & 5-Seed Breakthrough Campaign."""
    ds = pd.read_csv(ROOT / "results/tables/downstream_4layer_vs_baselines.csv")
    bt = pd.read_csv(ROOT / "results/breakthrough_results.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))

    # Panel A: Chronological Future 20% Shift
    ax = axes[0]
    chrono = ds[ds["Split"] == "Chronological (Shift)"].copy()
    chrono["Label"] = chrono["Model"] + "\n(" + chrono["Classifier"] + ")"
    chrono = chrono.sort_values("AUPRC", ascending=True)
    y = np.arange(len(chrono))
    colors = ["#2563EB" if "Q-Aug" in m else ("#F59E0B" if "SMOTE" in m else "#6B7280") for m in chrono["Model"]]

    b_auprc = ax.barh(y + 0.18, chrono["AUPRC"], height=0.34, label="AUPRC", color=colors, alpha=0.95)
    b_f1 = ax.barh(y - 0.18, chrono["F1_Score"], height=0.34, label="F1-Score", color=colors, alpha=0.55, hatch="//", edgecolor="white")

    for b in b_auprc:
        ax.text(b.get_width() + 0.003, b.get_y() + b.get_height() / 2, f"{b.get_width():.4f}", va="center", fontsize=8, fontweight="bold")
    for b in b_f1:
        ax.text(b.get_width() + 0.003, b.get_y() + b.get_height() / 2, f"{b.get_width():.4f}", va="center", fontsize=8)

    ax.set_yticks(y)
    ax.set_yticklabels(chrono["Label"], fontsize=8.8)
    ax.set_xlabel("Score on Chronological Future 20% Split (75 Frauds)")
    ax.set_xlim(0.72, 0.89)
    ax.set_title("A. Real-World Temporal Distribution Shift")
    ax.legend(loc="lower right", fontsize=9)

    # Panel B: 5-Seed Breakthrough Campaign vs Literature Targets
    ax2 = axes[1]
    summary = bt.groupby("configuration")[["AUPRC", "AUC", "F1", "temporal_AUC"]].agg(["mean", "std"])
    configs = ["Q-AUG-AUPRC", "Q-AUG-AUC", "Q-AUG-F1"]
    x = np.arange(len(configs))
    w = 0.25

    auprc_m = [summary.loc[c, ("AUPRC", "mean")] for c in configs]
    auprc_s = [summary.loc[c, ("AUPRC", "std")] for c in configs]
    f1_m = [summary.loc[c, ("F1", "mean")] for c in configs]
    f1_s = [summary.loc[c, ("F1", "std")] for c in configs]
    tauc_m = [summary.loc[c, ("temporal_AUC", "mean")] for c in configs]
    tauc_s = [summary.loc[c, ("temporal_AUC", "std")] for c in configs]

    b1 = ax2.bar(x - w, auprc_m, w, yerr=auprc_s, capsize=3, label="IID AUPRC (Target ≥ 0.871)", color="#2563EB")
    b2 = ax2.bar(x, f1_m, w, yerr=f1_s, capsize=3, label="OOF F1-Score", color="#10B981")
    b3 = ax2.bar(x + w, tauc_m, w, yerr=tauc_s, capsize=3, label="Chrono AUC-ROC (Target ≥ 0.9887)", color="#8B5CF6")

    ax2.axhline(0.871, color="#2563EB", linestyle="--", linewidth=1.1, alpha=0.75)
    ax2.axhline(0.9887, color="#8B5CF6", linestyle=":", linewidth=1.2, alpha=0.8)

    for grp in (b1, b2, b3):
        for b in grp:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.006, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(configs, fontsize=10)
    ax2.set_ylabel("5-Seed Mean Score (± Std)")
    ax2.set_ylim(0.80, 1.03)
    ax2.set_title("B. 5-Seed Breakthrough Campaign vs Literature Targets")
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.suptitle("Temporal Robustness & Targeted Benchmark Breakthroughs", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "03_temporal_shift_and_breakthrough.png")
    plt.close(fig)


def plot_04_rigorous_eval_summary():
    """Figure 4: Rigorous Fold-Isolated Evaluation (IID & Temporal + Paired CIs)."""
    df = pd.read_csv(ROOT / "experiments/rigorous/results/results_long.csv")
    ok = df[df["status"] == "ok"].copy()
    paired = pd.read_csv(ROOT / "experiments/rigorous/results/tables/paired_statistics.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: AUPRC by Condition across IID & Temporal Protocols
    ax = axes[0]
    order = ["qaug_4layer", "qaug_2layer", "product_vqc", "classical_gan", "smote", "borderline_smote", "adasyn", "no_augmentation", "scale_pos_weight"]
    labels = ["Q-Aug 4L", "Q-Aug 2L", "Product VQC", "Classical GAN", "SMOTE", "Borderline SMOTE", "ADASYN", "No Aug", "Scale Pos Wt"]
    sns.boxplot(
        data=ok, y="condition", x="auprc", hue="protocol",
        order=order, ax=ax, palette={"iid": "#3B82F6", "temporal": "#F59E0B"},
        width=0.65, fliersize=2.5, linewidth=0.9
    )
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Outer-Fold Test AUPRC")
    ax.set_ylabel("")
    ax.set_title("A. Rigorous Fold-Isolated AUPRC (5x5 IID & 5 Temporal Blocks)")
    ax.legend(title="Protocol", loc="lower left", fontsize=8.5)

    # Panel B: Paired Bootstrap 95% CIs (Temporal & IID)
    ax2 = axes[1]
    paired["label"] = paired["protocol"].str.upper() + ": " + paired["comparison"]
    paired_sorted = paired.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(paired_sorted))
    colors = ["#10B981" if (lo > 0) else ("#EF4444" if hi < 0 else "#64748B") for lo, hi in zip(paired_sorted["ci_low"], paired_sorted["ci_high"])]

    ax2.axvline(0.0, color="#111827", linestyle="--", linewidth=1.1)
    for idx, row in paired_sorted.iterrows():
        ax2.plot([row["ci_low"], row["ci_high"]], [idx, idx], color=colors[idx], linewidth=2.4)
        ax2.scatter([row["mean_difference"]], [idx], color=colors[idx], s=42, zorder=4)

    ax2.set_yticks(y)
    ax2.set_yticklabels(paired_sorted["label"], fontsize=8.5)
    ax2.set_xlabel("Paired Δ AUPRC (95% Bootstrap CI)")
    ax2.set_title("B. Paired Bootstrap Significance (Green = CI > 0)")

    fig.suptitle("Strict Fold-Isolated Evaluation (`experiments/rigorous/`)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "04_rigorous_eval_summary.png")
    plt.close(fig)


def plot_05_quantum_ablations_and_noise():
    """Figure 5: Feature Maps/Depth Ablation, Augmentation Ratio, and NISQ Noise."""
    fm = pd.read_csv(ROOT / "results/tables/ablation_feature_maps_and_depth.csv").sort_values("composite_score", ascending=True)
    aug = pd.read_csv(ROOT / "results/tables/augmentation_ratio_ablation.csv")
    noise = pd.read_csv(ROOT / "results/tables/noise_simulation_results.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel A: Feature Maps & Depth
    ax = axes[0]
    y = np.arange(len(fm))
    colors = ["#1D4ED8" if eid == "angle_y_L4" else ("#3B82F6" if eid in ("angle_plus_zz_map_L2", "angle_y_L3") else "#94A3B8") for eid in fm["exp_id"]]
    bars = ax.barh(y, fm["composite_score"], color=colors, height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(fm["name"].str.replace("Angle-Y ", "RY ").str.replace("Feature Map", "Map"), fontsize=8)
    ax.set_xlabel("Composite Fidelity Error (↓ Better)")
    ax.set_title("A. Feature Map & VQC Depth Ablation")
    for b in bars:
        ax.text(b.get_width() + 0.005, b.get_y() + b.get_height() / 2, f"{b.get_width():.3f}", va="center", fontsize=7.5)
    ax.set_xlim(0, 0.50)

    # Panel B: Augmentation Ratio Curve
    ax2 = axes[1]
    ax2.plot(aug["ratio_percent"], aug["mean_cv_auprc"], marker="o", color="#2563EB", linewidth=2.2, label="Mean CV AUPRC")
    ax2.fill_between(
        aug["ratio_percent"],
        aug["mean_cv_auprc"] - aug["std_cv_auprc"],
        aug["mean_cv_auprc"] + aug["std_cv_auprc"],
        color="#2563EB", alpha=0.15, label="±1 Std"
    )
    best_idx = aug["mean_cv_auprc"].idxmax()
    ax2.scatter([aug.loc[best_idx, "ratio_percent"]], [aug.loc[best_idx, "mean_cv_auprc"]], color="#EF4444", s=70, zorder=5, label=f"Peak: {aug.loc[best_idx, 'ratio_percent']:.0f}% ({aug.loc[best_idx, 'mean_cv_auprc']:.4f})")
    ax2.set_xlabel("Synthetic Fraud Augmentation Ratio (%)")
    ax2.set_ylabel("5-Fold CV AUPRC")
    ax2.set_title("B. Augmentation Ratio Sensitivity")
    ax2.legend(loc="lower left", fontsize=8)

    # Panel C: NISQ Noise Robustness
    ax3 = axes[2]
    ax3.plot(noise["gate_error_percent"], noise["mean_ks_statistic"], marker="s", color="#10B981", linewidth=2.2, label="Mean KS (↓)")
    ax3.plot(noise["gate_error_percent"], noise["mmd_rbf"], marker="^", color="#F59E0B", linewidth=2.2, label="RBF MMD (↓)")
    ax3.set_xlabel("Depolarizing Gate Error (%)")
    ax3.set_ylabel("Fidelity Error Metric")
    ax3.set_ylim(0.08, 0.22)
    ax3.set_title("C. NISQ Depolarizing Noise Robustness")
    ax3.legend(loc="center right", fontsize=8.5)

    fig.suptitle("Quantum Circuit Design Ablations & Hardware Noise Resilience", fontsize=14, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "05_quantum_ablations_and_noise.png")
    plt.close(fig)


def plot_06_classifier_tuning_and_ensemble():
    """Figure 6: Phase 4 Classifier Tuning & OOF Stacking Ensemble."""
    opt = pd.read_csv(ROOT / "results/optimization_results.csv")
    p4 = opt[opt["phase"] == "Phase_4_Classifier_Tuning"].copy()

    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    x = np.arange(len(p4))
    w = 0.26

    b1 = ax.bar(x - w, p4["oof_auprc"], w, label="OOF 5-Fold AUPRC", color="#3B82F6")
    b2 = ax.bar(x, p4["test_auprc"], w, label="Test AUPRC", color="#1D4ED8")
    b3 = ax.bar(x + w, p4["test_f1_at_oof_tau"], w, label="Test F1 (at OOF τ)", color="#10B981")

    for grp in (b1, b2, b3):
        for b in grp:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.002, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7.8)

    ax.set_xticks(x)
    ax.set_xticklabels(p4["model_name"].str.replace("_", " "), rotation=15, ha="right", fontsize=9.5)
    ax.set_ylabel("Score")
    ax.set_ylim(0.80, 0.90)
    ax.set_title("Phase 4: Classifier Hyperparameter Tuning & OOF Stacking Ensemble", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "06_classifier_tuning_and_ensemble.png")
    plt.close(fig)


if __name__ == "__main__":
    plot_01_generative_fidelity()
    plot_02_downstream_benchmarks_and_cv()
    plot_03_temporal_shift_and_breakthrough()
    plot_04_rigorous_eval_summary()
    plot_05_quantum_ablations_and_noise()
    plot_06_classifier_tuning_and_ensemble()
    print(f"Successfully generated 6 figures in {OUT_DIR}")
