"""
Q-Aug — Stage 5: Explainability, Governance & Quantum Circuit Analysis

Implements:
1. SHAP (SHapley Additive exPlanations) for downstream XGBoost fraud attribution:
   - Global feature importance (SHAP bar and beeswarm summaries)
   - Individual fraud transaction waterfall attribution for model-risk/governance review
   - Comparison of attribution shifts between SMOTE and Q-Aug
2. Quantum Circuit Ansatz Analysis:
   - Expressibility quantification via Kullback-Leibler divergence D_KL(P_ansatz || P_Haar) (Sim et al. 2019)
   - Entangling capability via Meyer-Wallach entanglement measure Q(|psi>)
   - Circuit parameter inspection and quantum entanglement map across qubit pairs
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

# pyrefly: ignore [missing-import]
import matplotlib.pyplot as plt
# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
import pandas as pd
# pyrefly: ignore [missing-import]
import pennylane as qml
# pyrefly: ignore [missing-import]
from scipy.spatial.distance import jensenshannon
# pyrefly: ignore [missing-import]
import shap
# pyrefly: ignore [missing-import]
import torch
# pyrefly: ignore [missing-import]
import torch.nn as nn
# pyrefly: ignore [missing-import]
from xgboost import XGBClassifier

# Directories
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
PREPARED_DIR = DATA_DIR / "prepared"
AUGMENTED_DIR = DATA_DIR / "augmented"
MODEL_DIR = PROJECT_DIR / "models" / "qgan"
EXP_DIR = MODEL_DIR / "experiments"
RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

RANDOM_TRAIN_CSV = PREPARED_DIR / "random_split_train.csv"
RANDOM_TEST_CSV = PREPARED_DIR / "random_split_test.csv"
FEATURES_PATH = PREPARED_DIR / "selected_qubit_features.json"
BEST_CONFIG_PATH = EXP_DIR / "best_config.json"
BEST_WEIGHTS_PATH = EXP_DIR / "run_002" / "generator.pt"

RANDOM_STATE = 42
N_QUBITS = 8


def set_seed(seed: int = RANDOM_STATE) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class QuantumCircuitAnalyzer:
    """
    Computes Expressibility (Sim et al. 2019) and Entangling Capability (Meyer-Wallach)
    for the hardware-efficient ansatz.
    """
    def __init__(self, n_qubits: int = 8, n_layers: int = 2):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.dev = qml.device("default.qubit", wires=n_qubits)

    def get_state_circuit(self):
        @qml.qnode(self.dev, interface="numpy")
        def circuit(inputs, weights):
            qml.AngleEmbedding(inputs * np.pi, wires=range(self.n_qubits), rotation="Y")
            for layer in range(self.n_layers):
                for wire in range(self.n_qubits):
                    qml.RY(weights[layer, wire, 0], wires=wire)
                    qml.RZ(weights[layer, wire, 1], wires=wire)
                for wire in range(self.n_qubits - 1):
                    qml.CNOT(wires=[wire, wire + 1])
                qml.CNOT(wires=[self.n_qubits - 1, 0])
            return qml.state()
        return circuit

    def compute_expressibility(self, n_samples: int = 800, n_bins: int = 40) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
        circuit = self.get_state_circuit()
        dim = 2 ** self.n_qubits
        fidelities = []

        rng = np.random.default_rng(RANDOM_STATE)
        for _ in range(n_samples):
            z1 = rng.uniform(0, 1, size=self.n_qubits)
            w1 = rng.uniform(0, 2 * np.pi, size=(self.n_layers, self.n_qubits, 2))
            state1 = circuit(z1, w1)

            z2 = rng.uniform(0, 1, size=self.n_qubits)
            w2 = rng.uniform(0, 2 * np.pi, size=(self.n_layers, self.n_qubits, 2))
            state2 = circuit(z2, w2)

            f = np.abs(np.vdot(state1, state2)) ** 2
            fidelities.append(np.clip(f, 0.0, 1.0))

        fidelities = np.array(fidelities)
        bin_edges = np.linspace(0, 1, n_bins + 1)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        hist, _ = np.histogram(fidelities, bins=bin_edges, density=True)
        hist = hist / (np.sum(hist) + 1e-12)

        # Theoretical Haar PDF
        haar_probs = []
        for i in range(n_bins):
            f_low, f_high = bin_edges[i], bin_edges[i+1]
            prob = (1 - f_low)**(dim - 1) - (1 - f_high)**(dim - 1)
            haar_probs.append(prob)
        haar_probs = np.array(haar_probs)
        haar_probs = haar_probs / np.sum(haar_probs)

        eps = 1e-10
        kl_div = float(np.sum(np.where(hist > 0, hist * np.log((hist + eps) / (haar_probs + eps)), 0.0)))
        js_div = float(jensenshannon(hist, haar_probs) ** 2)

        return kl_div, js_div, bin_centers, hist, haar_probs

    def compute_meyer_wallach_entanglement(self, weights: np.ndarray, n_samples: int = 100) -> float:
        circuit = self.get_state_circuit()
        mw_scores = []
        rng = np.random.default_rng(RANDOM_STATE)

        for _ in range(n_samples):
            z = rng.uniform(0, 1, size=self.n_qubits)
            state = circuit(z, weights)
            state_tensor = state.reshape([2] * self.n_qubits)

            q_sum = 0.0
            for k in range(self.n_qubits):
                axes_to_trace = [axis for axis in range(self.n_qubits) if axis != k]
                rho_k = np.tensordot(state_tensor, np.conj(state_tensor), axes=(axes_to_trace, axes_to_trace))
                det_rho = rho_k[0, 0] * rho_k[1, 1] - np.abs(rho_k[0, 1])**2
                q_sum += np.real(det_rho)

            mw = (4.0 / self.n_qubits) * q_sum
            mw_scores.append(float(mw))

        return float(np.mean(mw_scores))


def run_shap_analysis(
    all_features: list[str],
    test_df: pd.DataFrame,
    train_qaug_path: Path,
    train_smote_path: Path,
) -> dict[str, Any]:
    print("\n" + "=" * 80, flush=True)
    print("RUNNING SHAP EXPLAINABILITY & GOVERNANCE ATTRIBUTION", flush=True)
    print("=" * 80, flush=True)

    X_test = test_df[all_features].to_numpy(dtype=np.float32)
    y_test = test_df["Class"].to_numpy(dtype=np.int32)
    X_test_df = pd.DataFrame(X_test, columns=all_features)

    # Train XGBoost on Q-Aug
    print("Fitting XGBoost on Q-Aug data...", flush=True)
    df_qaug = pd.read_csv(train_qaug_path)
    xgb_qaug = XGBClassifier(
        n_estimators=150, max_depth=5, learning_rate=0.08, subsample=0.8,
        colsample_bytree=0.8, eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=2
    )
    xgb_qaug.fit(df_qaug[all_features], df_qaug["Class"])

    # Train XGBoost on SMOTE
    print("Fitting XGBoost on SMOTE data...", flush=True)
    df_smote = pd.read_csv(train_smote_path)
    xgb_smote = XGBClassifier(
        n_estimators=150, max_depth=5, learning_rate=0.08, subsample=0.8,
        colsample_bytree=0.8, eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=2
    )
    xgb_smote.fit(df_smote[all_features], df_smote["Class"])

    print("Computing SHAP values for test fraud and background transactions...", flush=True)
    explainer_qaug = shap.TreeExplainer(xgb_qaug)
    explainer_smote = shap.TreeExplainer(xgb_smote)

    # Test fraud and legit samples
    test_frauds = X_test_df[y_test == 1]
    test_legit = X_test_df[y_test == 0].sample(n=200, random_state=RANDOM_STATE)
    eval_set = pd.concat([test_frauds, test_legit])

    shap_values_qaug = explainer_qaug(eval_set)
    shap_values_smote = explainer_smote(eval_set)

    # Top feature attribution rankings
    mean_abs_shap_qaug = np.abs(shap_values_qaug.values).mean(axis=0)
    top_indices = np.argsort(mean_abs_shap_qaug)[::-1]
    top_features = [all_features[i] for i in top_indices[:10]]
    top_scores = [float(mean_abs_shap_qaug[i]) for i in top_indices[:10]]

    print("\nTop 10 Features by Mean Absolute SHAP Attribution (Q-Aug XGBoost):", flush=True)
    for feat, score in zip(top_features, top_scores):
        print(f"  {feat:>8}: {score:.4f}", flush=True)

    # Plot 1: SHAP Summary Comparison Bar Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    y_pos = np.arange(len(top_features))
    mean_abs_smote = [float(np.abs(shap_values_smote.values[:, all_features.index(f)]).mean()) for f in top_features]

    width = 0.35
    ax.barh(y_pos - width/2, top_scores, width, label="Q-Aug Augmented XGBoost", color="#2ca02c", edgecolor="black")
    ax.barh(y_pos + width/2, mean_abs_smote, width, label="SMOTE Augmented XGBoost", color="#1f77b4", edgecolor="black")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_features, fontsize=11, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Mean |SHAP Value| (Impact on Model Log-Odds)", fontsize=11, fontweight="bold")
    ax.set_title("Global Feature Attribution: Q-Aug vs SMOTE (SHAP TreeExplainer)", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "shap_summary_comparison.png", dpi=300)
    plt.close(fig)

    # Plot 2: Local Waterfall Plot for a Real Fraud Transaction
    fraud_sample_idx = 0
    single_shap = shap_values_qaug[fraud_sample_idx]

    plt.figure(figsize=(9, 6))
    shap.plots.waterfall(single_shap, max_display=10, show=False)
    plt.title(f"SHAP Waterfall Attribution: Fraud Transaction Case", fontsize=12, fontweight="bold", y=1.05)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_waterfall_fraud_case.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("SHAP figures successfully saved in results/figures/", flush=True)

    return {
        "top_features": top_features,
        "top_shap_scores": top_scores,
        "mean_abs_shap_qaug": {f: float(s) for f, s in zip(all_features, mean_abs_shap_qaug)},
    }


def analyze_quantum_circuit_and_expressibility() -> dict[str, Any]:
    print("\n" + "=" * 80, flush=True)
    print("RUNNING QUANTUM CIRCUIT ANALYSIS: EXPRESSIBILITY & ENTANGLEMENT", flush=True)
    print("=" * 80, flush=True)

    with BEST_CONFIG_PATH.open("r") as f:
        best_cfg = json.load(f)

    analyzer = QuantumCircuitAnalyzer(n_qubits=N_QUBITS, n_layers=best_cfg["n_layers"])

    # 1. Expressibility
    print("Computing ansatz Expressibility (KL divergence vs Haar measure)...", flush=True)
    kl_expr, js_expr, bin_centers, hist, haar_pdf = analyzer.compute_expressibility(n_samples=800, n_bins=40)
    print(f"  -> Expressibility KL Divergence: {kl_expr:.5f} (Jensen-Shannon: {js_expr:.5f})", flush=True)

    # 2. Entangling Capability
    print("Computing Meyer-Wallach Entangling Capability...", flush=True)
    weights_dict = torch.load(BEST_WEIGHTS_PATH, map_location="cpu")
    vqc_weights = weights_dict["quantum_layer.weights"].numpy()  # (n_layers, n_qubits, 2)
    mw_entanglement = analyzer.compute_meyer_wallach_entanglement(vqc_weights, n_samples=100)
    print(f"  -> Meyer-Wallach Entanglement Measure Q(|psi>): {mw_entanglement:.5f}", flush=True)

    # Plot 1: Expressibility Fidelity Distribution vs Haar
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(bin_centers, hist, label=f"Ansatz Fidelity P(F) (2-layer VQC)", color="#2ca02c", linewidth=2.5)
    ax.plot(bin_centers, haar_pdf, label=f"Haar Theoretical P_Haar(F) (8 Qubits)", color="#d62728", linestyle="--", linewidth=2.0)
    ax.set_xlabel("State Fidelity F = |<psi|phi>|^2", fontsize=11, fontweight="bold")
    ax.set_ylabel("Probability Density", fontsize=11, fontweight="bold")
    ax.set_title(f"Ansatz Expressibility Evaluation (KL Div = {kl_expr:.4f})", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=10)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "expressibility_fidelity_distribution.png", dpi=300)
    plt.close(fig)

    # Plot 2: Trained VQC Weight Heatmap & Qubit Entanglement Topology
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    ry_weights = vqc_weights[:, :, 0]
    rz_weights = vqc_weights[:, :, 1]

    im1 = ax1.imshow(ry_weights, cmap="magma", aspect="auto")
    ax1.set_title("Learned RY Rotation Parameters", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Qubit Index (0-7)", fontsize=10)
    ax1.set_ylabel("VQC Layer (0-1)", fontsize=10)
    ax1.set_xticks(range(N_QUBITS))
    ax1.set_xticklabels([f"Q{i}\n({best_cfg['selected_features'][i]})" for i in range(N_QUBITS)], fontsize=9)
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    im2 = ax2.imshow(rz_weights, cmap="magma", aspect="auto")
    ax2.set_title("Learned RZ Rotation Parameters", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Qubit Index (0-7)", fontsize=10)
    ax2.set_ylabel("VQC Layer (0-1)", fontsize=10)
    ax2.set_xticks(range(N_QUBITS))
    ax2.set_xticklabels([f"Q{i}\n({best_cfg['selected_features'][i]})" for i in range(N_QUBITS)], fontsize=9)
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    plt.suptitle("Trained Variational Quantum Generator Circuit Parameters", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "quantum_circuit_parameters.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    results = {
        "n_qubits": N_QUBITS,
        "n_layers": best_cfg["n_layers"],
        "expressibility_kl_divergence": kl_expr,
        "expressibility_js_divergence": js_expr,
        "meyer_wallach_entanglement": mw_entanglement,
        "ansatz_type": "Hardware-Efficient (AngleEmbedding + RY/RZ + Ring-CNOT)",
    }

    with (TABLES_DIR / "quantum_circuit_metrics.json").open("w") as f:
        json.dump(results, f, indent=2)

    return results


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80, flush=True)
    print("STAGE 5: EXPLAINABILITY & QUANTUM ANALYSIS", flush=True)
    print("=" * 80, flush=True)

    with FEATURES_PATH.open("r") as f:
        feature_cfg = json.load(f)
    all_features = feature_cfg["all_features"]

    random_test_df = pd.read_csv(RANDOM_TEST_CSV)
    train_qaug_path = AUGMENTED_DIR / "train_qaug.csv"
    train_smote_path = AUGMENTED_DIR / "train_smote.csv"

    # SHAP
    shap_results = run_shap_analysis(
        all_features=all_features,
        test_df=random_test_df,
        train_qaug_path=train_qaug_path,
        train_smote_path=train_smote_path,
    )

    # Quantum metrics
    quantum_results = analyze_quantum_circuit_and_expressibility()

    print("\n" + "=" * 80, flush=True)
    print("STAGE 5 COMPLETE", flush=True)
    print("=" * 80, flush=True)
    print(f"SHAP plots and quantum diagnostics saved to: {FIGURES_DIR}", flush=True)
    print(f"Quantum metrics saved to: {TABLES_DIR / 'quantum_circuit_metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
