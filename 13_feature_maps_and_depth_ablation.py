"""
Q-Aug — Ablation Study: Post-Angle Feature Maps (Z, ZZ, Pauli) & Circuit Depth Scaling

Evaluates:
1. Feature Map after Angle Encoding:
   - Angle-Y only (Baseline)
   - Angle-Y + Z Feature Map (Single-qubit Rz phase rotation on all qubits)
   - Angle-Y + ZZ Feature Map (Rz + ring-connected ZZ phase interaction gates)
   - Angle-Y + Pauli Feature Map (Rz + Rx single-qubit + ring ZZ and XX entangling gates)
2. Variational Depth Scaling:
   - 2 Layers (Baseline)
   - 3 Layers
   - 4 Layers
3. Synergistic Combinations (Feature Maps + 3/4 Layers)

Evaluated against unseen holdout fraud data (fraud_fidelity_holdout.csv).
Metrics: Mean KS, Wasserstein, Multiscale RBF MMD, Correlation difference, Std ratio error, Composite score.
"""

from __future__ import annotations

import argparse
import json
import random
import time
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
# pyrefly: ignore [missing-import]
from torch.utils.data import DataLoader, TensorDataset

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
PREPARED_DIR = DATA_DIR / "prepared"
RESULTS_DIR = PROJECT_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

FRAUD_TRAIN_CSV = PREPARED_DIR / "fraud_train.csv"
HOLDOUT_CSV = PREPARED_DIR / "fraud_fidelity_holdout.csv"
SCALER_PATH = PREPARED_DIR / "minmax_scaler.joblib"
FEATURES_PATH = PREPARED_DIR / "selected_qubit_features.json"

RANDOM_STATE = 42
N_QUBITS = 8


def set_seed(seed: int = RANDOM_STATE) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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


class AdvancedQuantumGenerator(nn.Module):
    """
    Quantum Generator featuring Angle Encoding followed by optional Feature Maps:
    - feature_map: 'none' (Angle-Y only), 'z_map', 'zz_map', 'pauli_map'
    - n_layers: 2, 3, 4 (Variational Ansatz Depth)
    - Entanglement: Ring CNOTs
    - Classical Decoder: nn.Linear(8, 16) -> Tanh -> Linear(16, 8) -> Sigmoid
    """
    def __init__(
        self,
        n_qubits: int = 8,
        n_layers: int = 2,
        feature_map: str = "none",
        decoder_hidden_dim: int = 16,
        diff_method: str = "backprop",
    ):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.feature_map = feature_map

        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev, interface="torch", diff_method=diff_method)
        def circuit(inputs, weights):
            # ==============================================================
            # STEP 1: INITIAL ANGLE ENCODING (Ry rotations)
            # ==============================================================
            qml.AngleEmbedding(inputs * torch.pi, wires=range(n_qubits), rotation="Y")

            # ==============================================================
            # STEP 2: POST-ANGLE FEATURE MAP
            # ==============================================================
            if feature_map == "z_map":
                # Z Feature Map: Single-qubit Pauli-Z phase rotations
                for i in range(n_qubits):
                    qml.RZ(2.0 * torch.pi * inputs[:, i], wires=i)

            elif feature_map == "zz_map":
                # ZZ Feature Map: Single-qubit Rz + Two-qubit ZZ ring phase gates
                for i in range(n_qubits):
                    qml.RZ(2.0 * torch.pi * inputs[:, i], wires=i)

                for i in range(n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                    qml.RZ(2.0 * torch.pi * (1.0 - inputs[:, i]) * (1.0 - inputs[:, i + 1]), wires=i + 1)
                    qml.CNOT(wires=[i, i + 1])
                # Ring wrap-around
                qml.CNOT(wires=[n_qubits - 1, 0])
                qml.RZ(2.0 * torch.pi * (1.0 - inputs[:, n_qubits - 1]) * (1.0 - inputs[:, 0]), wires=0)
                qml.CNOT(wires=[n_qubits - 1, 0])

            elif feature_map == "pauli_map":
                # Pauli Feature Map: Full multi-basis expansion (Rz, Rx, ZZ, XX)
                for i in range(n_qubits):
                    qml.RZ(2.0 * torch.pi * inputs[:, i], wires=i)
                    qml.RX(torch.pi * inputs[:, i], wires=i)

                for i in range(n_qubits - 1):
                    # ZZ interaction
                    qml.CNOT(wires=[i, i + 1])
                    qml.RZ(2.0 * torch.pi * (1.0 - inputs[:, i]) * (1.0 - inputs[:, i + 1]), wires=i + 1)
                    qml.CNOT(wires=[i, i + 1])

                    # XX interaction (Hadamard transformed)
                    qml.Hadamard(wires=i)
                    qml.Hadamard(wires=i + 1)
                    qml.CNOT(wires=[i, i + 1])
                    qml.RZ(2.0 * torch.pi * inputs[:, i] * inputs[:, i + 1], wires=i + 1)
                    qml.CNOT(wires=[i, i + 1])
                    qml.Hadamard(wires=i)
                    qml.Hadamard(wires=i + 1)

                # Ring wrap-around ZZ and XX
                qml.CNOT(wires=[n_qubits - 1, 0])
                qml.RZ(2.0 * torch.pi * (1.0 - inputs[:, n_qubits - 1]) * (1.0 - inputs[:, 0]), wires=0)
                qml.CNOT(wires=[n_qubits - 1, 0])

                qml.Hadamard(wires=n_qubits - 1)
                qml.Hadamard(wires=0)
                qml.CNOT(wires=[n_qubits - 1, 0])
                qml.RZ(2.0 * torch.pi * inputs[:, n_qubits - 1] * inputs[:, 0], wires=0)
                qml.CNOT(wires=[n_qubits - 1, 0])
                qml.Hadamard(wires=n_qubits - 1)
                qml.Hadamard(wires=0)

            # ==============================================================
            # STEP 3: TRAINABLE HARDWARE-EFFICIENT VARIATIONAL LAYERS
            # ==============================================================
            for layer in range(n_layers):
                for wire in range(n_qubits):
                    qml.RY(weights[layer, wire, 0], wires=wire)
                    qml.RZ(weights[layer, wire, 1], wires=wire)

                # Ring CNOT Entanglement
                for wire in range(n_qubits - 1):
                    qml.CNOT(wires=[wire, wire + 1])
                qml.CNOT(wires=[n_qubits - 1, 0])

            return [qml.expval(qml.PauliZ(w)) for w in range(n_qubits)]

        weight_shapes = {"weights": (n_layers, n_qubits, 2)}
        self.quantum_layer = qml.qnn.TorchLayer(circuit, weight_shapes)

        # Classical post-processing decoder
        self.decoder = nn.Sequential(
            nn.Linear(n_qubits, decoder_hidden_dim),
            nn.Tanh(),
            nn.Linear(decoder_hidden_dim, n_qubits),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        q_out = self.quantum_layer(z)
        return self.decoder(q_out)


class Discriminator(nn.Module):
    def __init__(self, n_features: int = 8, hidden_dim: int = 32):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.10),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def train_and_evaluate(
    X_train: np.ndarray,
    X_holdout: np.ndarray,
    cfg: dict[str, Any],
    epochs: int = 250,
    batch_size: int = 32,
    lr_g: float = 0.001,
    lr_d: float = 0.002,
    seed: int = RANDOM_STATE,
) -> dict[str, Any]:
    set_seed(seed)
    device = torch.device("cpu")

    generator = AdvancedQuantumGenerator(
        n_qubits=N_QUBITS,
        n_layers=cfg["n_layers"],
        feature_map=cfg["feature_map"],
        decoder_hidden_dim=16,
    )
    discriminator = Discriminator(n_features=N_QUBITS)

    opt_g = torch.optim.Adam(generator.parameters(), lr=lr_g, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=lr_d, betas=(0.5, 0.999))
    criterion = nn.BCELoss()

    train_loader = DataLoader(TensorDataset(torch.tensor(X_train, dtype=torch.float32)), batch_size=batch_size, shuffle=True)

    t0 = time.time()
    for epoch in range(epochs):
        for (batch_real,) in train_loader:
            b_size = batch_real.size(0)

            # Discriminator Step
            opt_d.zero_grad()
            real_labels = torch.ones((b_size, 1), device=device) * 0.90
            fake_labels = torch.zeros((b_size, 1), device=device) + 0.10

            loss_d = criterion(discriminator(batch_real), real_labels) + \
                     criterion(discriminator(generator(torch.rand((b_size, N_QUBITS), device=device)).detach()), fake_labels)
            loss_d.backward()
            opt_d.step()

            # Generator Step
            opt_g.zero_grad()
            gen_data = generator(torch.rand((b_size, N_QUBITS), device=device))
            loss_g = criterion(discriminator(gen_data), torch.ones((b_size, 1), device=device))
            loss_g.backward()
            opt_g.step()

    runtime = time.time() - t0

    # Validation on holdout
    generator.eval()
    with torch.no_grad():
        z_eval = torch.rand((len(X_holdout), N_QUBITS), device=device)
        gen_eval = generator(z_eval).numpy()

    ks_stats = [float(stats.ks_2samp(X_holdout[:, i], gen_eval[:, i]).statistic) for i in range(N_QUBITS)]
    w_dists = [float(stats.wasserstein_distance(X_holdout[:, i], gen_eval[:, i])) for i in range(N_QUBITS)]

    mean_ks = float(np.mean(ks_stats))
    mean_w = float(np.mean(w_dists))
    mmd = compute_multiscale_rbf_mmd(X_holdout, gen_eval)

    corr_r = np.nan_to_num(np.corrcoef(X_holdout, rowvar=False))
    corr_g = np.nan_to_num(np.corrcoef(gen_eval, rowvar=False))
    mean_corr_diff = float(np.mean(np.abs(corr_r - corr_g)))

    std_ratios = gen_eval.std(axis=0) / (X_holdout.std(axis=0) + 1e-8)
    std_err = float(np.mean(np.abs(std_ratios - 1.0)))

    composite = (
        1.0 * mean_ks
        + 0.5 * mmd
        + 0.5 * mean_corr_diff
        + 0.3 * mean_w
        + 0.2 * std_err
    )

    return {
        "exp_id": cfg["exp_id"],
        "name": cfg["name"],
        "feature_map": cfg["feature_map"],
        "n_layers": cfg["n_layers"],
        "runtime_s": round(runtime, 2),
        "mean_ks": round(mean_ks, 4),
        "mean_wasserstein": round(mean_w, 4),
        "mmd_rbf": round(mmd, 4),
        "mean_corr_diff": round(mean_corr_diff, 4),
        "std_ratio_err": round(std_err, 4),
        "composite_score": round(composite, 4),
    }


def plot_results(df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    colors = []
    for x in df["exp_id"]:
        if "baseline" in x:
            colors.append("#2b5c8f")
        elif "z_map" in x:
            colors.append("#16a085")
        elif "zz_map" in x:
            colors.append("#e67e22")
        elif "pauli_map" in x:
            colors.append("#9b59b6")
        else:
            colors.append("#27ae60")

    base_ks = df.loc[df["exp_id"] == "baseline_angle_y_L2", "mean_ks"].values[0]
    base_mmd = df.loc[df["exp_id"] == "baseline_angle_y_L2", "mmd_rbf"].values[0]
    base_corr = df.loc[df["exp_id"] == "baseline_angle_y_L2", "mean_corr_diff"].values[0]
    base_comp = df.loc[df["exp_id"] == "baseline_angle_y_L2", "composite_score"].values[0]

    # 1. KS Statistic
    ax = axes[0, 0]
    ax.barh(df["name"], df["mean_ks"], color=colors, edgecolor="black", alpha=0.85)
    ax.axvline(base_ks, color="red", linestyle="--", linewidth=1.5, label=f"Baseline ({base_ks:.4f})")
    ax.set_title("Marginal Distribution Error: Mean KS [Lower is Better]")
    ax.set_xlabel("Mean KS Statistic")
    ax.legend(loc="lower right")
    ax.grid(axis="x", linestyle=":", alpha=0.6)

    # 2. MMD
    ax = axes[0, 1]
    ax.barh(df["name"], df["mmd_rbf"], color=colors, edgecolor="black", alpha=0.85)
    ax.axvline(base_mmd, color="red", linestyle="--", linewidth=1.5, label=f"Baseline ({base_mmd:.4f})")
    ax.set_title("Joint Distribution Discrepancy: Multiscale RBF MMD [Lower is Better]")
    ax.set_xlabel("MMD (RBF)")
    ax.legend(loc="lower right")
    ax.grid(axis="x", linestyle=":", alpha=0.6)

    # 3. Correlation Error
    ax = axes[1, 0]
    ax.barh(df["name"], df["mean_corr_diff"], color=colors, edgecolor="black", alpha=0.85)
    ax.axvline(base_corr, color="red", linestyle="--", linewidth=1.5, label=f"Baseline ({base_corr:.4f})")
    ax.set_title("Covariance Preservation: Mean Correlation Error [Lower is Better]")
    ax.set_xlabel("Mean Absolute Correlation Difference")
    ax.legend(loc="lower right")
    ax.grid(axis="x", linestyle=":", alpha=0.6)

    # 4. Composite Score
    ax = axes[1, 1]
    ax.barh(df["name"], df["composite_score"], color=colors, edgecolor="black", alpha=0.85)
    ax.axvline(base_comp, color="red", linestyle="--", linewidth=1.5, label=f"Baseline ({base_comp:.4f})")
    ax.set_title("Overall Composite Objective Score [Lower is Better]")
    ax.set_xlabel("Composite Score")
    ax.legend(loc="lower right")
    ax.grid(axis="x", linestyle=":", alpha=0.6)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved comparison figure to {out_path}")


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Q-AUG ABLATION: ANGLE ENCODING + FEATURE MAPS (Z, ZZ, PAULI) & DEPTH SCALING")
    print("=" * 80)

    fraud_train_df = pd.read_csv(FRAUD_TRAIN_CSV)
    fraud_holdout_df = pd.read_csv(HOLDOUT_CSV)
    scaler = joblib.load(SCALER_PATH)

    with FEATURES_PATH.open("r") as f:
        cfg = json.load(f)
    features = cfg["features"]
    all_features = cfg["all_features"]

    X_train = pd.DataFrame(scaler.transform(fraud_train_df[all_features]), columns=all_features)[features].to_numpy(dtype=np.float32)
    X_holdout = pd.DataFrame(scaler.transform(fraud_holdout_df[all_features]), columns=all_features)[features].to_numpy(dtype=np.float32)

    # Ablation matrix
    experiments = [
        # 1. Baseline
        {
            "exp_id": "baseline_angle_y_L2",
            "name": "Baseline: Angle-Y Only (2 Layers)",
            "feature_map": "none",
            "n_layers": 2,
        },
        # 2. Feature Maps at Baseline Depth (2 Layers)
        {
            "exp_id": "angle_plus_z_map_L2",
            "name": "Angle-Y + Z Feature Map (2 Layers)",
            "feature_map": "z_map",
            "n_layers": 2,
        },
        {
            "exp_id": "angle_plus_zz_map_L2",
            "name": "Angle-Y + ZZ Feature Map (2 Layers)",
            "feature_map": "zz_map",
            "n_layers": 2,
        },
        {
            "exp_id": "angle_plus_pauli_map_L2",
            "name": "Angle-Y + Pauli Feature Map (2 Layers)",
            "feature_map": "pauli_map",
            "n_layers": 2,
        },
        # 3. Circuit Depth Scaling (Angle-Y only)
        {
            "exp_id": "angle_y_L3",
            "name": "Angle-Y Only (3 Layers)",
            "feature_map": "none",
            "n_layers": 3,
        },
        {
            "exp_id": "angle_y_L4",
            "name": "Angle-Y Only (4 Layers)",
            "feature_map": "none",
            "n_layers": 4,
        },
        # 4. Synergistic Combinations (Feature Maps + 3/4 Layers)
        {
            "exp_id": "angle_plus_z_map_L3",
            "name": "Angle-Y + Z Map (3 Layers)",
            "feature_map": "z_map",
            "n_layers": 3,
        },
        {
            "exp_id": "angle_plus_zz_map_L3",
            "name": "Angle-Y + ZZ Map (3 Layers)",
            "feature_map": "zz_map",
            "n_layers": 3,
        },
        {
            "exp_id": "angle_plus_pauli_map_L3",
            "name": "Angle-Y + Pauli Map (3 Layers)",
            "feature_map": "pauli_map",
            "n_layers": 3,
        },
        {
            "exp_id": "angle_plus_zz_map_L4",
            "name": "Angle-Y + ZZ Map (4 Layers)",
            "feature_map": "zz_map",
            "n_layers": 4,
        },
    ]

    all_results = []
    for i, exp in enumerate(experiments, start=1):
        print(f"\n[{i}/{len(experiments)}] Running {exp['name']} (Map: {exp['feature_map']} | Layers: {exp['n_layers']})...", flush=True)
        res = train_and_evaluate(
            X_train=X_train,
            X_holdout=X_holdout,
            cfg=exp,
            epochs=250,
            batch_size=32,
            lr_g=0.001,
            lr_d=0.002,
            seed=RANDOM_STATE,
        )
        all_results.append(res)
        print(f"  -> Done in {res['runtime_s']}s | Mean KS: {res['mean_ks']} | MMD: {res['mmd_rbf']} | CorrDiff: {res['mean_corr_diff']} | Composite: {res['composite_score']}", flush=True)

    results_df = pd.DataFrame(all_results)
    out_csv = TABLES_DIR / "ablation_feature_maps_and_depth.csv"
    results_df.to_csv(out_csv, index=False)
    print(f"\nSaved ablation table to {out_csv}")

    out_fig = FIGURES_DIR / "ablation_feature_maps_and_depth.png"
    plot_results(results_df, out_fig)

    print("\n" + "=" * 80)
    print("SUMMARY COMPARISON TABLE (Sorted by Composite Score - Lower is Better):")
    print("=" * 80)
    summary_cols = [
        "name", "feature_map", "n_layers", "runtime_s",
        "mean_ks", "mmd_rbf", "mean_corr_diff", "composite_score"
    ]
    print(results_df[summary_cols].sort_values("composite_score").to_string(index=False))


if __name__ == "__main__":
    main()
