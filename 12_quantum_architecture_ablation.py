"""
Q-Aug — Ablation Study: Quantum Architecture, Feature Scaling & Entanglement

Tests:
1. Feature scaling: 8 features (baseline) vs 10 features vs 12 features
2. Feature mapping: Angle Embedding (baseline) vs Second-Order Pauli-Z (ZZ) Feature Map
3. Entanglement topologies: Ring Entanglement (baseline) vs Linear Entanglement vs All-to-all Entanglement
4. Synergistic combinations (10Q + ZZ + Ring, 12Q + ZZ + Ring)

Evaluates on:
- Unseen holdout fraud data (fraud_fidelity_holdout.csv)
- Metrics: Mean KS statistic, Mean Wasserstein distance, Multiscale RBF MMD, Correlation error, Std ratio error, Composite score
- Direct head-to-head evaluation on the common top-8 core features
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

# Canonical Feature Rankings (Top 12 from Mutual Information)
RANKED_FEATURES_12 = [
    "V14", "V17", "V12", "V10", "V11", "V16", "V4", "V3", "V9", "V18", "V7", "V2"
]
CORE_8_FEATURES = RANKED_FEATURES_12[:8]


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


class AblationQuantumGenerator(nn.Module):
    """
    Flexible Quantum Generator supporting:
    - n_qubits: 8, 10, 12
    - embedding: 'angle_y' or 'zz_map'
    - entanglement: 'linear', 'ring', or 'full'
    - decoder_hidden_dim: intermediate hidden dimension (default: 16)
    """
    def __init__(
        self,
        n_qubits: int = 8,
        n_layers: int = 2,
        embedding: str = "angle_y",
        entanglement: str = "ring",
        decoder_hidden_dim: int = 16,
        diff_method: str = "backprop",
    ):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.embedding = embedding
        self.entanglement = entanglement

        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev, interface="torch", diff_method=diff_method)
        def circuit(inputs, weights):
            # 1. Quantum State Preparation / Feature Mapping
            if embedding == "angle_y":
                # Standard Angle Embedding (Ry rotations)
                qml.AngleEmbedding(inputs * torch.pi, wires=range(n_qubits), rotation="Y")

            elif embedding == "zz_map":
                # Second-order Pauli-Z (ZZ) Feature Map
                # First layer: Hadamards + single-qubit Rz
                for i in range(n_qubits):
                    qml.Hadamard(wires=i)
                    qml.RZ(2.0 * torch.pi * inputs[:, i], wires=i)

                # Second layer: Entangling ZZ phase gates
                if entanglement == "linear":
                    for i in range(n_qubits - 1):
                        qml.CNOT(wires=[i, i + 1])
                        qml.RZ(2.0 * torch.pi * (1.0 - inputs[:, i]) * (1.0 - inputs[:, i + 1]), wires=i + 1)
                        qml.CNOT(wires=[i, i + 1])
                elif entanglement in ("ring", "full"):
                    # Ring-connected ZZ phase gates
                    for i in range(n_qubits - 1):
                        qml.CNOT(wires=[i, i + 1])
                        qml.RZ(2.0 * torch.pi * (1.0 - inputs[:, i]) * (1.0 - inputs[:, i + 1]), wires=i + 1)
                        qml.CNOT(wires=[i, i + 1])
                    qml.CNOT(wires=[n_qubits - 1, 0])
                    qml.RZ(2.0 * torch.pi * (1.0 - inputs[:, n_qubits - 1]) * (1.0 - inputs[:, 0]), wires=0)
                    qml.CNOT(wires=[n_qubits - 1, 0])

            # 2. Trainable Variational Entangling Layers
            for layer in range(n_layers):
                for wire in range(n_qubits):
                    qml.RY(weights[layer, wire, 0], wires=wire)
                    qml.RZ(weights[layer, wire, 1], wires=wire)

                # Entanglement pattern
                if entanglement == "linear":
                    for wire in range(n_qubits - 1):
                        qml.CNOT(wires=[wire, wire + 1])

                elif entanglement == "ring":
                    for wire in range(n_qubits - 1):
                        qml.CNOT(wires=[wire, wire + 1])
                    qml.CNOT(wires=[n_qubits - 1, 0])

                elif entanglement == "full":
                    for wire_a in range(n_qubits):
                        for wire_b in range(wire_a + 1, n_qubits):
                            qml.CNOT(wires=[wire_a, wire_b])

            return [qml.expval(qml.PauliZ(w)) for w in range(n_qubits)]

        weight_shapes = {"weights": (n_layers, n_qubits, 2)}
        self.quantum_layer = qml.qnn.TorchLayer(circuit, weight_shapes)

        # 3. Classical Decoder Network (N -> 16 -> N)
        self.decoder = nn.Sequential(
            nn.Linear(n_qubits, decoder_hidden_dim),
            nn.Tanh(),
            nn.Linear(decoder_hidden_dim, n_qubits),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        q_out = self.quantum_layer(z)
        return self.decoder(q_out)


class AblationDiscriminator(nn.Module):
    def __init__(self, n_features: int, hidden_dim: int = 32):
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


def train_ablation_model(
    X_train: np.ndarray,
    X_holdout: np.ndarray,
    feature_names: list[str],
    cfg: dict[str, Any],
    epochs: int = 250,
    batch_size: int = 32,
    lr_g: float = 0.001,
    lr_d: float = 0.002,
    seed: int = RANDOM_STATE,
) -> dict[str, Any]:
    set_seed(seed)
    device = torch.device("cpu")

    n_qubits = cfg["n_qubits"]
    embedding = cfg["embedding"]
    entanglement = cfg["entanglement"]
    n_layers = cfg.get("n_layers", 2)
    decoder_dim = cfg.get("decoder_hidden_dim", 16)

    generator = AblationQuantumGenerator(
        n_qubits=n_qubits,
        n_layers=n_layers,
        embedding=embedding,
        entanglement=entanglement,
        decoder_hidden_dim=decoder_dim,
    )
    discriminator = AblationDiscriminator(n_features=n_qubits)

    opt_g = torch.optim.Adam(generator.parameters(), lr=lr_g, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=lr_d, betas=(0.5, 0.999))
    criterion = nn.BCELoss()

    train_tensor = torch.tensor(X_train, dtype=torch.float32)
    loader = DataLoader(TensorDataset(train_tensor), batch_size=batch_size, shuffle=True)

    t0 = time.time()
    for epoch in range(epochs):
        for (batch_real,) in loader:
            b_size = batch_real.size(0)

            # --- Train Discriminator ---
            opt_d.zero_grad()
            real_labels = torch.ones((b_size, 1), device=device) * 0.90
            fake_labels = torch.zeros((b_size, 1), device=device) + 0.10

            d_real = discriminator(batch_real)
            loss_d_real = criterion(d_real, real_labels)

            z = torch.rand((b_size, n_qubits), device=device)
            fake_data = generator(z).detach()
            d_fake = discriminator(fake_data)
            loss_d_fake = criterion(d_fake, fake_labels)

            loss_d = loss_d_real + loss_d_fake
            loss_d.backward()
            opt_d.step()

            # --- Train Generator ---
            opt_g.zero_grad()
            z = torch.rand((b_size, n_qubits), device=device)
            gen_data = generator(z)
            d_gen = discriminator(gen_data)
            loss_g = criterion(d_gen, torch.ones((b_size, 1), device=device))

            loss_g.backward()
            opt_g.step()

    runtime = time.time() - t0

    # Validation Evaluation vs Holdout
    generator.eval()
    with torch.no_grad():
        z_eval = torch.rand((len(X_holdout), n_qubits), device=device)
        gen_eval = generator(z_eval).numpy()

    # 1. Model-space metrics (across all n_qubits features)
    ks_all = []
    w_all = []
    for i in range(n_qubits):
        ks_all.append(float(stats.ks_2samp(X_holdout[:, i], gen_eval[:, i]).statistic))
        w_all.append(float(stats.wasserstein_distance(X_holdout[:, i], gen_eval[:, i])))

    mean_ks_all = float(np.mean(ks_all))
    mean_w_all = float(np.mean(w_all))
    mmd_all = compute_multiscale_rbf_mmd(X_holdout, gen_eval)

    corr_real_all = np.nan_to_num(np.corrcoef(X_holdout, rowvar=False))
    corr_gen_all = np.nan_to_num(np.corrcoef(gen_eval, rowvar=False))
    mean_corr_diff_all = float(np.mean(np.abs(corr_real_all - corr_gen_all)))

    std_ratios = gen_eval.std(axis=0) / (X_holdout.std(axis=0) + 1e-8)
    std_err_all = float(np.mean(np.abs(std_ratios - 1.0)))

    # 2. Canonical Core metrics (direct apples-to-apples comparison on top min(n_qubits, 8) features)
    n_eval = min(n_qubits, 8)
    core_holdout = X_holdout[:, :n_eval]
    core_gen = gen_eval[:, :n_eval]

    ks_core = [float(stats.ks_2samp(core_holdout[:, i], core_gen[:, i]).statistic) for i in range(n_eval)]
    w_core = [float(stats.wasserstein_distance(core_holdout[:, i], core_gen[:, i])) for i in range(n_eval)]
    mean_ks_core = float(np.mean(ks_core))
    mean_w_core = float(np.mean(w_core))
    mmd_core = compute_multiscale_rbf_mmd(core_holdout, core_gen)

    if n_eval > 1:
        corr_real_core = np.nan_to_num(np.corrcoef(core_holdout, rowvar=False))
        corr_gen_core = np.nan_to_num(np.corrcoef(core_gen, rowvar=False))
        mean_corr_diff_core = float(np.mean(np.abs(corr_real_core - corr_gen_core)))
    else:
        mean_corr_diff_core = 0.0

    composite_score = (
        1.0 * mean_ks_core
        + 0.5 * mmd_core
        + 0.5 * mean_corr_diff_core
        + 0.3 * mean_w_core
        + 0.2 * std_err_all
    )

    return {
        "exp_id": cfg["exp_id"],
        "name": cfg["name"],
        "n_qubits": n_qubits,
        "embedding": embedding,
        "entanglement": entanglement,
        "runtime_s": round(runtime, 2),
        "mean_ks_all": round(mean_ks_all, 4),
        "mean_wasserstein_all": round(mean_w_all, 4),
        "mmd_rbf_all": round(mmd_all, 4),
        "mean_corr_diff_all": round(mean_corr_diff_all, 4),
        "std_ratio_err": round(std_err_all, 4),
        "mean_ks_core8": round(mean_ks_core, 4),
        "mean_wasserstein_core8": round(mean_w_core, 4),
        "mmd_rbf_core8": round(mmd_core, 4),
        "mean_corr_diff_core8": round(mean_corr_diff_core, 4),
        "composite_score": round(composite_score, 4),
    }


def plot_ablation_results(results_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    colors = []
    for x in results_df["exp_id"]:
        if "baseline" in x:
            colors.append("#2b5c8f")
        elif "zz" in x:
            colors.append("#e67e22")
        elif "4q" in x or "6q" in x:
            colors.append("#16a085")
        elif "10q" in x or "12q" in x:
            colors.append("#27ae60")
        else:
            colors.append("#8e44ad")

    baseline_rows = results_df.loc[results_df["exp_id"] == "baseline_ring_8q"]
    has_baseline = not baseline_rows.empty
    if has_baseline:
        baseline_ks = baseline_rows["mean_ks_core8"].values[0]
        baseline_mmd = baseline_rows["mmd_rbf_core8"].values[0]
        baseline_corr = baseline_rows["mean_corr_diff_core8"].values[0]
        baseline_comp = baseline_rows["composite_score"].values[0]

    # 1. Mean KS (Core)
    ax = axes[0, 0]
    ax.barh(results_df["name"], results_df["mean_ks_core8"], color=colors, edgecolor="black", alpha=0.85)
    if has_baseline:
        ax.axvline(baseline_ks, color="red", linestyle="--", linewidth=1.5, label=f"Baseline ({baseline_ks:.4f})")
        ax.legend(loc="lower right")
    ax.set_title("Marginal Fidelity: Mean KS Statistic (Core) [Lower is Better]")
    ax.set_xlabel("Mean KS Statistic")
    ax.grid(axis="x", linestyle=":", alpha=0.6)

    # 2. MMD (Core)
    ax = axes[0, 1]
    ax.barh(results_df["name"], results_df["mmd_rbf_core8"], color=colors, edgecolor="black", alpha=0.85)
    if has_baseline:
        ax.axvline(baseline_mmd, color="red", linestyle="--", linewidth=1.5, label=f"Baseline ({baseline_mmd:.4f})")
        ax.legend(loc="lower right")
    ax.set_title("Joint Distribution Fidelity: Multiscale RBF MMD [Lower is Better]")
    ax.set_xlabel("MMD (RBF)")
    ax.grid(axis="x", linestyle=":", alpha=0.6)

    # 3. Correlation Difference
    ax = axes[1, 0]
    ax.barh(results_df["name"], results_df["mean_corr_diff_core8"], color=colors, edgecolor="black", alpha=0.85)
    if has_baseline:
        ax.axvline(baseline_corr, color="red", linestyle="--", linewidth=1.5, label=f"Baseline ({baseline_corr:.4f})")
        ax.legend(loc="lower right")
    ax.set_title("Covariance Preservation: Mean Correlation Error [Lower is Better]")
    ax.set_xlabel("Mean Absolute Correlation Difference")
    ax.grid(axis="x", linestyle=":", alpha=0.6)

    # 4. Composite Score
    ax = axes[1, 1]
    ax.barh(results_df["name"], results_df["composite_score"], color=colors, edgecolor="black", alpha=0.85)
    if has_baseline:
        ax.axvline(baseline_comp, color="red", linestyle="--", linewidth=1.5, label=f"Baseline ({baseline_comp:.4f})")
        ax.legend(loc="lower right")
    ax.set_title("Overall Composite Objective Score [Lower is Better]")
    ax.set_xlabel("Composite Score")
    ax.grid(axis="x", linestyle=":", alpha=0.6)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved comparison plot to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Quantum Architecture & Feature Scaling Ablation")
    parser.add_argument("--qubits", type=str, default="all", help="Comma-separated qubit counts to test, e.g. '4,6' or '4,6,8,10,12' or 'all'")
    parser.add_argument("--epochs", type=int, default=250, help="Training epochs per ablation model (default: 250)")
    parser.add_argument("--exp", type=str, default=None, help="Filter by experiment ID substring")
    args = parser.parse_args()

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Q-AUG ABLATION STUDY: QUANTUM ARCHITECTURE, FEATURE SCALING & ENTANGLEMENT")
    print("=" * 80)

    fraud_train_df = pd.read_csv(FRAUD_TRAIN_CSV)
    fraud_holdout_df = pd.read_csv(HOLDOUT_CSV)
    scaler = joblib.load(SCALER_PATH)

    with FEATURES_PATH.open("r") as f:
        cfg = json.load(f)
    all_features = cfg["all_features"]

    train_scaled = pd.DataFrame(scaler.transform(fraud_train_df[all_features]), columns=all_features)
    holdout_scaled = pd.DataFrame(scaler.transform(fraud_holdout_df[all_features]), columns=all_features)

    all_experiments = [
        # Feature Scaling Ablations (4Q and 6Q)
        {
            "exp_id": "ablation_scale_4q",
            "name": "Scale: 4 Qubits (Angle-Y, Ring CNOT)",
            "n_qubits": 4,
            "embedding": "angle_y",
            "entanglement": "ring",
        },
        {
            "exp_id": "ablation_scale_6q",
            "name": "Scale: 6 Qubits (Angle-Y, Ring CNOT)",
            "n_qubits": 6,
            "embedding": "angle_y",
            "entanglement": "ring",
        },
        # Baseline
        {
            "exp_id": "baseline_ring_8q",
            "name": "Baseline (8Q, Angle-Y, Ring CNOT)",
            "n_qubits": 8,
            "embedding": "angle_y",
            "entanglement": "ring",
        },
        # Entanglement Topology Ablations
        {
            "exp_id": "ablation_linear_8q",
            "name": "Topology: Linear CNOTs (8Q, Angle-Y)",
            "n_qubits": 8,
            "embedding": "angle_y",
            "entanglement": "linear",
        },
        {
            "exp_id": "ablation_full_8q",
            "name": "Topology: Full All-to-All (8Q, Angle-Y)",
            "n_qubits": 8,
            "embedding": "angle_y",
            "entanglement": "full",
        },
        # Feature Mapping Ablation
        {
            "exp_id": "ablation_zz_map_8q",
            "name": "Mapping: ZZ Feature Map (8Q, Ring CNOT)",
            "n_qubits": 8,
            "embedding": "zz_map",
            "entanglement": "ring",
        },
        # Feature Scaling Ablations (10Q and 12Q)
        {
            "exp_id": "ablation_more_10q",
            "name": "Scale: 10 Qubits (Angle-Y, Ring CNOT)",
            "n_qubits": 10,
            "embedding": "angle_y",
            "entanglement": "ring",
        },
        {
            "exp_id": "ablation_more_12q",
            "name": "Scale: 12 Qubits (Angle-Y, Ring CNOT)",
            "n_qubits": 12,
            "embedding": "angle_y",
            "entanglement": "ring",
        },
        # Synergistic Combinations
        {
            "exp_id": "combo_10q_zz_ring",
            "name": "Combo: 10 Qubits + ZZ Map + Ring",
            "n_qubits": 10,
            "embedding": "zz_map",
            "entanglement": "ring",
        },
        {
            "exp_id": "combo_12q_zz_ring",
            "name": "Combo: 12 Qubits + ZZ Map + Ring",
            "n_qubits": 12,
            "embedding": "zz_map",
            "entanglement": "ring",
        },
    ]

    # Filter experiments based on CLI args
    if args.qubits != "all":
        target_qubits = [int(q.strip()) for q in args.qubits.split(",") if q.strip()]
        experiments = [e for e in all_experiments if e["n_qubits"] in target_qubits]
    else:
        experiments = all_experiments

    if args.exp:
        experiments = [e for e in experiments if args.exp.lower() in e["exp_id"].lower() or args.exp.lower() in e["name"].lower()]

    if not experiments:
        print("[ERROR] No experiments matched your filter criteria.")
        return

    all_results = []

    for i, exp in enumerate(experiments, start=1):
        n_q = exp["n_qubits"]
        feats = RANKED_FEATURES_12[:n_q]

        X_tr = train_scaled[feats].to_numpy(dtype=np.float32)
        X_ho = holdout_scaled[feats].to_numpy(dtype=np.float32)

        print(f"\n[{i}/{len(experiments)}] Running {exp['name']} ({n_q} Qubits | {exp['embedding']} | {exp['entanglement']})...", flush=True)

        res = train_ablation_model(
            X_train=X_tr,
            X_holdout=X_ho,
            feature_names=feats,
            cfg=exp,
            epochs=args.epochs,
            batch_size=32,
            lr_g=0.001,
            lr_d=0.002,
            seed=RANDOM_STATE,
        )
        all_results.append(res)
        print(f"  -> Done in {res['runtime_s']}s | Core Mean KS: {res['mean_ks_core8']} | MMD: {res['mmd_rbf_core8']} | CorrDiff: {res['mean_corr_diff_core8']} | Composite: {res['composite_score']}", flush=True)

    results_df = pd.DataFrame(all_results)
    out_csv = TABLES_DIR / "ablation_architecture_results.csv"
    results_df.to_csv(out_csv, index=False)
    print(f"\nSaved ablation table to {out_csv}")

    out_fig = FIGURES_DIR / "ablation_architecture_comparison.png"
    plot_ablation_results(results_df, out_fig)

    print("\n" + "=" * 80)
    print("SUMMARY COMPARISON TABLE (Sorted by Composite Score - Lower is Better):")
    print("=" * 80)
    summary_cols = [
        "name", "n_qubits", "embedding", "entanglement", "runtime_s",
        "mean_ks_core8", "mmd_rbf_core8", "mean_corr_diff_core8", "composite_score"
    ]
    print(results_df[summary_cols].sort_values("composite_score").to_string(index=False))


if __name__ == "__main__":
    main()
