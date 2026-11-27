"""
Q-Aug — Phase 1: Quantum Generator & Feature Selection Optimization Search

Explores:
- Feature selection strategies: Mutual Information (6, 8, 10 features) vs ExtraTrees Importance
- Number of qubits: 6, 8, 10
- Circuit layers: 1, 2, 3
- Learning rates (G and D), Decoder dimensions (8, 16, 32), and Batch sizes
- Evaluated on training validation fidelity objective (Mean KS, MMD, Wasserstein, CorrDiff)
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
import numpy as np
# pyrefly: ignore [missing-import]
import pandas as pd
# pyrefly: ignore [missing-import]
import pennylane as qml
# pyrefly: ignore [missing-import]
from scipy import stats
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import mutual_info_classif
# pyrefly: ignore [missing-import]
import torch
# pyrefly: ignore [missing-import]
import torch.nn as nn
# pyrefly: ignore [missing-import]
from torch.utils.data import DataLoader, TensorDataset

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
PREPARED_DIR = DATA_DIR / "prepared"
MODEL_DIR = PROJECT_DIR / "models" / "qgan"
OPT_GEN_DIR = MODEL_DIR / "optimized_generators"
RESULTS_DIR = PROJECT_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"

FRAUD_TRAIN_CSV = PREPARED_DIR / "fraud_train.csv"
RANDOM_TRAIN_CSV = PREPARED_DIR / "random_split_train.csv"
SCALER_PATH = PREPARED_DIR / "minmax_scaler.joblib"
FEATURES_PATH = PREPARED_DIR / "selected_qubit_features.json"

RANDOM_STATE = 42


def set_seed(seed: int = RANDOM_STATE) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class FlexibleQuantumGenerator(nn.Module):
    def __init__(
        self,
        n_qubits: int = 8,
        n_layers: int = 2,
        decoder_hidden_dim: int = 16,
        diff_method: str = "backprop",
    ):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev, interface="torch", diff_method=diff_method)
        def circuit(inputs, weights):
            qml.AngleEmbedding(inputs * torch.pi, wires=range(n_qubits), rotation="Y")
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


def compute_multiscale_rbf_mmd(x_real: np.ndarray, x_gen: np.ndarray, gammas: list[float] | None = None) -> float:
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


def get_feature_subsets(
    train_df: pd.DataFrame,
    scaler: Any,
    all_features: list[str],
) -> dict[str, list[str]]:
    """Derives candidate feature sets strictly from training data."""
    X_scaled = scaler.transform(train_df[all_features])
    y = train_df["Class"].to_numpy()

    # 1. Mutual Information Ranking
    mi = mutual_info_classif(X_scaled, y, discrete_features=False, random_state=RANDOM_STATE)
    ranked_mi = [f for f, _ in sorted(zip(all_features, mi), key=lambda t: t[1], reverse=True)]

    # 2. ExtraTrees Importance Ranking
    et = ExtraTreesClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=2)
    et.fit(X_scaled, y)
    ranked_et = [f for f, _ in sorted(zip(all_features, et.feature_importances_), key=lambda t: t[1], reverse=True)]

    return {
        "mi_6": ranked_mi[:6],
        "mi_8": ranked_mi[:8],
        "mi_10": ranked_mi[:10],
        "et_8": ranked_et[:8],
    }


def train_and_eval_qgan(
    X_real: np.ndarray,
    n_qubits: int,
    n_layers: int,
    epochs: int,
    batch_size: int,
    lr_g: float,
    lr_d: float,
    decoder_hidden_dim: int,
    seed: int = RANDOM_STATE,
) -> tuple[FlexibleQuantumGenerator, dict[str, float], float]:
    set_seed(seed)
    device = torch.device("cpu")
    t0 = time.time()

    real_tensor = torch.tensor(X_real, dtype=torch.float32, device=device)
    loader = DataLoader(TensorDataset(real_tensor), batch_size=batch_size, shuffle=True, drop_last=False)

    generator = FlexibleQuantumGenerator(
        n_qubits=n_qubits,
        n_layers=n_layers,
        decoder_hidden_dim=decoder_hidden_dim,
    ).to(device)

    discriminator = Discriminator(n_features=n_qubits, hidden_dim=32).to(device)

    opt_g = torch.optim.Adam(generator.parameters(), lr=lr_g, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=lr_d, betas=(0.5, 0.999))
    criterion = nn.BCELoss()

    for epoch in range(1, epochs + 1):
        generator.train()
        discriminator.train()
        for (batch_real,) in loader:
            b_n = batch_real.shape[0]

            # 1. Discriminator
            opt_d.zero_grad()
            real_lbl = torch.ones((b_n, 1), device=device)
            fake_lbl = torch.zeros((b_n, 1), device=device)

            d_real_loss = criterion(discriminator(batch_real), real_lbl)
            z = torch.rand((b_n, n_qubits), device=device)
            with torch.no_grad():
                fake_batch = generator(z)
            d_fake_loss = criterion(discriminator(fake_batch), fake_lbl)
            d_loss = 0.5 * (d_real_loss + d_fake_loss)
            d_loss.backward()
            opt_d.step()

            # 2. Generator
            opt_g.zero_grad()
            z = torch.rand((b_n, n_qubits), device=device)
            gen_out = generator(z)
            g_loss = criterion(discriminator(gen_out), real_lbl)
            g_loss.backward()
            opt_g.step()

    runtime = time.time() - t0

    # Validation evaluation (sample 500 points)
    generator.eval()
    with torch.no_grad():
        z_val = torch.rand((500, n_qubits), device=device)
        gen_val = generator(z_val).numpy()

    ks_stats = []
    w_dists = []
    for i in range(n_qubits):
        ks_res = stats.ks_2samp(X_real[:, i], gen_val[:, i])
        ks_stats.append(float(ks_res.statistic))
        w_dists.append(float(stats.wasserstein_distance(X_real[:, i], gen_val[:, i])))

    mean_ks = float(np.mean(ks_stats))
    mean_w = float(np.mean(w_dists))
    mmd = compute_multiscale_rbf_mmd(X_real, gen_val)

    corr_r = np.nan_to_num(np.corrcoef(X_real, rowvar=False))
    corr_g = np.nan_to_num(np.corrcoef(gen_val, rowvar=False))
    mean_corr_diff = float(np.mean(np.abs(corr_r - corr_g)))

    std_ratios = gen_val.std(axis=0) / (X_real.std(axis=0) + 1e-8)
    std_err = float(np.mean(np.abs(std_ratios - 1.0)))

    # Composite validation score (lower is better)
    composite = 1.0 * mean_ks + 0.5 * mmd + 0.5 * mean_corr_diff + 0.3 * mean_w + 0.2 * std_err

    metrics = {
        "mean_ks": mean_ks,
        "mean_wasserstein": mean_w,
        "mmd_rbf": mmd,
        "mean_corr_diff": mean_corr_diff,
        "mean_std_ratio_err": std_err,
        "composite_score": composite,
    }
    return generator, metrics, runtime


def run_qgan_search():
    OPT_GEN_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("PHASE 1: QUANTUM GENERATOR & FEATURE SELECTION OPTIMIZATION")
    print("=" * 80)

    fraud_df = pd.read_csv(FRAUD_TRAIN_CSV)
    random_train_df = pd.read_csv(RANDOM_TRAIN_CSV)
    scaler = joblib.load(SCALER_PATH)

    with FEATURES_PATH.open("r") as f:
        feature_cfg = json.load(f)
    all_features = feature_cfg["all_features"]

    # Candidate feature subsets
    feature_subsets = get_feature_subsets(random_train_df, scaler, all_features)
    print("Candidate Feature Subsets derived from training data:")
    for name, feats in feature_subsets.items():
        print(f"  {name} ({len(feats)} features): {feats}")

    # Scaled fraud training data
    scaled_all = scaler.transform(fraud_df[all_features])
    scaled_df = pd.DataFrame(scaled_all, columns=all_features)

    # Search space configurations
    search_configs = [
        # 1. Baseline Run 002 architecture (8 qubits, 2 layers, lr 1e-3, 300 epochs)
        {"feat_set": "mi_8", "n_layers": 2, "epochs": 300, "batch_size": 32, "lr_g": 0.001, "lr_d": 0.002, "decoder_hidden_dim": 8},
        # 2. Higher capacity decoder (16 hidden)
        {"feat_set": "mi_8", "n_layers": 2, "epochs": 300, "batch_size": 32, "lr_g": 0.001, "lr_d": 0.002, "decoder_hidden_dim": 16},
        # 3. 3-layer VQC with 16 hidden decoder
        {"feat_set": "mi_8", "n_layers": 3, "epochs": 300, "batch_size": 32, "lr_g": 0.002, "lr_d": 0.002, "decoder_hidden_dim": 16},
        # 4. 6-Qubit compact representation
        {"feat_set": "mi_6", "n_layers": 2, "epochs": 300, "batch_size": 32, "lr_g": 0.002, "lr_d": 0.002, "decoder_hidden_dim": 12},
        {"feat_set": "mi_6", "n_layers": 3, "epochs": 300, "batch_size": 32, "lr_g": 0.002, "lr_d": 0.002, "decoder_hidden_dim": 16},
        # 5. ExtraTrees 8-feature representation
        {"feat_set": "et_8", "n_layers": 2, "epochs": 300, "batch_size": 32, "lr_g": 0.001, "lr_d": 0.002, "decoder_hidden_dim": 16},
        # 6. Optimized learning rate & batch size
        {"feat_set": "mi_8", "n_layers": 2, "epochs": 350, "batch_size": 32, "lr_g": 0.002, "lr_d": 0.002, "decoder_hidden_dim": 16},
        {"feat_set": "mi_8", "n_layers": 2, "epochs": 300, "batch_size": 16, "lr_g": 0.001, "lr_d": 0.002, "decoder_hidden_dim": 16},
    ]

    results = []
    best_composite = 999.0
    best_gen = None
    best_info = None

    for idx, cfg in enumerate(search_configs, 1):
        feats = feature_subsets[cfg["feat_set"]]
        n_qubits = len(feats)
        X_real = np.clip(scaled_df[feats].to_numpy(dtype=np.float32), 0.0, 1.0)

        print(f"\n[{idx}/{len(search_configs)}] Testing {cfg['feat_set']} ({n_qubits} Qubits) | Layers: {cfg['n_layers']} | DecDim: {cfg['decoder_hidden_dim']} | LR_G: {cfg['lr_g']} | BS: {cfg['batch_size']}")

        gen, metrics, runtime = train_and_eval_qgan(
            X_real=X_real,
            n_qubits=n_qubits,
            n_layers=cfg["n_layers"],
            epochs=cfg["epochs"],
            batch_size=cfg["batch_size"],
            lr_g=cfg["lr_g"],
            lr_d=cfg["lr_d"],
            decoder_hidden_dim=cfg["decoder_hidden_dim"],
            seed=RANDOM_STATE,
        )

        row = {
            "search_id": f"opt_run_{idx:02d}",
            "feature_subset": cfg["feat_set"],
            "n_qubits": n_qubits,
            "n_layers": cfg["n_layers"],
            "decoder_hidden_dim": cfg["decoder_hidden_dim"],
            "epochs": cfg["epochs"],
            "batch_size": cfg["batch_size"],
            "lr_g": cfg["lr_g"],
            "lr_d": cfg["lr_d"],
            "runtime_s": round(runtime, 2),
            **metrics,
        }
        results.append(row)
        print(f"  -> Done in {runtime:.1f}s | Mean KS: {metrics['mean_ks']:.4f} | MMD: {metrics['mmd_rbf']:.4f} | Wasserstein: {metrics['mean_wasserstein']:.4f} | CompScore: {metrics['composite_score']:.4f}")

        if metrics["composite_score"] < best_composite:
            best_composite = metrics["composite_score"]
            best_gen = gen
            best_info = {
                "search_id": f"opt_run_{idx:02d}",
                "feature_subset": cfg["feat_set"],
                "features": feats,
                "n_qubits": n_qubits,
                "n_layers": cfg["n_layers"],
                "decoder_hidden_dim": cfg["decoder_hidden_dim"],
                "epochs": cfg["epochs"],
                "batch_size": cfg["batch_size"],
                "lr_g": cfg["lr_g"],
                "lr_d": cfg["lr_d"],
                "metrics": metrics,
            }
            # Save checkpoint
            torch.save(gen.state_dict(), OPT_GEN_DIR / "best_optimized_generator.pt")

    results_df = pd.DataFrame(results).sort_values("composite_score").reset_index(drop=True)
    results_df.to_csv(TABLES_DIR / "qgan_search_results.csv", index=False)

    with (OPT_GEN_DIR / "best_generator_config.json").open("w") as f:
        json.dump(best_info, f, indent=2)

    print("\n" + "=" * 80)
    print("PHASE 1 SEARCH COMPLETE")
    print("=" * 80)
    print(f"Best Configuration: {best_info['search_id']} ({best_info['feature_subset']}, {best_info['n_qubits']} qubits, {best_info['n_layers']} layers, DecDim {best_info['decoder_hidden_dim']})")
    print(f"Validation Composite Score: {best_composite:.4f}")
    print(f"Results saved to: {TABLES_DIR / 'qgan_search_results.csv'}")

    return results_df, best_info


if __name__ == "__main__":
    run_qgan_search()
