"""
Q-Aug — Stage 2: Systematic Hyperparameter Grid & Evaluation Framework for QGAN.

This script trains and evaluates multiple quantum generator configurations using ONLY
fraud_train.csv (fraud_fidelity_holdout.csv is strictly untouched).

Metrics computed:
- Per-feature KS statistic and KS p-value
- Mean KS statistic across 8 features
- Count / fraction of features passing KS at alpha=0.05
- Mean absolute difference in feature means
- Feature std ratios (Gen std / Real std) and mean std ratio error
- Mean & maximum absolute correlation difference
- Multiscale Gaussian RBF Maximum Mean Discrepancy (MMD)
- Composite fidelity score

Outputs:
- models/qgan/experiments/results.csv
- models/qgan/experiments/best_config.json
- models/qgan/experiments/run_<id>/ (checkpoints & generated previews)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import asdict, dataclass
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
# pyrefly: ignore [missing-import]
import torch
# pyrefly: ignore [missing-import]
import torch.nn as nn
# pyrefly: ignore [missing-import]
from torch.utils.data import DataLoader, TensorDataset

# Paths
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
PREPARED_DIR = DATA_DIR / "prepared"
EXP_DIR = PROJECT_DIR / "models" / "qgan" / "experiments"

FRAUD_TRAIN_CSV = PREPARED_DIR / "fraud_train.csv"
SCALER_PATH = PREPARED_DIR / "minmax_scaler.joblib"
FEATURES_PATH = PREPARED_DIR / "selected_qubit_features.json"

RANDOM_STATE = 42
N_QUBITS = 8
N_EVAL_SAMPLES = 500


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------

class QuantumGenerator(nn.Module):
    def __init__(
        self,
        n_qubits: int = 8,
        n_layers: int = 2,
        diff_method: str = "backprop",
        decoder_hidden_dim: int = 8,
    ):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev, interface="torch", diff_method=diff_method)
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

        if decoder_hidden_dim == n_qubits:
            self.decoder = nn.Sequential(
                nn.Linear(n_qubits, n_qubits),
                nn.Tanh(),
                nn.Linear(n_qubits, n_qubits),
                nn.Sigmoid(),
            )
        else:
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
    def __init__(self, n_features: int = 8):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(n_features, 32),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.10),
            nn.Linear(32, 16),
            nn.LeakyReLU(0.2),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


# ---------------------------------------------------------------------
# Data Loading (STRICT: only fraud_train.csv)
# ---------------------------------------------------------------------

def load_fraud_train_data() -> tuple[np.ndarray, list[str]]:
    if not FRAUD_TRAIN_CSV.exists():
        raise FileNotFoundError(f"Missing {FRAUD_TRAIN_CSV}. Run 01_data_prep.py first.")

    fraud_df = pd.read_csv(FRAUD_TRAIN_CSV)
    scaler = joblib.load(SCALER_PATH)

    with FEATURES_PATH.open("r") as f:
        feature_config = json.load(f)

    selected_features = feature_config["features"]
    all_features = feature_config["all_features"]

    scaled_all = scaler.transform(fraud_df[all_features])
    scaled_df = pd.DataFrame(scaled_all, columns=all_features)
    X = scaled_df[selected_features].to_numpy(dtype=np.float32)
    X = np.clip(X, 0.0, 1.0)
    return X, selected_features


# ---------------------------------------------------------------------
# Statistical Evaluation & MMD
# ---------------------------------------------------------------------

def compute_multiscale_rbf_mmd(
    x_real: np.ndarray,
    x_gen: np.ndarray,
    gammas: list[float] | None = None,
) -> float:
    """
    Computes unbiased Maximum Mean Discrepancy (MMD) with a multi-scale Gaussian RBF kernel.
    k(x, y) = sum_{gamma} exp(-gamma * ||x - y||^2)
    """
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


def evaluate_synthetic_fidelity(
    real_data: np.ndarray,
    gen_data: np.ndarray,
    features: list[str],
) -> dict[str, Any]:
    """
    Computes comprehensive statistical fidelity metrics against real training data.
    """
    n_features = len(features)
    ks_stats = []
    ks_pvals = []
    passed_ks_005 = 0

    real_means = real_data.mean(axis=0)
    gen_means = gen_data.mean(axis=0)
    mean_abs_mean_diff = float(np.mean(np.abs(real_means - gen_means)))

    real_stds = real_data.std(axis=0)
    gen_stds = gen_data.std(axis=0)
    std_ratios = gen_stds / (real_stds + 1e-8)
    mean_std_ratio = float(np.mean(std_ratios))
    mean_std_ratio_err = float(np.mean(np.abs(std_ratios - 1.0)))

    feature_metrics = {}
    for i, name in enumerate(features):
        r_col = real_data[:, i]
        g_col = gen_data[:, i]
        ks_res = stats.ks_2samp(r_col, g_col)
        stat = float(ks_res.statistic)
        pval = float(ks_res.pvalue)
        passed = pval >= 0.05
        if passed:
            passed_ks_005 += 1

        ks_stats.append(stat)
        ks_pvals.append(pval)

        feature_metrics[f"{name}_ks_stat"] = stat
        feature_metrics[f"{name}_ks_pval"] = pval
        feature_metrics[f"{name}_std_ratio"] = float(std_ratios[i])
        feature_metrics[f"{name}_mean_diff"] = float(abs(gen_means[i] - real_means[i]))

    mean_ks = float(np.mean(ks_stats))
    max_ks = float(np.max(ks_stats))
    prop_passed_ks = float(passed_ks_005 / n_features)

    # Correlation matrices
    corr_real = np.corrcoef(real_data, rowvar=False)
    corr_gen = np.corrcoef(gen_data, rowvar=False)
    corr_real = np.nan_to_num(corr_real, nan=0.0)
    corr_gen = np.nan_to_num(corr_gen, nan=0.0)

    corr_diff = np.abs(corr_real - corr_gen)
    mean_corr_diff = float(np.mean(corr_diff))
    max_corr_diff = float(np.max(corr_diff))

    # MMD
    mmd_val = compute_multiscale_rbf_mmd(real_data, gen_data)

    # Overall composite fidelity score (lower is better):
    composite_score = (
        1.0 * mean_ks
        + 0.5 * mmd_val
        + 0.5 * mean_corr_diff
        + 0.2 * mean_std_ratio_err
        - 0.1 * prop_passed_ks
    )

    metrics = {
        "mean_ks_stat": mean_ks,
        "max_ks_stat": max_ks,
        "n_passed_ks_005": passed_ks_005,
        "prop_passed_ks_005": prop_passed_ks,
        "mean_abs_mean_diff": mean_abs_mean_diff,
        "mean_std_ratio": mean_std_ratio,
        "mean_std_ratio_err": mean_std_ratio_err,
        "mean_corr_diff": mean_corr_diff,
        "max_corr_diff": max_corr_diff,
        "mmd_rbf": mmd_val,
        "composite_score": composite_score,
        **feature_metrics,
    }
    return metrics


# ---------------------------------------------------------------------
# Single Run Training
# ---------------------------------------------------------------------

def train_single_run(
    X_real: np.ndarray,
    n_layers: int,
    epochs: int,
    batch_size: int,
    lr_g: float,
    lr_d: float,
    decoder_hidden_dim: int,
    seed: int,
    diff_method: str = "backprop",
    verbose: bool = False,
) -> tuple[QuantumGenerator, Discriminator, pd.DataFrame, float]:
    set_seed(seed)
    device = torch.device("cpu")

    real_tensor = torch.tensor(X_real, dtype=torch.float32, device=device)
    dataset = TensorDataset(real_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    generator = QuantumGenerator(
        n_qubits=N_QUBITS,
        n_layers=n_layers,
        diff_method=diff_method,
        decoder_hidden_dim=decoder_hidden_dim,
    ).to(device)

    discriminator = Discriminator(n_features=N_QUBITS).to(device)

    optimizer_g = torch.optim.Adam(generator.parameters(), lr=lr_g, betas=(0.5, 0.999))
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=lr_d, betas=(0.5, 0.999))
    criterion = nn.BCELoss()

    history = []
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        generator.train()
        discriminator.train()
        epoch_d_loss = 0.0
        epoch_g_loss = 0.0
        batches = 0

        for (real_batch,) in loader:
            real_batch = real_batch.to(device)
            batch_n = real_batch.shape[0]

            # 1. Train Discriminator
            optimizer_d.zero_grad()
            real_labels = torch.ones((batch_n, 1), dtype=torch.float32, device=device)
            fake_labels = torch.zeros((batch_n, 1), dtype=torch.float32, device=device)

            real_pred = discriminator(real_batch)
            d_real_loss = criterion(real_pred, real_labels)

            z = torch.rand((batch_n, N_QUBITS), dtype=torch.float32, device=device)
            with torch.no_grad():
                fake_batch = generator(z)
            fake_pred = discriminator(fake_batch)
            d_fake_loss = criterion(fake_pred, fake_labels)

            d_loss = 0.5 * (d_real_loss + d_fake_loss)
            d_loss.backward()
            optimizer_d.step()

            # 2. Train Generator
            optimizer_g.zero_grad()
            z = torch.rand((batch_n, N_QUBITS), dtype=torch.float32, device=device)
            generated = generator(z)
            pred_for_g = discriminator(generated)
            g_loss = criterion(pred_for_g, real_labels)
            g_loss.backward()
            optimizer_g.step()

            epoch_d_loss += float(d_loss.detach().cpu())
            epoch_g_loss += float(g_loss.detach().cpu())
            batches += 1

        mean_d = epoch_d_loss / batches
        mean_g = epoch_g_loss / batches
        history.append({"epoch": epoch, "discriminator_loss": mean_d, "generator_loss": mean_g})

        if verbose and (epoch == 1 or epoch % 50 == 0 or epoch == epochs):
            print(f"  Epoch {epoch:4d}/{epochs} | D loss: {mean_d:.4f} | G loss: {mean_g:.4f}")

    runtime = time.time() - t_start
    return generator, discriminator, pd.DataFrame(history), runtime


# ---------------------------------------------------------------------
# Grid Search Runner
# ---------------------------------------------------------------------

def run_experiments(
    grid_configs: list[dict[str, Any]],
    selected_features: list[str],
    X_real: np.ndarray,
    out_dir: Path = EXP_DIR,
    eval_samples: int = N_EVAL_SAMPLES,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    all_results = []

    print(f"Total configurations to evaluate: {len(grid_configs)}")
    print("=" * 80)

    for idx, cfg in enumerate(grid_configs, 1):
        run_id = f"run_{idx:03d}"
        run_dir = out_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        print(
            f"[{idx}/{len(grid_configs)}] Starting {run_id} | "
            f"Layers: {cfg['n_layers']}, G_lr: {cfg['lr_g']}, D_lr: {cfg['lr_d']}, "
            f"Epochs: {cfg['epochs']}, DecDim: {cfg.get('decoder_hidden_dim', 8)}"
        )

        generator, discriminator, history, runtime = train_single_run(
            X_real=X_real,
            n_layers=cfg["n_layers"],
            epochs=cfg["epochs"],
            batch_size=cfg.get("batch_size", 32),
            lr_g=cfg["lr_g"],
            lr_d=cfg["lr_d"],
            decoder_hidden_dim=cfg.get("decoder_hidden_dim", 8),
            seed=seed,
            diff_method=cfg.get("diff_method", "backprop"),
            verbose=False,
        )

        # Generate evaluation samples with fixed seed
        set_seed(seed + 100)
        generator.eval()
        with torch.no_grad():
            z_eval = torch.rand((eval_samples, N_QUBITS), dtype=torch.float32)
            gen_samples = generator(z_eval).cpu().numpy()

        gen_df = pd.DataFrame(gen_samples, columns=selected_features)
        gen_df.to_csv(run_dir / "generated_preview.csv", index=False)
        history.to_csv(run_dir / "training_history.csv", index=False)
        torch.save(generator.state_dict(), run_dir / "generator.pt")
        torch.save(discriminator.state_dict(), run_dir / "discriminator.pt")

        # Compute all fidelity metrics
        metrics = evaluate_synthetic_fidelity(X_real, gen_samples, selected_features)

        # Loss summary
        final_d_loss = float(history["discriminator_loss"].iloc[-20:].mean())
        final_g_loss = float(history["generator_loss"].iloc[-20:].mean())

        row = {
            "run_id": run_id,
            "n_layers": cfg["n_layers"],
            "lr_g": cfg["lr_g"],
            "lr_d": cfg["lr_d"],
            "epochs": cfg["epochs"],
            "batch_size": cfg.get("batch_size", 32),
            "decoder_hidden_dim": cfg.get("decoder_hidden_dim", 8),
            "runtime_s": round(runtime, 2),
            "final_d_loss": round(final_d_loss, 4),
            "final_g_loss": round(final_g_loss, 4),
            **metrics,
        }
        all_results.append(row)

        print(
            f"  -> Finished in {runtime:.1f}s | Mean KS: {metrics['mean_ks_stat']:.4f} | "
            f"KS Passed: {metrics['n_passed_ks_005']}/8 | MMD: {metrics['mmd_rbf']:.4f} | "
            f"CorrDiff: {metrics['mean_corr_diff']:.4f} | CompScore: {metrics['composite_score']:.4f}"
        )

    results_df = pd.DataFrame(all_results)
    # Sort by composite fidelity score (lower is better) and mean_ks_stat
    results_df = results_df.sort_values(by=["composite_score", "mean_ks_stat"]).reset_index(drop=True)
    results_df.to_csv(out_dir / "results.csv", index=False)

    best_row = results_df.iloc[0].to_dict()
    best_config = {
        "best_run_id": best_row["run_id"],
        "n_layers": int(best_row["n_layers"]),
        "lr_g": float(best_row["lr_g"]),
        "lr_d": float(best_row["lr_d"]),
        "epochs": int(best_row["epochs"]),
        "batch_size": int(best_row["batch_size"]),
        "decoder_hidden_dim": int(best_row["decoder_hidden_dim"]),
        "selected_features": selected_features,
        "n_qubits": N_QUBITS,
        "mean_ks_stat": float(best_row["mean_ks_stat"]),
        "n_passed_ks_005": int(best_row["n_passed_ks_005"]),
        "mmd_rbf": float(best_row["mmd_rbf"]),
        "mean_corr_diff": float(best_row["mean_corr_diff"]),
        "max_corr_diff": float(best_row["max_corr_diff"]),
        "composite_score": float(best_row["composite_score"]),
        "runtime_s": float(best_row["runtime_s"]),
    }

    with (out_dir / "best_config.json").open("w") as f:
        json.dump(best_config, f, indent=2)

    print("\n" + "=" * 80)
    print("STAGE 2 HYPERPARAMETER SEARCH COMPLETE")
    print("=" * 80)
    print(f"Results saved to: {out_dir / 'results.csv'}")
    print(f"Best Config saved to: {out_dir / 'best_config.json'}")
    print(f"\nTop 5 Configurations by Composite Statistical Fidelity:")
    cols_to_show = [
        "run_id", "n_layers", "lr_g", "lr_d", "epochs", "decoder_hidden_dim",
        "mean_ks_stat", "n_passed_ks_005", "mmd_rbf", "mean_corr_diff", "composite_score"
    ]
    print(results_df[cols_to_show].head(5).to_string(index=False))

    return results_df


# ---------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------

def build_default_grid() -> list[dict[str, Any]]:
    """
    Constructs the systematic hyperparameter search grid.
    Explores:
    - VQC layers: 2, 3, 4
    - Generator LR: 1e-3, 2e-3, 5e-3
    - Discriminator LR: 1e-3, 2e-3
    - Epochs: 300, 400
    - Decoder capacity: 8, 16
    """
    grid = []
    # Primary grid: VQC layers x G lr x D lr @ 300 epochs
    for n_layers in [2, 3, 4]:
        for lr_g in [1e-3, 2e-3, 5e-3]:
            for lr_d in [1e-3, 2e-3]:
                grid.append({
                    "n_layers": n_layers,
                    "lr_g": lr_g,
                    "lr_d": lr_d,
                    "epochs": 300,
                    "batch_size": 32,
                    "decoder_hidden_dim": 8,
                })

    # Targeted explorations:
    # 1. Higher epoch counts (400) for promising learning rates
    for n_layers in [2, 3, 4]:
        for lr_g in [2e-3, 5e-3]:
            grid.append({
                "n_layers": n_layers,
                "lr_g": lr_g,
                "lr_d": 1e-3,
                "epochs": 400,
                "batch_size": 32,
                "decoder_hidden_dim": 8,
            })

    # 2. Decoder capacity exploration (decoder_hidden_dim = 16)
    for n_layers in [2, 3, 4]:
        for lr_g in [2e-3, 5e-3]:
            grid.append({
                "n_layers": n_layers,
                "lr_g": lr_g,
                "lr_d": 1e-3,
                "epochs": 300,
                "batch_size": 32,
                "decoder_hidden_dim": 16,
            })

    return grid


def main():
    parser = argparse.ArgumentParser(description="Run Stage 2 QGAN hyperparameter experiments.")
    parser.add_argument("--test-run", action="store_true", help="Run a quick 2-configuration smoke test.")
    args = parser.parse_args()

    X_real, selected_features = load_fraud_train_data()

    if args.test_run:
        print("Running quick test grid...")
        grid = [
            {"n_layers": 2, "lr_g": 2e-3, "lr_d": 2e-3, "epochs": 10, "batch_size": 32, "decoder_hidden_dim": 8},
            {"n_layers": 3, "lr_g": 5e-3, "lr_d": 1e-3, "epochs": 10, "batch_size": 32, "decoder_hidden_dim": 8},
        ]
    else:
        grid = build_default_grid()

    run_experiments(
        grid_configs=grid,
        selected_features=selected_features,
        X_real=X_real,
    )


if __name__ == "__main__":
    main()
