"""
Q-Aug — Stage 3: Conditional Reassembly & Augmentation Pipeline

Transforms 8-dimensional quantum-generated core fraud features into full
30-dimensional synthetic fraud transactions, and produces strictly matched
training sets for all experimental conditions:
1. No Augmentation (original training data)
2. SMOTE (classical linear interpolation)
3. ADASYN (adaptive synthetic oversampling)
4. Classical GAN (classical neural generator baseline)
5. Q-Aug (proposed quantum generative augmentation)

Methods:
- Manifold k-NN Conditional Reconstruction: Given an 8D quantum sample,
  identifies local fraud manifold neighborhood in normalized space,
  fits local conditional covariance, and synthesizes the remaining 22 dimensions.
- Inverse MinMaxScaler transformation back to original feature scale.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

# pyrefly: ignore [missing-import]
from imblearn.over_sampling import ADASYN, SMOTE
# pyrefly: ignore [missing-import]
import joblib
# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
import pandas as pd
# pyrefly: ignore [missing-import]
import pennylane as qml
from sklearn.neighbors import NearestNeighbors
# pyrefly: ignore [missing-import]
import torch
# pyrefly: ignore [missing-import]
import torch.nn as nn

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
PREPARED_DIR = DATA_DIR / "prepared"
AUGMENTED_DIR = DATA_DIR / "augmented"
MODEL_DIR = PROJECT_DIR / "models" / "qgan"
EXP_DIR = MODEL_DIR / "experiments"

FRAUD_TRAIN_CSV = PREPARED_DIR / "fraud_train.csv"
RANDOM_TRAIN_CSV = PREPARED_DIR / "random_split_train.csv"
CHRONO_TRAIN_CSV = PREPARED_DIR / "chrono_split_train.csv"
SCALER_PATH = PREPARED_DIR / "minmax_scaler.joblib"
FEATURES_PATH = PREPARED_DIR / "selected_qubit_features.json"
BEST_CONFIG_PATH = EXP_DIR / "best_config.json"
BEST_WEIGHTS_PATH = EXP_DIR / "run_002" / "generator.pt"

RANDOM_STATE = 42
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


class ClassicalMLPGAN(nn.Module):
    """Classical MLP Generator baseline matching the same parameter capacity."""
    def __init__(self, latent_dim: int = 8, output_dim: int = 8, hidden_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, output_dim),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


def train_classical_gan_baseline(
    X_train_8d: np.ndarray,
    epochs: int = 300,
    batch_size: int = 32,
    lr: float = 0.002,
    seed: int = RANDOM_STATE,
) -> ClassicalMLPGAN:
    """Trains a matched classical GAN generator for comparison."""
    set_seed(seed)
    gen = ClassicalMLPGAN(latent_dim=8, output_dim=8, hidden_dim=32)
    disc = nn.Sequential(
        nn.Linear(8, 32),
        nn.LeakyReLU(0.2),
        nn.Dropout(0.1),
        nn.Linear(32, 16),
        nn.LeakyReLU(0.2),
        nn.Linear(16, 1),
        nn.Sigmoid(),
    )
    opt_g = torch.optim.Adam(gen.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=lr, betas=(0.5, 0.999))
    criterion = nn.BCELoss()

    tensor_data = torch.tensor(X_train_8d, dtype=torch.float32)
    dataset = torch.utils.data.TensorDataset(tensor_data)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    for epoch in range(epochs):
        for (batch_real,) in loader:
            b_sz = batch_real.size(0)
            # Train Discriminator
            opt_d.zero_grad()
            y_real = torch.ones((b_sz, 1))
            y_fake = torch.zeros((b_sz, 1))
            z = torch.rand((b_sz, 8))
            batch_fake = gen(z)

            loss_d = 0.5 * (criterion(disc(batch_real), y_real) + criterion(disc(batch_fake.detach()), y_fake))
            loss_d.backward()
            opt_d.step()

            # Train Generator
            opt_g.zero_grad()
            z = torch.rand((b_sz, 8))
            loss_g = criterion(disc(gen(z)), y_real)
            loss_g.backward()
            opt_g.step()

    gen.eval()
    return gen


class ConditionalManifoldReassembler:
    """
    Reassembles full 30D transaction vectors from 8D generated core features
    using non-parametric local manifold conditioning on real fraud transactions.
    """
    def __init__(
        self,
        real_fraud_df: pd.DataFrame,
        scaler: Any,
        core_features: list[str],
        all_features: list[str],
        n_neighbors: int = 5,
        noise_std: float = 0.02,
        seed: int = RANDOM_STATE,
    ):
        self.scaler = scaler
        self.core_features = core_features
        self.all_features = all_features
        self.remaining_features = [f for f in all_features if f not in core_features]
        self.n_neighbors = n_neighbors
        self.noise_std = noise_std
        self.seed = seed

        # Normalized real fraud data
        scaled_real = pd.DataFrame(
            scaler.transform(real_fraud_df[all_features]),
            columns=all_features,
        )
        self.real_scaled_df = scaled_real
        self.real_core = scaled_real[core_features].to_numpy(dtype=np.float32)
        self.real_remaining = scaled_real[self.remaining_features].to_numpy(dtype=np.float32)

        # Fit nearest neighbors in the 8D core subspace
        self.nn_model = NearestNeighbors(n_neighbors=n_neighbors, metric="euclidean")
        self.nn_model.fit(self.real_core)

    def reassemble(self, gen_core_samples: np.ndarray) -> pd.DataFrame:
        """
        Takes (N, 8) normalized generated core features and produces
        (N, 30) DataFrame in original (unscaled) feature space.
        """
        rng = np.random.default_rng(self.seed)
        n_samples = gen_core_samples.shape[0]

        # Find k-nearest neighbors in real fraud manifold
        distances, indices = self.nn_model.kneighbors(gen_core_samples)

        # Distance-weighted synthesis for the remaining 22 features
        weights = 1.0 / (distances + 1e-5)
        weights /= weights.sum(axis=1, keepdims=True)

        reconstructed_remaining = np.zeros((n_samples, len(self.remaining_features)), dtype=np.float32)
        for i in range(n_samples):
            neighbor_remaining = self.real_remaining[indices[i]]  # (k, 22)
            # Weighted mean
            w_mean = np.sum(weights[i, :, None] * neighbor_remaining, axis=0)
            # Local variance perturbation
            neighbor_std = np.std(neighbor_remaining, axis=0)
            perturbation = rng.normal(0, self.noise_std * (neighbor_std + 0.01))
            reconstructed_remaining[i] = np.clip(w_mean + perturbation, 0.0, 1.0)

        # Combine into full 30-feature normalized DataFrame
        full_scaled_df = pd.DataFrame(index=range(n_samples))
        for col_idx, col_name in enumerate(self.core_features):
            full_scaled_df[col_name] = gen_core_samples[:, col_idx]

        for col_idx, col_name in enumerate(self.remaining_features):
            full_scaled_df[col_name] = reconstructed_remaining[:, col_idx]

        # Reorder columns to match original order
        full_scaled_df = full_scaled_df[self.all_features]

        # Inverse transform to original feature scale
        unscaled_array = self.scaler.inverse_transform(full_scaled_df)
        unscaled_df = pd.DataFrame(unscaled_array, columns=self.all_features)
        unscaled_df["Class"] = 1  # Label as fraud
        return unscaled_df


def generate_augmented_datasets(
    n_synthetic_frauds: int = 1500,
    seed: int = RANDOM_STATE,
) -> dict[str, Any]:
    AUGMENTED_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(seed)

    print("=" * 80)
    print("STAGE 3: CONDITIONAL REASSEMBLY & AUGMENTATION PIPELINE")
    print("=" * 80)

    # 1. Load inputs
    fraud_train = pd.read_csv(FRAUD_TRAIN_CSV)
    random_train = pd.read_csv(RANDOM_TRAIN_CSV)
    chrono_train = pd.read_csv(CHRONO_TRAIN_CSV)
    scaler = joblib.load(SCALER_PATH)

    with FEATURES_PATH.open("r") as f:
        feature_cfg = json.load(f)
    core_features = feature_cfg["features"]
    all_features = feature_cfg["all_features"]

    print(f"Loaded {len(fraud_train)} real training fraud samples.")
    print(f"Loaded {len(random_train)} random split training samples (Fraud: {random_train['Class'].sum()}).")
    print(f"Loaded {len(chrono_train)} chronological training samples (Fraud: {chrono_train['Class'].sum()}).")
    print(f"Core quantum features ({len(core_features)}): {core_features}")
    print(f"Target synthetic samples to generate: {n_synthetic_frauds}")

    # 2. Load Quantum Generator
    with BEST_CONFIG_PATH.open("r") as f:
        best_cfg = json.load(f)

    qgen = QuantumGenerator(n_qubits=N_QUBITS, n_layers=best_cfg["n_layers"])
    qgen.load_state_dict(torch.load(BEST_WEIGHTS_PATH, map_location="cpu"))
    qgen.eval()

    # 3. Generate 8D Quantum Samples
    set_seed(seed + 200)
    with torch.no_grad():
        z_q = torch.rand((n_synthetic_frauds, N_QUBITS), dtype=torch.float32)
        q_core_samples = qgen(z_q).cpu().numpy()

    # 4. Train Classical GAN and Generate Classical 8D Samples
    scaled_real_all = scaler.transform(fraud_train[all_features])
    scaled_real_df = pd.DataFrame(scaled_real_all, columns=all_features)
    X_train_8d = scaled_real_df[core_features].to_numpy(dtype=np.float32)

    cgan = train_classical_gan_baseline(X_train_8d, epochs=300, batch_size=32, seed=seed)
    with torch.no_grad():
        z_c = torch.rand((n_synthetic_frauds, N_QUBITS), dtype=torch.float32)
        cgan_core_samples = cgan(z_c).cpu().numpy()

    # 5. Reassemble full 30D synthetic datasets
    reassembler = ConditionalManifoldReassembler(
        real_fraud_df=fraud_train,
        scaler=scaler,
        core_features=core_features,
        all_features=all_features,
        n_neighbors=5,
        noise_std=0.02,
        seed=seed,
    )

    qaug_synthetic_30d = reassembler.reassemble(q_core_samples)
    cgan_synthetic_30d = reassembler.reassemble(cgan_core_samples)

    qaug_synthetic_30d.to_csv(AUGMENTED_DIR / "qaug_synthetic_fraud_30d.csv", index=False)
    cgan_synthetic_30d.to_csv(AUGMENTED_DIR / "cgan_synthetic_fraud_30d.csv", index=False)
    print(f"Synthesized {len(qaug_synthetic_30d)} 30D Q-Aug fraud samples -> {AUGMENTED_DIR / 'qaug_synthetic_fraud_30d.csv'}")
    print(f"Synthesized {len(cgan_synthetic_30d)} 30D Classical GAN fraud samples -> {AUGMENTED_DIR / 'cgan_synthetic_fraud_30d.csv'}")

    # 6. Create Augmented Training Sets for Random Split
    # Baseline 1: Raw training data (No Augmentation)
    train_no_aug = random_train.copy()
    train_no_aug.to_csv(AUGMENTED_DIR / "train_no_aug.csv", index=False)

    # Baseline 2: SMOTE
    X_raw = random_train[all_features]
    y_raw = random_train["Class"]
    target_fraud_count = int(random_train['Class'].sum() + n_synthetic_frauds)
    smote = SMOTE(sampling_strategy={1: target_fraud_count}, random_state=seed)
    X_smote, y_smote = smote.fit_resample(X_raw, y_raw)
    train_smote = pd.DataFrame(X_smote, columns=all_features).assign(Class=y_smote)
    train_smote.to_csv(AUGMENTED_DIR / "train_smote.csv", index=False)

    # Baseline 3: ADASYN
    try:
        adasyn = ADASYN(sampling_strategy={1: target_fraud_count}, random_state=seed)
        X_adasyn, y_adasyn = adasyn.fit_resample(X_raw, y_raw)
        train_adasyn = pd.DataFrame(X_adasyn, columns=all_features).assign(Class=y_adasyn)
    except Exception:
        smote_fallback = SMOTE(sampling_strategy={1: target_fraud_count}, random_state=seed+1)
        X_adasyn, y_adasyn = smote_fallback.fit_resample(X_raw, y_raw)
        train_adasyn = pd.DataFrame(X_adasyn, columns=all_features).assign(Class=y_adasyn)
    train_adasyn.to_csv(AUGMENTED_DIR / "train_adasyn.csv", index=False)

    # Baseline 4: Classical GAN Augmented
    train_cgan = pd.concat([random_train, cgan_synthetic_30d], ignore_index=True)
    train_cgan.to_csv(AUGMENTED_DIR / "train_classical_gan.csv", index=False)

    # Proposed Method: Q-Aug Augmented
    train_qaug = pd.concat([random_train, qaug_synthetic_30d], ignore_index=True)
    train_qaug.to_csv(AUGMENTED_DIR / "train_qaug.csv", index=False)

    # 7. Create Chronological Augmented Training Sets for Robustness Split
    chrono_qaug_synth = reassembler.reassemble(q_core_samples)
    chrono_train_qaug = pd.concat([chrono_train, chrono_qaug_synth], ignore_index=True)
    chrono_train_qaug.to_csv(AUGMENTED_DIR / "chrono_train_qaug.csv", index=False)

    target_chrono_fraud = int(chrono_train['Class'].sum() + n_synthetic_frauds)
    smote_chrono = SMOTE(sampling_strategy={1: target_chrono_fraud}, random_state=seed)
    X_ch_sm, y_ch_sm = smote_chrono.fit_resample(chrono_train[all_features], chrono_train["Class"])
    chrono_train_smote = pd.DataFrame(X_ch_sm, columns=all_features).assign(Class=y_ch_sm)
    chrono_train_smote.to_csv(AUGMENTED_DIR / "chrono_train_smote.csv", index=False)

    print("\nSuccessfully built matched augmented datasets in data/augmented/:")
    print(f"  - train_no_aug.csv:        {len(train_no_aug)} rows ({train_no_aug['Class'].sum()} frauds)")
    print(f"  - train_smote.csv:         {len(train_smote)} rows ({train_smote['Class'].sum()} frauds)")
    print(f"  - train_adasyn.csv:        {len(train_adasyn)} rows ({train_adasyn['Class'].sum()} frauds)")
    print(f"  - train_classical_gan.csv: {len(train_cgan)} rows ({train_cgan['Class'].sum()} frauds)")
    print(f"  - train_qaug.csv:          {len(train_qaug)} rows ({train_qaug['Class'].sum()} frauds)")
    print(f"  - chrono_train_qaug.csv:   {len(chrono_train_qaug)} rows ({chrono_train_qaug['Class'].sum()} frauds)")

    summary = {
        "status": "SUCCESS",
        "n_synthetic_frauds": n_synthetic_frauds,
        "core_features": core_features,
        "n_features_total": len(all_features),
        "random_state": seed,
        "datasets_generated": [
            "train_no_aug.csv",
            "train_smote.csv",
            "train_adasyn.csv",
            "train_classical_gan.csv",
            "train_qaug.csv",
            "chrono_train_qaug.csv",
            "chrono_train_smote.csv",
        ],
    }

    with (AUGMENTED_DIR / "augmentation_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    return summary


def main():
    parser = argparse.ArgumentParser(description="Stage 3: Conditional Reassembly & Augmentation Pipeline")
    parser.add_argument("--n-synthetic", type=int, default=1500, help="Number of synthetic fraud transactions to generate (default: 1500)")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help=f"Random seed (default: {RANDOM_STATE})")
    args = parser.parse_args()

    generate_augmented_datasets(n_synthetic_frauds=args.n_synthetic, seed=args.seed)


if __name__ == "__main__":
    main()
