"""
Q-Aug — Stage 2: Train the hybrid quantum-classical fraud generator.

Input:
    data/prepared/fraud_train.csv
    data/prepared/minmax_scaler.joblib
    data/prepared/selected_qubit_features.json

Output:
    models/qgan/
        generator.pt
        discriminator.pt
        config.json
        training_history.csv
        generated_preview.csv

Architecture:
    latent noise (8 dims)
        -> angle encoding on 8 qubits
        -> trainable single-qubit rotations
        -> ring CNOT entanglement
        -> Z expectation values
        -> classical linear decoder
        -> 8-dimensional synthetic fraud vector

The discriminator is intentionally classical, as specified in the
Q-Aug concept proposal.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

# pyrefly: ignore [missing-import]
import joblib
# pyrefly: ignore [missing-import]
import numpy as np
import pandas as pd
# pyrefly: ignore [missing-import]
import pennylane as qml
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
MODEL_DIR = PROJECT_DIR / "models" / "qgan"

FRAUD_TRAIN_CSV = PREPARED_DIR / "fraud_train.csv"
SCALER_PATH = PREPARED_DIR / "minmax_scaler.joblib"
FEATURES_PATH = PREPARED_DIR / "selected_qubit_features.json"

# Defaults

RANDOM_STATE = 42
N_QUBITS = 8
DEFAULT_N_LAYERS = 2
DEFAULT_EPOCHS = 300
DEFAULT_BATCH_SIZE = 32
DEFAULT_LR_G = 1e-3
DEFAULT_LR_D = 2e-3
PREVIEW_SAMPLES = 500

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

# Quantum generator

class QuantumGenerator(nn.Module):
    """
    Hybrid generator:
        8-dimensional latent noise
            -> angle-encoded quantum circuit
            -> 8 expectation values
            -> classical linear decoder
            -> sigmoid to [0, 1]

    The output is therefore in the same normalized [0, 1] space used
    by Stage 1.
    """

    def __init__(self, n_qubits: int = 8, n_layers: int = 2, diff_method: str = "backprop"):
        super().__init__()

        if n_qubits != 8:
            raise ValueError(
                "This implementation is configured for the selected "
                "8-feature Q-Aug design."
            )

        self.n_qubits = n_qubits
        self.n_layers = n_layers

        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev, interface="torch", diff_method=diff_method)
        def circuit(inputs, weights):
            # Latent noise is sampled in [0, 1].
            # Map it to [0, pi] for angle encoding.
            qml.AngleEmbedding(
                inputs * torch.pi,
                wires=range(n_qubits),
                rotation="Y",
            )

            # Hardware-efficient trainable layers.
            for layer in range(n_layers):
                for wire in range(n_qubits):
                    qml.RY(weights[layer, wire, 0], wires=wire)
                    qml.RZ(weights[layer, wire, 1], wires=wire)

                # Ring of CNOTs.
                for wire in range(n_qubits - 1):
                    qml.CNOT(wires=[wire, wire + 1])
                qml.CNOT(wires=[n_qubits - 1, 0])

            return [qml.expval(qml.PauliZ(w)) for w in range(n_qubits)]

        weight_shapes = {
            "weights": (n_layers, n_qubits, 2),
        }

        self.quantum_layer = qml.qnn.TorchLayer(
            circuit,
            weight_shapes,
        )

        self.decoder = nn.Sequential(
            nn.Linear(n_qubits, n_qubits),
            nn.Tanh(),
            nn.Linear(n_qubits, n_qubits),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        q_out = self.quantum_layer(z)
        return self.decoder(q_out)

# Classical discriminator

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

# Data

def load_training_data() -> tuple[np.ndarray, list[str]]:
    if not FRAUD_TRAIN_CSV.exists():
        raise FileNotFoundError(
            f"Missing {FRAUD_TRAIN_CSV}. Run 01_data_prep.py first."
        )

    if not SCALER_PATH.exists():
        raise FileNotFoundError(
            f"Missing {SCALER_PATH}. Run 01_data_prep.py first."
        )

    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Missing {FEATURES_PATH}. Run 01_data_prep.py first."
        )

    fraud_df = pd.read_csv(FRAUD_TRAIN_CSV)
    scaler = joblib.load(SCALER_PATH)

    with FEATURES_PATH.open("r") as f:
        feature_config = json.load(f)

    selected_features = feature_config["features"]

    # Stage 1's scaler was fit on all 30 features, so transform the
    # complete feature matrix first and then take the selected columns.
    all_features = feature_config["all_features"]

    missing = [c for c in all_features if c not in fraud_df.columns]
    if missing:
        raise ValueError(f"Missing expected feature columns: {missing}")

    scaled_all = scaler.transform(fraud_df[all_features])
    scaled_df = pd.DataFrame(scaled_all, columns=all_features)

    X = scaled_df[selected_features].to_numpy(dtype=np.float32)

    # Guard against accidental values outside the expected normalized range.
    X = np.clip(X, 0.0, 1.0)

    print(f"Loaded {len(X)} fraud training samples.")
    print(f"Selected quantum features ({len(selected_features)}):")
    print(f"  {selected_features}")

    return X, selected_features


# ---------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------

def train_qgan(
    X_real: np.ndarray,
    n_layers: int,
    epochs: int,
    batch_size: int,
    lr_g: float,
    lr_d: float,
    seed: int,
    diff_method: str = "backprop",
) -> tuple[QuantumGenerator, Discriminator, pd.DataFrame]:
    set_seed(seed)

    device = torch.device("cpu")

    real_tensor = torch.tensor(X_real, dtype=torch.float32, device=device)

    dataset = TensorDataset(real_tensor)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )

    generator = QuantumGenerator(
        n_qubits=N_QUBITS,
        n_layers=n_layers,
        diff_method=diff_method,
    ).to(device)

    discriminator = Discriminator(
        n_features=N_QUBITS,
    ).to(device)

    optimizer_g = torch.optim.Adam(
        generator.parameters(),
        lr=lr_g,
        betas=(0.5, 0.999),
    )

    optimizer_d = torch.optim.Adam(
        discriminator.parameters(),
        lr=lr_d,
        betas=(0.5, 0.999),
    )

    criterion = nn.BCELoss()

    history = []

    print("\nStarting Q-Aug qGAN training...")
    print(f"  Qubits:       {N_QUBITS}")
    print(f"  VQC layers:   {n_layers}")
    print(f"  Epochs:       {epochs}")
    print(f"  Batch size:   {batch_size}")
    print(f"  Generator LR: {lr_g}")
    print(f"  Discriminator LR: {lr_d}")
    print()

    for epoch in range(1, epochs + 1):
        generator.train()
        discriminator.train()

        epoch_g_loss = 0.0
        epoch_d_loss = 0.0
        batches = 0

        for (real_batch,) in loader:
            real_batch = real_batch.to(device)
            batch_n = real_batch.shape[0]

            # ---------------------------------------------------------
            # 1. Train discriminator
            # ---------------------------------------------------------
            optimizer_d.zero_grad()

            real_labels = torch.ones(
                (batch_n, 1),
                dtype=torch.float32,
                device=device,
            )
            fake_labels = torch.zeros(
                (batch_n, 1),
                dtype=torch.float32,
                device=device,
            )

            real_pred = discriminator(real_batch)
            d_real_loss = criterion(real_pred, real_labels)

            z = torch.rand(
                (batch_n, N_QUBITS),
                dtype=torch.float32,
                device=device,
            )

            with torch.no_grad():
                fake_batch = generator(z)

            fake_pred = discriminator(fake_batch)
            d_fake_loss = criterion(fake_pred, fake_labels)

            d_loss = 0.5 * (d_real_loss + d_fake_loss)
            d_loss.backward()
            optimizer_d.step()

            # ---------------------------------------------------------
            # 2. Train generator
            # ---------------------------------------------------------
            optimizer_g.zero_grad()

            z = torch.rand(
                (batch_n, N_QUBITS),
                dtype=torch.float32,
                device=device,
            )

            generated = generator(z)
            pred_for_g = discriminator(generated)

            # Generator tries to make discriminator classify synthetic
            # fraud as real.
            g_loss = criterion(pred_for_g, real_labels)

            g_loss.backward()
            optimizer_g.step()

            epoch_d_loss += float(d_loss.detach().cpu())
            epoch_g_loss += float(g_loss.detach().cpu())
            batches += 1

        mean_d = epoch_d_loss / batches
        mean_g = epoch_g_loss / batches

        history.append(
            {
                "epoch": epoch,
                "discriminator_loss": mean_d,
                "generator_loss": mean_g,
            }
        )

        if (
            epoch == 1
            or epoch % 10 == 0
            or epoch == epochs
        ):
            print(
                f"Epoch {epoch:4d}/{epochs} | "
                f"D loss: {mean_d:.5f} | "
                f"G loss: {mean_g:.5f}"
            )

    return generator, discriminator, pd.DataFrame(history)


# ---------------------------------------------------------------------
# Saving / preview generation
# ---------------------------------------------------------------------

def save_outputs(
    generator: QuantumGenerator,
    discriminator: Discriminator,
    history: pd.DataFrame,
    selected_features: list[str],
    n_layers: int,
    seed: int,
) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    torch.save(
        generator.state_dict(),
        MODEL_DIR / "generator.pt",
    )

    torch.save(
        discriminator.state_dict(),
        MODEL_DIR / "discriminator.pt",
    )

    history.to_csv(
        MODEL_DIR / "training_history.csv",
        index=False,
    )

    # Small preview so we can inspect whether the generator is producing
    # non-collapsed samples before moving to Stage 3.
    set_seed(seed)

    generator.eval()
    with torch.no_grad():
        z = torch.rand(
            (PREVIEW_SAMPLES, N_QUBITS),
            dtype=torch.float32,
        )
        preview = generator(z).cpu().numpy()

    preview_df = pd.DataFrame(
        preview,
        columns=selected_features,
    )
    preview_df.to_csv(
        MODEL_DIR / "generated_preview.csv",
        index=False,
    )

    config = {
        "random_state": seed,
        "n_qubits": N_QUBITS,
        "n_layers": n_layers,
        "latent_dim": N_QUBITS,
        "output_dim": N_QUBITS,
        "selected_features": selected_features,
        "output_range": [0.0, 1.0],
        "preview_samples": PREVIEW_SAMPLES,
        "note": (
            "Generator output is an 8-dimensional normalized feature "
            "representation. Stage 3 handles synthesis/reassembly "
            "before full 30-feature classifier experiments."
        ),
    }

    with (MODEL_DIR / "config.json").open("w") as f:
        json.dump(config, f, indent=2)

    print("\nSaved Stage 2 outputs to:")
    print(f"  {MODEL_DIR}")
    print("  - generator.pt")
    print("  - discriminator.pt")
    print("  - config.json")
    print("  - training_history.csv")
    print("  - generated_preview.csv")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the Q-Aug hybrid quantum-classical generator."
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help=f"Training epochs (default: {DEFAULT_EPOCHS})",
    )

    parser.add_argument(
        "--layers",
        type=int,
        default=DEFAULT_N_LAYERS,
        help=f"VQC layers (default: {DEFAULT_N_LAYERS})",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Batch size (default: {DEFAULT_BATCH_SIZE})",
    )

    parser.add_argument(
        "--lr-g",
        type=float,
        default=DEFAULT_LR_G,
        help=f"Generator learning rate (default: {DEFAULT_LR_G})",
    )

    parser.add_argument(
        "--lr-d",
        type=float,
        default=DEFAULT_LR_D,
        help=f"Discriminator learning rate (default: {DEFAULT_LR_D})",
    )

    parser.add_argument(
        "--diff-method",
        type=str,
        default="backprop",
        choices=["backprop", "parameter-shift"],
        help="Pennylane QNode differentiation method (default: backprop)",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_STATE,
        help=f"Random seed (default: {RANDOM_STATE})",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.layers < 1:
        raise ValueError("--layers must be >= 1")

    if args.epochs < 1:
        raise ValueError("--epochs must be >= 1")

    print("=" * 72)
    print("Q-Aug — Stage 2: Hybrid Quantum Generator Training")
    print("=" * 72)

    X_real, selected_features = load_training_data()

    generator, discriminator, history = train_qgan(
        X_real=X_real,
        n_layers=args.layers,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr_g=args.lr_g,
        lr_d=args.lr_d,
        seed=args.seed,
        diff_method=args.diff_method,
    )

    save_outputs(
        generator=generator,
        discriminator=discriminator,
        history=history,
        selected_features=selected_features,
        n_layers=args.layers,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()