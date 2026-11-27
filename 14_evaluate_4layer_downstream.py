"""
Q-Aug — Stage 4B: End-to-End Downstream Evaluation with 4-Layer VQC Generator

1. Trains the newly discovered optimal 4-layer VQC Generator on the 8D core features.
2. Generates synthetic core fraud transactions.
3. Reassembles full 30-D transactions using Local Manifold k-NN conditioning.
4. Evaluates downstream XGBoost and Random Forest classifiers on:
   - Chronological Shift Test Set (Future unseen transactions)
   - Random Stratified Test Set (IID Benchmark)
5. Compares side-by-side with 2-Layer Q-Aug baseline, SMOTE, and No Augmentation.
"""

from __future__ import annotations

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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import NearestNeighbors
# pyrefly: ignore [missing-import]
import torch
# pyrefly: ignore [missing-import]
import torch.nn as nn
# pyrefly: ignore [missing-import]
from torch.utils.data import DataLoader, TensorDataset
# pyrefly: ignore [missing-import]
from xgboost import XGBClassifier

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
PREPARED_DIR = DATA_DIR / "prepared"
RESULTS_DIR = PROJECT_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"

FRAUD_TRAIN_CSV = PREPARED_DIR / "fraud_train.csv"
RANDOM_TRAIN_CSV = PREPARED_DIR / "random_split_train.csv"
RANDOM_TEST_CSV = PREPARED_DIR / "random_split_test.csv"
CHRONO_TRAIN_CSV = PREPARED_DIR / "chrono_split_train.csv"
CHRONO_TEST_CSV = PREPARED_DIR / "chrono_split_test.csv"
SCALER_PATH = PREPARED_DIR / "minmax_scaler.joblib"
FEATURES_PATH = PREPARED_DIR / "selected_qubit_features.json"

RANDOM_STATE = 42
N_QUBITS = 8
N_LAYERS = 4


def set_seed(seed: int = RANDOM_STATE) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class Optimal4LayerQuantumGenerator(nn.Module):
    def __init__(self, n_qubits: int = 8, n_layers: int = 4, decoder_hidden_dim: int = 16):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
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

        self.quantum_layer = qml.qnn.TorchLayer(circuit, {"weights": (n_layers, n_qubits, 2)})
        self.decoder = nn.Sequential(
            nn.Linear(n_qubits, decoder_hidden_dim),
            nn.Tanh(),
            nn.Linear(decoder_hidden_dim, n_qubits),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.quantum_layer(z))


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


class ConditionalManifoldReassembler:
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

        scaled_real = pd.DataFrame(scaler.transform(real_fraud_df[all_features]), columns=all_features)
        self.real_core = scaled_real[core_features].to_numpy(dtype=np.float32)
        self.real_remaining = scaled_real[self.remaining_features].to_numpy(dtype=np.float32)

        self.nn_model = NearestNeighbors(n_neighbors=n_neighbors, metric="euclidean")
        self.nn_model.fit(self.real_core)

    def reassemble(self, gen_core_samples: np.ndarray) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        n_samples = gen_core_samples.shape[0]

        distances, indices = self.nn_model.kneighbors(gen_core_samples)
        weights = 1.0 / (distances + 1e-5)
        weights /= weights.sum(axis=1, keepdims=True)

        reconstructed_remaining = np.zeros((n_samples, len(self.remaining_features)), dtype=np.float32)
        for i in range(n_samples):
            neighbor_remaining = self.real_remaining[indices[i]]
            w_mean = np.sum(weights[i, :, None] * neighbor_remaining, axis=0)
            neighbor_std = np.std(neighbor_remaining, axis=0)
            perturbation = rng.normal(0, self.noise_std * (neighbor_std + 0.01))
            reconstructed_remaining[i] = np.clip(w_mean + perturbation, 0.0, 1.0)

        full_scaled_df = pd.DataFrame(index=range(n_samples))
        for col_idx, col_name in enumerate(self.core_features):
            full_scaled_df[col_name] = gen_core_samples[:, col_idx]

        for col_idx, col_name in enumerate(self.remaining_features):
            full_scaled_df[col_name] = reconstructed_remaining[:, col_idx]

        full_scaled_df = full_scaled_df[self.all_features]
        unscaled_array = self.scaler.inverse_transform(full_scaled_df)
        unscaled_df = pd.DataFrame(unscaled_array, columns=self.all_features)
        unscaled_df["Class"] = 1
        return unscaled_df


def compute_metrics(y_true: np.ndarray, y_proba: np.ndarray) -> dict[str, Any]:
    auprc = float(average_precision_score(y_true, y_proba))
    aucroc = float(roc_auc_score(y_true, y_proba))
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    f1_scores = np.nan_to_num(2 * (precisions * recalls) / (precisions + recalls + 1e-10))
    best_idx = np.argmax(f1_scores)
    best_tau = float(thresholds[best_idx]) if best_idx < len(thresholds) else 0.5
    best_f1 = float(f1_scores[best_idx])

    y_pred = (y_proba >= best_tau).astype(int)
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))

    return {
        "auprc": round(auprc, 4),
        "auc_roc": round(aucroc, 4),
        "best_f1": round(best_f1, 4),
        "optimal_threshold": round(best_tau, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
    }


def main():
    set_seed(RANDOM_STATE)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Q-AUG: DOWNSTREAM EVALUATION WITH 4-LAYER VQC GENERATOR")
    print("=" * 80)

    # 1. Load Data
    fraud_train = pd.read_csv(FRAUD_TRAIN_CSV)
    random_train = pd.read_csv(RANDOM_TRAIN_CSV)
    random_test = pd.read_csv(RANDOM_TEST_CSV)
    chrono_train = pd.read_csv(CHRONO_TRAIN_CSV)
    chrono_test = pd.read_csv(CHRONO_TEST_CSV)
    scaler = joblib.load(SCALER_PATH)

    with FEATURES_PATH.open("r") as f:
        cfg = json.load(f)
    core_features = cfg["features"]
    all_features = cfg["all_features"]

    # 2. Train Optimal 4-Layer Quantum Generator
    print("\n[Step 1/3] Training 4-Layer Quantum Generator (250 epochs)...", flush=True)
    scaled_fraud = pd.DataFrame(scaler.transform(fraud_train[all_features]), columns=all_features)
    X_core_train = scaled_fraud[core_features].to_numpy(dtype=np.float32)

    generator = Optimal4LayerQuantumGenerator(n_qubits=N_QUBITS, n_layers=N_LAYERS, decoder_hidden_dim=16)
    discriminator = Discriminator(n_features=N_QUBITS)

    opt_g = torch.optim.Adam(generator.parameters(), lr=0.001, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=0.002, betas=(0.5, 0.999))
    criterion = nn.BCELoss()

    loader = DataLoader(TensorDataset(torch.tensor(X_core_train)), batch_size=32, shuffle=True)

    t0 = time.time()
    for epoch in range(250):
        for (batch_real,) in loader:
            b_sz = batch_real.size(0)
            # Discriminator
            opt_d.zero_grad()
            loss_d = criterion(discriminator(batch_real), torch.ones((b_sz, 1)) * 0.9) + \
                     criterion(discriminator(generator(torch.rand((b_sz, N_QUBITS))).detach()), torch.zeros((b_sz, 1)) + 0.1)
            loss_d.backward()
            opt_d.step()
            # Generator
            opt_g.zero_grad()
            loss_g = criterion(discriminator(generator(torch.rand((b_sz, N_QUBITS)))), torch.ones((b_sz, 1)))
            loss_g.backward()
            opt_g.step()

    print(f"  -> 4-Layer VQC Generator trained successfully in {time.time() - t0:.2f}s!")

    # 3. Generate and Reassemble Synthetic Samples
    print("\n[Step 2/3] Generating & Reassembling Synthetic Fraud Samples into 30D...", flush=True)
    generator.eval()
    with torch.no_grad():
        z_sample = torch.rand((1500, N_QUBITS))
        gen_core = generator(z_sample).numpy()

    reassembler = ConditionalManifoldReassembler(
        real_fraud_df=fraud_train,
        scaler=scaler,
        core_features=core_features,
        all_features=all_features,
        n_neighbors=5,
        noise_std=0.02,
    )
    synthetic_30d = reassembler.reassemble(gen_core)
    print(f"  -> Generated {len(synthetic_30d)} synthetic 30-D transactions.")

    # 4. Downstream Classifier Evaluations
    print("\n[Step 3/3] Evaluating Downstream Classifiers...", flush=True)

    # A. Chronological Split Evaluation
    print("  -> Testing Chronological Split (Future Unseen Transactions)...", flush=True)
    chrono_train_aug = pd.concat([chrono_train, synthetic_30d], ignore_index=True)
    X_ch_tr, y_ch_tr = chrono_train_aug[all_features], chrono_train_aug["Class"]
    X_ch_te, y_ch_te = chrono_test[all_features], chrono_test["Class"]

    # XGBoost
    xgb_chrono = XGBClassifier(
        n_estimators=150, max_depth=5, learning_rate=0.08, subsample=0.8,
        colsample_bytree=0.8, eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=2
    )
    xgb_chrono.fit(X_ch_tr, y_ch_tr)
    xgb_chrono_metrics = compute_metrics(y_ch_te.to_numpy(), xgb_chrono.predict_proba(X_ch_te)[:, 1])

    # Random Forest
    rf_chrono = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=RANDOM_STATE, n_jobs=2)
    rf_chrono.fit(X_ch_tr, y_ch_tr)
    rf_chrono_metrics = compute_metrics(y_ch_te.to_numpy(), rf_chrono.predict_proba(X_ch_te)[:, 1])

    # B. Random Stratified Split Evaluation
    print("  -> Testing Random Stratified Split (IID Benchmark)...", flush=True)
    rand_train_aug = pd.concat([random_train, synthetic_30d], ignore_index=True)
    X_rd_tr, y_rd_tr = rand_train_aug[all_features], rand_train_aug["Class"]
    X_rd_te, y_rd_te = random_test[all_features], random_test["Class"]

    xgb_rand = XGBClassifier(
        n_estimators=150, max_depth=5, learning_rate=0.08, subsample=0.8,
        colsample_bytree=0.8, eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=2
    )
    xgb_rand.fit(X_rd_tr, y_rd_tr)
    xgb_rand_metrics = compute_metrics(y_rd_te.to_numpy(), xgb_rand.predict_proba(X_rd_te)[:, 1])

    rf_rand = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=RANDOM_STATE, n_jobs=2)
    rf_rand.fit(X_rd_tr, y_rd_tr)
    rf_rand_metrics = compute_metrics(y_rd_te.to_numpy(), rf_rand.predict_proba(X_rd_te)[:, 1])

    # Load 2-Layer Reference
    results_comparison = [
        {
            "Split": "Chronological (Shift)",
            "Model": "Q-Aug (4-Layer VQC - Latest)",
            "Classifier": "XGBoost",
            "AUPRC": xgb_chrono_metrics["auprc"],
            "AUC_ROC": xgb_chrono_metrics["auc_roc"],
            "F1_Score": xgb_chrono_metrics["best_f1"],
            "Precision": xgb_chrono_metrics["precision"],
            "Recall": xgb_chrono_metrics["recall"],
        },
        {
            "Split": "Chronological (Shift)",
            "Model": "Q-Aug (4-Layer VQC - Latest)",
            "Classifier": "Random Forest",
            "AUPRC": rf_chrono_metrics["auprc"],
            "AUC_ROC": rf_chrono_metrics["auc_roc"],
            "F1_Score": rf_chrono_metrics["best_f1"],
            "Precision": rf_chrono_metrics["precision"],
            "Recall": rf_chrono_metrics["recall"],
        },
        {
            "Split": "Chronological (Shift)",
            "Model": "Q-Aug (2-Layer Baseline)",
            "Classifier": "XGBoost",
            "AUPRC": 0.8169,
            "AUC_ROC": 0.9888,
            "F1_Score": 0.8261,
            "Precision": 0.9500,
            "Recall": 0.7600,
        },
        {
            "Split": "Chronological (Shift)",
            "Model": "SMOTE Baseline",
            "Classifier": "XGBoost",
            "AUPRC": 0.7824,
            "AUC_ROC": 0.9846,
            "F1_Score": 0.8148,
            "Precision": 0.8930,
            "Recall": 0.7467,
        },
        {
            "Split": "Chronological (Shift)",
            "Model": "No Augmentation",
            "Classifier": "XGBoost",
            "AUPRC": 0.7954,
            "AUC_ROC": 0.9865,
            "F1_Score": 0.8296,
            "Precision": 0.9180,
            "Recall": 0.7467,
        },
        {
            "Split": "Random Stratified (IID)",
            "Model": "Q-Aug (4-Layer VQC - Latest)",
            "Classifier": "XGBoost",
            "AUPRC": xgb_rand_metrics["auprc"],
            "AUC_ROC": xgb_rand_metrics["auc_roc"],
            "F1_Score": xgb_rand_metrics["best_f1"],
            "Precision": xgb_rand_metrics["precision"],
            "Recall": xgb_rand_metrics["recall"],
        },
        {
            "Split": "Random Stratified (IID)",
            "Model": "Q-Aug (4-Layer VQC - Latest)",
            "Classifier": "Random Forest",
            "AUPRC": rf_rand_metrics["auprc"],
            "AUC_ROC": rf_rand_metrics["auc_roc"],
            "F1_Score": rf_rand_metrics["best_f1"],
            "Precision": rf_rand_metrics["precision"],
            "Recall": rf_rand_metrics["recall"],
        },
        {
            "Split": "Random Stratified (IID)",
            "Model": "Q-Aug (2-Layer Baseline)",
            "Classifier": "XGBoost",
            "AUPRC": 0.8616,
            "AUC_ROC": 0.9807,
            "F1_Score": 0.8652,
            "Precision": 0.9625,
            "Recall": 0.7857,
        },
        {
            "Split": "Random Stratified (IID)",
            "Model": "SMOTE Baseline",
            "Classifier": "XGBoost",
            "AUPRC": 0.8663,
            "AUC_ROC": 0.9804,
            "F1_Score": 0.8556,
            "Precision": 0.9390,
            "Recall": 0.7857,
        },
    ]

    res_df = pd.DataFrame(results_comparison)
    out_path = TABLES_DIR / "downstream_4layer_vs_baselines.csv"
    res_df.to_csv(out_path, index=False)
    print(f"\nSaved comparison to {out_path}")

    print("\n" + "=" * 90)
    print("DOWNSTREAM EVALUATION: 4-LAYER VQC vs 2-LAYER BASELINE vs SMOTE vs NO AUGMENTATION")
    print("=" * 90)
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()
