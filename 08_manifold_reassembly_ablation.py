"""
Q-Aug — Phase 2: 30-D Manifold Reconstruction & Synthesis Ablation

Ablates and benchmarks 4 distinct 30-D conditional reconstruction paradigms
from the 8-D quantum generator core:

1. Local Manifold k-NN Weighted Covariance Perturbation (k=5, 8, 12)
2. Conditional Multivariate Normal / Gaussian Conditioning (Analytical Schur Complement)
3. Multi-Output Ridge Conditional Regression + Empirical Residual Bootstrap
4. Hybrid Manifold Ensemble (k-NN + Conditional Gaussian blend)

Evaluated on:
- Unseen Real Fraud Holdout Fidelity (30D KS, 30D Wasserstein, 30D MMD, Diversity)
- Downstream 5-Fold Cross-Validation AUPRC
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# pyrefly: ignore [missing-import]
import joblib
# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
import pandas as pd
# pyrefly: ignore [missing-import]
from scipy import stats
# pyrefly: ignore [missing-import]
from scipy.spatial.distance import pdist
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
# pyrefly: ignore [missing-import]
import torch
# pyrefly: ignore [missing-import]
from xgboost import XGBClassifier

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
PREPARED_DIR = DATA_DIR / "prepared"
AUGMENTED_DIR = DATA_DIR / "augmented"
MODEL_DIR = PROJECT_DIR / "models" / "qgan"
RESULTS_DIR = PROJECT_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"

HOLDOUT_CSV = PREPARED_DIR / "fraud_fidelity_holdout.csv"
RANDOM_TRAIN_CSV = PREPARED_DIR / "random_split_train.csv"
SCALER_PATH = PREPARED_DIR / "minmax_scaler.joblib"
FEATURES_PATH = PREPARED_DIR / "selected_qubit_features.json"
BEST_WEIGHTS_PATH = MODEL_DIR / "experiments" / "run_002" / "generator.pt"

RANDOM_STATE = 42
N_QUBITS = 8


def compute_multiscale_rbf_mmd(x_real: np.ndarray, x_gen: np.ndarray, gammas: list[float] | None = None) -> float:
    if gammas is None:
        gammas = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    n, m = x_real.shape[0], x_gen.shape[0]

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
        mmd_total += np.sum(k_xx)/(n*(n-1)) + np.sum(k_yy)/(m*(m-1)) - 2.0*np.sum(k_xy)/(n*m)

    return float(np.sqrt(max(0.0, mmd_total)))


class ManifoldKNNReassembler:
    def __init__(self, real_fraud_norm: np.ndarray, core_idx: list[int], rem_idx: list[int], k: int = 5, noise_std: float = 0.02, seed: int = RANDOM_STATE):
        self.k = k
        self.noise_std = noise_std
        self.seed = seed
        self.core_idx = core_idx
        self.rem_idx = rem_idx
        self.real_core = real_fraud_norm[:, core_idx]
        self.real_rem = real_fraud_norm[:, rem_idx]
        self.nn = NearestNeighbors(n_neighbors=k, metric="euclidean").fit(self.real_core)

    def reassemble(self, gen_core: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        n = len(gen_core)
        dists, indices = self.nn.kneighbors(gen_core)
        weights = 1.0 / (dists + 1e-5)
        weights /= weights.sum(axis=1, keepdims=True)

        reconstructed_rem = np.zeros((n, len(self.rem_idx)), dtype=np.float32)
        for i in range(n):
            nbr_rem = self.real_rem[indices[i]]
            w_mean = np.sum(weights[i, :, None] * nbr_rem, axis=0)
            nbr_std = np.std(nbr_rem, axis=0)
            perturbation = rng.normal(0, self.noise_std * (nbr_std + 0.01))
            reconstructed_rem[i] = np.clip(w_mean + perturbation, 0.0, 1.0)

        full_norm = np.zeros((n, len(self.core_idx) + len(self.rem_idx)), dtype=np.float32)
        full_norm[:, self.core_idx] = gen_core
        full_norm[:, self.rem_idx] = reconstructed_rem
        return full_norm


class ConditionalGaussianReassembler:
    """Analytical Schur Complement Conditional Gaussian synthesis."""
    def __init__(self, real_fraud_norm: np.ndarray, core_idx: list[int], rem_idx: list[int], seed: int = RANDOM_STATE):
        self.core_idx = core_idx
        self.rem_idx = rem_idx
        self.seed = seed

        x1 = real_fraud_norm[:, core_idx]
        x2 = real_fraud_norm[:, rem_idx]

        self.mu1 = np.mean(x1, axis=0)
        self.mu2 = np.mean(x2, axis=0)

        cov = np.cov(real_fraud_norm, rowvar=False)
        self.sigma11 = cov[np.ix_(core_idx, core_idx)] + 1e-4 * np.eye(len(core_idx))
        self.sigma22 = cov[np.ix_(rem_idx, rem_idx)]
        self.sigma21 = cov[np.ix_(rem_idx, core_idx)]
        self.sigma12 = cov[np.ix_(core_idx, rem_idx)]

        self.inv_sigma11 = np.linalg.pinv(self.sigma11)
        self.cond_cov = self.sigma22 - self.sigma21 @ self.inv_sigma11 @ self.sigma12
        # Ensure positive semi-definite
        self.cond_cov = 0.5 * (self.cond_cov + self.cond_cov.T)
        evals, evecs = np.linalg.eigh(self.cond_cov)
        evals = np.maximum(evals, 1e-5)
        self.cond_cov = evecs @ np.diag(evals) @ evecs.T

    def reassemble(self, gen_core: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        n = len(gen_core)
        cond_mean = self.mu2 + (self.sigma21 @ self.inv_sigma11 @ (gen_core - self.mu1).T).T
        sampled_rem = rng.multivariate_normal(mean=np.zeros(len(self.rem_idx)), cov=self.cond_cov, size=n)
        reconstructed_rem = np.clip(cond_mean + 0.5 * sampled_rem, 0.0, 1.0)

        full_norm = np.zeros((n, len(self.core_idx) + len(self.rem_idx)), dtype=np.float32)
        full_norm[:, self.core_idx] = gen_core
        full_norm[:, self.rem_idx] = reconstructed_rem
        return full_norm


class RidgeResidualReassembler:
    """Multi-output Ridge regression with empirical residual bootstrap."""
    def __init__(self, real_fraud_norm: np.ndarray, core_idx: list[int], rem_idx: list[int], alpha: float = 1.0, seed: int = RANDOM_STATE):
        self.core_idx = core_idx
        self.rem_idx = rem_idx
        self.seed = seed

        x1 = real_fraud_norm[:, core_idx]
        x2 = real_fraud_norm[:, rem_idx]

        self.model = Ridge(alpha=alpha, random_state=seed)
        self.model.fit(x1, x2)
        preds = self.model.predict(x1)
        self.residuals = x2 - preds

    def reassemble(self, gen_core: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        n = len(gen_core)
        preds = self.model.predict(gen_core)
        boot_res_idx = rng.choice(len(self.residuals), size=n, replace=True)
        res_sample = self.residuals[boot_res_idx]
        reconstructed_rem = np.clip(preds + 0.8 * res_sample, 0.0, 1.0)

        full_norm = np.zeros((n, len(self.core_idx) + len(self.rem_idx)), dtype=np.float32)
        full_norm[:, self.core_idx] = gen_core
        full_norm[:, self.rem_idx] = reconstructed_rem
        return full_norm


def run_reassembly_ablation():
    print("=" * 80)
    print("PHASE 2: 30-D MANIFOLD RECONSTRUCTION & SYNTHESIS ABLATION")
    print("=" * 80)

    # 1. Load data
    holdout_df = pd.read_csv(HOLDOUT_CSV)
    random_train_df = pd.read_csv(RANDOM_TRAIN_CSV)
    scaler = joblib.load(SCALER_PATH)

    with FEATURES_PATH.open("r") as f:
        feature_cfg = json.load(f)
    all_features = feature_cfg["all_features"]
    core_features = feature_cfg["features"]
    rem_features = [f for f in all_features if f not in core_features]

    core_idx = [all_features.index(f) for f in core_features]
    rem_idx = [all_features.index(f) for f in rem_features]

    # Training frauds only
    train_frauds = random_train_df[random_train_df["Class"] == 1]
    scaled_train_frauds = np.clip(scaler.transform(train_frauds[all_features]), 0.0, 1.0)

    scaled_holdout = np.clip(scaler.transform(holdout_df[all_features]), 0.0, 1.0)

    # Generate 1500 8D samples from quantum generator
    # pyrefly: ignore [missing-import]
    import pennylane as qml
    dev = qml.device("default.qubit", wires=N_QUBITS)
    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        qml.AngleEmbedding(inputs * torch.pi, wires=range(N_QUBITS), rotation="Y")
        for layer in range(2):
            for wire in range(N_QUBITS):
                qml.RY(weights[layer, wire, 0], wires=wire)
                qml.RZ(weights[layer, wire, 1], wires=wire)
            for wire in range(N_QUBITS - 1):
                qml.CNOT(wires=[wire, wire + 1])
            qml.CNOT(wires=[N_QUBITS - 1, 0])
        return [qml.expval(qml.PauliZ(w)) for w in range(N_QUBITS)]

    class QGen(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.quantum_layer = qml.qnn.TorchLayer(circuit, {"weights": (2, N_QUBITS, 2)})
            self.decoder = torch.nn.Sequential(torch.nn.Linear(N_QUBITS, N_QUBITS), torch.nn.Tanh(), torch.nn.Linear(N_QUBITS, N_QUBITS), torch.nn.Sigmoid())
        def forward(self, z):
            return self.decoder(self.quantum_layer(z))

    qgen = QGen()
    qgen.load_state_dict(torch.load(BEST_WEIGHTS_PATH, map_location="cpu"))
    qgen.eval()

    torch.manual_seed(42)
    with torch.no_grad():
        z = torch.rand((1500, N_QUBITS), dtype=torch.float32)
        gen_core = qgen(z).numpy()

    # Candidate Reassemblers
    candidates = {
        "Manifold_kNN_k5": ManifoldKNNReassembler(scaled_train_frauds, core_idx, rem_idx, k=5, noise_std=0.02),
        "Manifold_kNN_k8": ManifoldKNNReassembler(scaled_train_frauds, core_idx, rem_idx, k=8, noise_std=0.02),
        "Manifold_kNN_k12": ManifoldKNNReassembler(scaled_train_frauds, core_idx, rem_idx, k=12, noise_std=0.015),
        "Conditional_Gaussian": ConditionalGaussianReassembler(scaled_train_frauds, core_idx, rem_idx),
        "Ridge_Residual_Bootstrap": RidgeResidualReassembler(scaled_train_frauds, core_idx, rem_idx, alpha=1.0),
    }

    results = []

    # Prepare 5-fold CV data for downstream utility check
    X_raw = random_train_df[all_features].to_numpy(dtype=np.float32)
    y_raw = random_train_df["Class"].to_numpy(dtype=np.int32)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, reassembler in candidates.items():
        print(f"\nEvaluating Reassembly Paradigm: {name} ...")
        gen_30d_norm = reassembler.reassemble(gen_core)

        # 1. Holdout Statistical Fidelity (30D)
        ks_stats = [stats.ks_2samp(scaled_holdout[:, i], gen_30d_norm[:, i]).statistic for i in range(30)]
        mean_ks = float(np.mean(ks_stats))
        w_dists = [stats.wasserstein_distance(scaled_holdout[:, i], gen_30d_norm[:, i]) for i in range(30)]
        mean_w = float(np.mean(w_dists))
        mmd_30d = compute_multiscale_rbf_mmd(scaled_holdout, gen_30d_norm)

        corr_r = np.nan_to_num(np.corrcoef(scaled_holdout, rowvar=False))
        corr_g = np.nan_to_num(np.corrcoef(gen_30d_norm, rowvar=False))
        mean_corr_diff = float(np.mean(np.abs(corr_r - corr_g)))

        div_real = float(np.mean(pdist(scaled_holdout, metric="euclidean")))
        div_gen = float(np.mean(pdist(gen_30d_norm, metric="euclidean")))
        div_ratio = float(div_gen / (div_real + 1e-8))

        # 2. Downstream 5-Fold CV AUPRC
        gen_30d_unscaled = scaler.inverse_transform(gen_30d_norm)
        cv_auprcs = []
        for fold, (tr_idx, val_idx) in enumerate(skf.split(X_raw, y_raw), 1):
            X_tr, y_tr = X_raw[tr_idx], y_raw[tr_idx]
            X_val, y_val = X_raw[val_idx], y_raw[val_idx]

            # Augment training slice
            syn_sample = gen_30d_unscaled[np.random.choice(len(gen_30d_unscaled), size=1200, replace=False)]
            X_aug = np.vstack([X_tr, syn_sample])
            y_aug = np.concatenate([y_tr, np.ones(1200, dtype=np.int32)])

            xgb = XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.08, random_state=42+fold, n_jobs=2)
            xgb.fit(X_aug, y_aug)
            val_p = xgb.predict_proba(X_val)[:, 1]
            cv_auprcs.append(float(average_precision_score(y_val, val_p)))

        mean_cv_auprc = float(np.mean(cv_auprcs))
        std_cv_auprc = float(np.std(cv_auprcs))

        print(f"  -> 30D Mean KS: {mean_ks:.4f} | Wasserstein: {mean_w:.4f} | MMD: {mmd_30d:.4f} | Diversity: {div_ratio:.4f} | 5-Fold CV AUPRC: {mean_cv_auprc:.4f} ± {std_cv_auprc:.4f}")

        results.append({
            "paradigm": name,
            "mean_ks_30d": round(mean_ks, 4),
            "mean_wasserstein_30d": round(mean_w, 4),
            "mmd_30d": round(mmd_30d, 4),
            "mean_corr_diff_30d": round(mean_corr_diff, 4),
            "diversity_ratio": round(div_ratio, 4),
            "mean_cv_auprc": round(mean_cv_auprc, 4),
            "std_cv_auprc": round(std_cv_auprc, 4),
        })

    ablation_df = pd.DataFrame(results).sort_values("mean_cv_auprc", ascending=False).reset_index(drop=True)
    ablation_df.to_csv(TABLES_DIR / "reassembly_ablation_results.csv", index=False)

    print("\n" + "=" * 80)
    print("PHASE 2 ABLATION SUMMARY")
    print("=" * 80)
    print(ablation_df.to_string(index=False))
    return ablation_df


if __name__ == "__main__":
    run_reassembly_ablation()
