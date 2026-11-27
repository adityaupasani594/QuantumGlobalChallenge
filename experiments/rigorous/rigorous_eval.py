"""Leakage-controlled temporal and IID evaluation for Q-Aug.

This module intentionally does not import the existing experiment scripts:
their global scaler, feature selection, and fixed generator holdout are not
valid inside rolling-origin or repeated cross-validation folds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist, pdist
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, recall_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.preprocessing import MinMaxScaler
try:
    from imblearn.over_sampling import ADASYN, BorderlineSMOTE, SMOTE
except ImportError as exc:
    ADASYN = BorderlineSMOTE = SMOTE = None
    IMBLEARN_IMPORT_ERROR = str(exc)
else:
    IMBLEARN_IMPORT_ERROR = ""

try:
    from xgboost import XGBClassifier
except ImportError as exc:
    XGBClassifier = None
    XGBOOST_IMPORT_ERROR = str(exc)
else:
    XGBOOST_IMPORT_ERROR = ""

try:
    import torch
    import torch.nn as nn
except ImportError as exc:
    torch = None
    nn = None
    TORCH_IMPORT_ERROR = str(exc)
else:
    TORCH_IMPORT_ERROR = ""

if torch is not None:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

try:
    import pennylane as qml
except ImportError as exc:
    qml = None
    PENNYLANE_IMPORT_ERROR = str(exc)
else:
    PENNYLANE_IMPORT_ERROR = ""


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
RESULTS = OUT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"
FEATURE_COLS = [f"V{i}" for i in range(1, 29)] + ["Time", "Amount"]
LABEL_COL = "Class"
N_QUBITS = 8
SEEDS = [42, 101, 2024, 777, 999, 1234, 2025, 31415, 4242, 9001]
CONDITIONS = [
    "no_augmentation",
    "scale_pos_weight",
    "smote",
    "borderline_smote",
    "adasyn",
    "classical_gan",
    "product_vqc",
    "qaug_2layer",
    "qaug_4layer",
]
CONFIG = {
    "xgb": {"n_estimators": 150, "max_depth": 5, "learning_rate": 0.08, "subsample": 0.8, "colsample_bytree": 0.8, "eval_metric": "logloss", "n_jobs": 2},
    "n_synthetic_frauds": 1500,
    "augmentation_ratio": "fixed +1500 frauds, matching the existing SMOTE/Q-Aug augmentation pool",
    "generator_epochs": 250,
    "generator_batch_size": 32,
    "generator_lr": 0.001,
    "discriminator_lr": 0.002,
    "n_fidelity_samples": 300,
    "bootstrap_replicates": 10000,
    "fixed_precision": 0.90,
    "temporal_initial_fraction": 0.40,
    "temporal_folds": 5,
    "iid_splits": 5,
    "iid_repeats": 5,
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)


def git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unavailable"


def atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {path}. Pass --data /path/to/creditcard.csv.")
    frame = pd.read_csv(path)
    required = set(FEATURE_COLS + [LABEL_COL])
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    frame = frame[FEATURE_COLS + [LABEL_COL]].dropna().sort_values("Time").reset_index(drop=True)
    if frame[LABEL_COL].nunique() != 2:
        raise ValueError("Class must contain both labels")
    return frame


def make_temporal_folds(frame: pd.DataFrame) -> tuple[list[tuple[str, np.ndarray, np.ndarray]], dict[str, Any]]:
    fraud_positions = np.flatnonzero(frame[LABEL_COL].to_numpy() == 1)
    initial = max(1, int(math.floor(len(frame) * CONFIG["temporal_initial_fraction"])))
    initial = max(initial, int(fraud_positions[int(len(fraud_positions) * 0.35)] + 1))
    remaining_fraud = fraud_positions[fraud_positions >= initial]
    n_folds = min(CONFIG["temporal_folds"], max(1, len(remaining_fraud) // 30))
    chunks = np.array_split(remaining_fraud, n_folds)
    folds = []
    resized = False
    for number, chunk in enumerate(chunks, 1):
        if len(chunk) == 0:
            continue
        start = initial if number == 1 else int(chunks[number - 2][-1] + 1)
        end = int(chunk[-1] + 1) if number < len(chunks) else len(frame)
        test_idx = np.arange(start, end)
        train_idx = np.arange(0, start)
        if int(frame.iloc[test_idx][LABEL_COL].sum()) < 30:
            resized = True
        folds.append((f"temporal_{number}", train_idx, test_idx))
    note = {
        "initial_train_rows": int(initial),
        "test_fraud_counts": {name: int(frame.iloc[test][LABEL_COL].sum()) for name, _, test in folds},
        "resized_or_merged_due_to_lt30_frauds": resized or n_folds < CONFIG["temporal_folds"],
        "number_of_temporal_folds": n_folds,
        "construction": "initial chronological 40% origin; remaining fraud events partitioned into five chronological test blocks",
    }
    return folds, note


def make_iid_folds(frame: pd.DataFrame) -> list[tuple[str, np.ndarray, np.ndarray]]:
    splitter = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=20261102)
    folds = []
    for index, (train, test) in enumerate(splitter.split(frame[FEATURE_COLS], frame[LABEL_COL])):
        repeat = index // 5 + 1
        fold = index % 5 + 1
        folds.append((f"iid_repeat_{repeat}_fold_{fold}", train, test))
    return folds


def fit_fold_scaler_and_features(train: pd.DataFrame) -> tuple[MinMaxScaler, list[str], np.ndarray]:
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(train[FEATURE_COLS])
    scores = mutual_info_classif(scaled, train[LABEL_COL], discrete_features=False, random_state=20261102)
    ranked = [feature for feature, _ in sorted(zip(FEATURE_COLS, scores), key=lambda item: item[1], reverse=True)]
    selected = ranked[:N_QUBITS]
    return scaler, selected, np.clip(scaled, 0.0, 1.0)


ModuleBase = nn.Module if nn is not None else object


class Generator(ModuleBase):
    def __init__(self, layers: int, entangle: bool, hidden: int | None = None):
        super().__init__()
        self.layers = layers
        self.entangle = entangle
        if qml is None:
            raise ImportError(f"PennyLane is required for generator conditions: {PENNYLANE_IMPORT_ERROR}")
        dev = qml.device("default.qubit", wires=N_QUBITS)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(inputs, weights):
            qml.AngleEmbedding(inputs * torch.pi, wires=range(N_QUBITS), rotation="Y")
            for layer in range(layers):
                for wire in range(N_QUBITS):
                    qml.RY(weights[layer, wire, 0], wires=wire)
                    qml.RZ(weights[layer, wire, 1], wires=wire)
                if entangle:
                    for wire in range(N_QUBITS - 1):
                        qml.CNOT(wires=[wire, wire + 1])
                    qml.CNOT(wires=[N_QUBITS - 1, 0])
            return [qml.expval(qml.PauliZ(wire)) for wire in range(N_QUBITS)]

        self.quantum = qml.qnn.TorchLayer(circuit, {"weights": (layers, N_QUBITS, 2)})
        decoder_hidden = N_QUBITS if hidden is None else hidden
        self.decoder = nn.Sequential(nn.Linear(N_QUBITS, decoder_hidden), nn.Tanh(), nn.Linear(decoder_hidden, N_QUBITS), nn.Sigmoid())

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.quantum(z))


class ClassicalGenerator(ModuleBase):
    def __init__(self, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_QUBITS, hidden), nn.LeakyReLU(0.2), nn.Linear(hidden, N_QUBITS), nn.Sigmoid())

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class Discriminator(ModuleBase):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_QUBITS, 32), nn.LeakyReLU(0.2), nn.Dropout(0.1), nn.Linear(32, 16), nn.LeakyReLU(0.2), nn.Linear(16, 1), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def parameter_counts(layers: int) -> dict[str, int]:
    vqc = layers * N_QUBITS * 2 + 2 * (N_QUBITS * N_QUBITS + N_QUBITS)
    classical_hidden = min(range(1, 65), key=lambda hidden: abs((17 * hidden + N_QUBITS) - vqc))
    classical = 17 * classical_hidden + N_QUBITS
    return {"vqc_generator_parameters": vqc, "matched_mlp_hidden": classical_hidden, "matched_mlp_generator_parameters": classical}


def train_generator(real_core: np.ndarray, condition: str, seed: int, epochs: int) -> tuple[nn.Module, float, dict[str, int]]:
    if torch is None or nn is None:
        raise ImportError(f"PyTorch is required for generator conditions: {TORCH_IMPORT_ERROR}")
    seed_everything(seed)
    layers = 4 if condition == "qaug_4layer" else 2
    if condition == "classical_gan":
        counts = parameter_counts(2)
        model: nn.Module = ClassicalGenerator(counts["matched_mlp_hidden"])
    elif condition == "product_vqc":
        counts = parameter_counts(2)
        model = Generator(2, False)
    else:
        counts = parameter_counts(layers)
        model = Generator(layers, True)
    discriminator = Discriminator()
    opt_g = torch.optim.Adam(model.parameters(), lr=CONFIG["generator_lr"], betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=CONFIG["discriminator_lr"], betas=(0.5, 0.999))
    criterion = nn.BCELoss()
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.tensor(real_core, dtype=torch.float32)), batch_size=CONFIG["generator_batch_size"], shuffle=True)
    started = time.time()
    for _ in range(epochs):
        for (real_batch,) in loader:
            size = len(real_batch)
            real_label = torch.full((size, 1), 0.9)
            fake_label = torch.full((size, 1), 0.1)
            opt_d.zero_grad()
            real_loss = criterion(discriminator(real_batch), real_label)
            fake = model(torch.rand((size, N_QUBITS))).detach()
            fake_loss = criterion(discriminator(fake), fake_label)
            (real_loss + fake_loss).backward()
            opt_d.step()
            opt_g.zero_grad()
            generated = model(torch.rand((size, N_QUBITS)))
            criterion(discriminator(generated), torch.ones((size, 1))).backward()
            opt_g.step()
    return model.eval(), time.time() - started, counts


def generate_core(model: nn.Module, count: int, seed: int) -> np.ndarray:
    seed_everything(seed)
    with torch.no_grad():
        return model(torch.rand((count, N_QUBITS))).cpu().numpy()


def reassemble(core: np.ndarray, fraud_fit: pd.DataFrame, scaler: MinMaxScaler, selected: list[str], seed: int) -> np.ndarray:
    normalized = np.clip(scaler.transform(fraud_fit[FEATURE_COLS]), 0.0, 1.0)
    core_indices = [FEATURE_COLS.index(item) for item in selected]
    remaining_indices = [index for index in range(len(FEATURE_COLS)) if index not in core_indices]
    distances = cdist(core, normalized[:, core_indices])
    neighbors = np.argsort(distances, axis=1)[:, :5]
    nearest_distances = np.take_along_axis(distances, neighbors, axis=1)
    weights = 1.0 / (nearest_distances + 1e-5)
    weights /= weights.sum(axis=1, keepdims=True)
    rng = np.random.default_rng(seed)
    result = np.zeros((len(core), len(FEATURE_COLS)), dtype=np.float32)
    result[:, core_indices] = core
    for row in range(len(core)):
        values = normalized[neighbors[row]][:, remaining_indices]
        mean = (weights[row, :, None] * values).sum(axis=0)
        result[row, remaining_indices] = np.clip(mean + rng.normal(0.0, 0.02 * (values.std(axis=0) + 0.01)), 0.0, 1.0)
    return result


def mmd(real: np.ndarray, generated: np.ndarray) -> float:
    real = real[:300]
    generated = generated[:300]
    def kernel(a: np.ndarray, b: np.ndarray, gamma: float) -> np.ndarray:
        distances = cdist(a, b, metric="sqeuclidean")
        return np.exp(-gamma * distances)
    values = []
    for gamma in [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]:
        xx = kernel(real, real, gamma)
        yy = kernel(generated, generated, gamma)
        xy = kernel(real, generated, gamma)
        np.fill_diagonal(xx, 0.0)
        np.fill_diagonal(yy, 0.0)
        values.append(xx.sum() / (len(real) * (len(real) - 1)) + yy.sum() / (len(generated) * (len(generated) - 1)) - 2 * xy.mean())
    return float(np.sqrt(max(0.0, sum(values))))


def fidelity(real: np.ndarray, generated: np.ndarray, training_fraud: np.ndarray) -> dict[str, float]:
    ks = [stats.ks_2samp(real[:, col], generated[:, col]).statistic for col in range(real.shape[1])]
    corr_real = np.nan_to_num(np.corrcoef(real, rowvar=False))
    corr_generated = np.nan_to_num(np.corrcoef(generated, rowvar=False))
    nearest = cdist(generated[:300], training_fraud, metric="euclidean").min(axis=1)
    diversity = float(np.mean(pdist(generated[:300]))) if len(generated) > 1 else float("nan")
    return {"mmd": mmd(real, generated), "mean_ks": float(np.mean(ks)), "max_ks": float(np.max(ks)), "correlation_error": float(np.mean(np.abs(corr_real - corr_generated))), "nearest_training_fraud_distance": float(np.mean(nearest)), "pairwise_diversity": diversity}


def threshold_from_validation(y_true: np.ndarray, proba: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    valid = np.flatnonzero(precision[:-1] >= CONFIG["fixed_precision"])
    if len(valid):
        return float(thresholds[valid[np.argmax(recall[valid])]])
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    index = int(np.nanargmax(f1[:-1]))
    return float(thresholds[index])


def classifier_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, float]:
    labels = (proba >= threshold).astype(int)
    return {"auprc": float(average_precision_score(y_true, proba)), "auc_roc": float(roc_auc_score(y_true, proba)), "recall_at_fixed_precision": float(recall_score(y_true, labels, zero_division=0)), "f1": float(f1_score(y_true, labels, zero_division=0)), "threshold": threshold}


def oversample(condition: str, X: np.ndarray, y: np.ndarray, seed: int, n_synthetic: int) -> tuple[np.ndarray, np.ndarray, int]:
    target = int((y == 1).sum() + n_synthetic)
    if condition == "no_augmentation" or condition == "scale_pos_weight":
        return X, y, 0
    if SMOTE is None:
        raise ImportError(f"imbalanced-learn is required for oversampling conditions: {IMBLEARN_IMPORT_ERROR}")
    sampler_cls = {"smote": SMOTE, "borderline_smote": BorderlineSMOTE, "adasyn": ADASYN}[condition]
    sampler = sampler_cls(sampling_strategy={1: target}, random_state=seed)
    X_aug, y_aug = sampler.fit_resample(X, y)
    if int((y_aug == 1).sum()) < target:
        X_aug, y_aug = SMOTE(sampling_strategy={1: target}, random_state=seed + 1).fit_resample(X_aug, y_aug)
    if int((y_aug == 1).sum()) > target:
        original_minority = int((y == 1).sum())
        generated_indices = np.arange(len(X), len(X_aug))
        keep_generated = np.random.default_rng(seed + 2).choice(
            generated_indices,
            size=target - original_minority,
            replace=False,
        )
        keep_indices = np.concatenate([np.arange(len(X)), keep_generated])
        X_aug, y_aug = X_aug[keep_indices], y_aug[keep_indices]
    return X_aug, y_aug, int(len(X_aug) - len(X))


def run_one(frame: pd.DataFrame, train_idx: np.ndarray, test_idx: np.ndarray, protocol: str, fold: str, condition: str, seed: int, epochs: int) -> dict[str, Any]:
    started = time.time()
    seed_everything(seed)
    outer_train = frame.iloc[train_idx].reset_index(drop=True)
    test = frame.iloc[test_idx].reset_index(drop=True)
    fit, remainder = train_test_split(outer_train, test_size=0.20, stratify=outer_train[LABEL_COL], random_state=seed)
    fidelity_holdout, validation = train_test_split(remainder, test_size=0.50, stratify=remainder[LABEL_COL], random_state=seed)
    scaler, selected, fit_norm = fit_fold_scaler_and_features(fit)
    X_fit = scaler.transform(fit[FEATURE_COLS]).astype(np.float32)
    X_validation = scaler.transform(validation[FEATURE_COLS]).astype(np.float32)
    X_test = scaler.transform(test[FEATURE_COLS]).astype(np.float32)
    y_fit = fit[LABEL_COL].to_numpy(dtype=np.int32)
    y_validation = validation[LABEL_COL].to_numpy(dtype=np.int32)
    y_test = test[LABEL_COL].to_numpy(dtype=np.int32)
    n_synthetic = int(CONFIG["n_synthetic_frauds"])
    generator_runtime = 0.0
    counts: dict[str, int] = {}
    fidelity_values: dict[str, float] = {key: float("nan") for key in ["mmd", "mean_ks", "max_ks", "correlation_error", "nearest_training_fraud_distance", "pairwise_diversity"]}
    if condition in {"classical_gan", "product_vqc", "qaug_2layer", "qaug_4layer"}:
        fit_fraud = fit[fit[LABEL_COL] == 1]
        fit_fraud_norm = np.clip(scaler.transform(fit_fraud[FEATURE_COLS]), 0.0, 1.0)
        model, generator_runtime, counts = train_generator(fit_fraud_norm[:, [FEATURE_COLS.index(item) for item in selected]], condition, seed, epochs)
        generated_core = generate_core(model, n_synthetic, seed + 100000)
        generated_norm = reassemble(generated_core, fit_fraud, scaler, selected, seed + 200000)
        holdout_norm = np.clip(scaler.transform(fidelity_holdout[FEATURE_COLS]), 0.0, 1.0)
        fidelity_values = fidelity(holdout_norm, generated_norm, fit_fraud_norm)
        generated_original = scaler.inverse_transform(generated_norm)
        X_aug = np.vstack([X_fit, generated_original])
        y_aug = np.concatenate([y_fit, np.ones(len(generated_original), dtype=np.int32)])
        synthetic_count = len(generated_original)
    else:
        X_aug, y_aug, synthetic_count = oversample(condition, X_fit, y_fit, seed, n_synthetic)
    model_kwargs = dict(CONFIG["xgb"])
    if condition == "scale_pos_weight":
        model_kwargs["scale_pos_weight"] = float((y_fit == 0).sum() / max(1, (y_fit == 1).sum()))
    if XGBClassifier is None:
        raise ImportError(f"XGBoost is required for classifier evaluation: {XGBOOST_IMPORT_ERROR}")
    classifier = XGBClassifier(random_state=seed, **model_kwargs)
    classifier.fit(X_aug, y_aug)
    validation_proba = classifier.predict_proba(X_validation)[:, 1]
    test_proba = classifier.predict_proba(X_test)[:, 1]
    threshold = threshold_from_validation(y_validation, validation_proba)
    metrics = classifier_metrics(y_test, test_proba, threshold)
    result = {"protocol": protocol, "fold": fold, "seed": seed, "condition": condition, "status": "ok", "error": "", "generator_epochs": epochs, "train_rows": len(fit), "test_rows": len(test), "train_fraud": int(y_fit.sum()), "validation_fraud": int(y_validation.sum()), "test_fraud": int(y_test.sum()), "synthetic_count": synthetic_count, "generator_runtime_s": generator_runtime, "runtime_s": time.time() - started, "selected_features": json.dumps(selected), "vqc_generator_parameters": counts.get("vqc_generator_parameters", 0), "matched_mlp_hidden": counts.get("matched_mlp_hidden", 0), "matched_mlp_generator_parameters": counts.get("matched_mlp_generator_parameters", 0), **metrics, **fidelity_values}
    return result


def failed_result(protocol: str, fold: str, condition: str, seed: int, error: Exception) -> dict[str, Any]:
    return {"protocol": protocol, "fold": fold, "seed": seed, "condition": condition, "status": "failed", "error": f"{type(error).__name__}: {error}"}


def run_campaign(data_path: Path, pilot: bool) -> pd.DataFrame:
    frame = load_data(data_path)
    folds, temporal_note = make_temporal_folds(frame)
    iid_folds = make_iid_folds(frame)
    selected_seeds = SEEDS[:2] if pilot else SEEDS
    epochs = 10 if pilot else CONFIG["generator_epochs"]
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    (RESULTS / "config.json").write_text(json.dumps({**CONFIG, "pilot": pilot, "seeds": selected_seeds, "git_hash": git_hash(), "data_path": str(data_path), "temporal_note": temporal_note, "parameter_counts_2layer": parameter_counts(2), "parameter_counts_4layer": parameter_counts(4)}, indent=2), encoding="utf-8")
    (RESULTS / "fold_counts.json").write_text(json.dumps({"temporal": temporal_note, "iid": [{"fold": name, "train_fraud": int(frame.iloc[train][LABEL_COL].sum()), "test_fraud": int(frame.iloc[test][LABEL_COL].sum())} for name, train, test in iid_folds]}, indent=2), encoding="utf-8")
    checkpoint = RESULTS / "results_long.csv"
    existing = pd.read_csv(checkpoint) if checkpoint.exists() else pd.DataFrame()
    epoch_series = existing.get("generator_epochs", pd.Series(np.nan, index=existing.index)) if len(existing) else pd.Series(dtype=float)
    valid_existing = existing["status"].eq("ok") & epoch_series.eq(epochs) & (
        existing["condition"].isin(["no_augmentation", "scale_pos_weight"])
        | existing["synthetic_count"].eq(CONFIG["n_synthetic_frauds"])
    ) & (
        existing["condition"].ne("classical_gan")
        | existing["matched_mlp_generator_parameters"].eq(parameter_counts(2)["matched_mlp_generator_parameters"])
    ) if len(existing) else pd.Series(dtype=bool)
    completed = set(
        zip(
            existing.loc[valid_existing, "protocol"],
            existing.loc[valid_existing, "fold"],
            existing.loc[valid_existing, "condition"],
            existing.loc[valid_existing, "seed"],
        )
    ) if len(existing) else set()
    rows = existing.to_dict("records")
    for protocol, fold_list in [("temporal", folds), ("iid", iid_folds)]:
        for fold, train_idx, test_idx in fold_list:
            print(f"{protocol} {fold}: train fraud={int(frame.iloc[train_idx][LABEL_COL].sum())}, test fraud={int(frame.iloc[test_idx][LABEL_COL].sum())}", flush=True)
            for condition in CONDITIONS:
                for seed in selected_seeds:
                    key = (protocol, fold, condition, seed)
                    if key in completed:
                        continue
                    try:
                        row = run_one(frame, train_idx, test_idx, protocol, fold, condition, seed, epochs)
                    except Exception as error:
                        row = failed_result(protocol, fold, condition, seed, error)
                    rows.append(row)
                    atomic_write_csv(pd.DataFrame(rows), checkpoint)
                    print(json.dumps({"run": "|".join(map(str, key)), "status": row.get("status"), "auprc": row.get("auprc")}, default=str), flush=True)
    return pd.DataFrame(rows)


def format_p(value: float) -> str:
    return "p < 0.001" if value < 0.001 else f"p = {value:.3f}"


def paired_statistics(results: pd.DataFrame, left: str, right: str, protocol: str) -> dict[str, Any]:
    subset = results[(results.protocol == protocol) & (results.status == "ok") & results.condition.isin([left, right])]
    pivot = subset.pivot_table(index=["fold", "seed"], columns="condition", values="auprc", aggfunc="first").dropna()
    if left not in pivot or right not in pivot or len(pivot) == 0:
        return {"comparison": f"{left} vs {right}", "protocol": protocol, "n_pairs": 0, "ci_low": None, "ci_high": None, "p_wilcoxon": None, "effect_rank_biserial": None}
    differences = (pivot[left] - pivot[right]).to_numpy()
    rng = np.random.default_rng(20261102)
    boot = np.array([np.mean(rng.choice(differences, len(differences), replace=True)) for _ in range(CONFIG["bootstrap_replicates"])])
    if np.allclose(differences, 0):
        p_value = 1.0
    else:
        p_value = float(stats.wilcoxon(differences, alternative="two-sided", zero_method="wilcox").pvalue)
    nonzero = differences[differences != 0]
    effect = float((np.sum(nonzero > 0) - np.sum(nonzero < 0)) / len(nonzero)) if len(nonzero) else 0.0
    return {"comparison": f"{left} vs {right}", "protocol": protocol, "n_pairs": int(len(differences)), "mean_difference": float(np.mean(differences)), "ci_low": float(np.percentile(boot, 2.5)), "ci_high": float(np.percentile(boot, 97.5)), "p_wilcoxon": p_value, "effect_rank_biserial": effect}


def write_summary_and_report(results: pd.DataFrame, pilot: bool) -> None:
    ok = results[
        (results.status == "ok")
        & (
            results.condition.isin(["no_augmentation", "scale_pos_weight"])
            | results.synthetic_count.eq(CONFIG["n_synthetic_frauds"])
        )
        & (
            results.condition.ne("classical_gan")
            | results.matched_mlp_generator_parameters.eq(parameter_counts(2)["matched_mlp_generator_parameters"])
        )
    ].copy()
    summary = ok.groupby(["protocol", "fold", "condition"], as_index=False).agg(auprc=("auprc", "mean"), auc_roc=("auc_roc", "mean"), f1=("f1", "mean"), recall_at_fixed_precision=("recall_at_fixed_precision", "mean"), n_runs=("auprc", "size"))
    atomic_write_csv(summary, TABLES / "summary_by_fold.csv")
    comparisons = []
    for protocol in ["temporal", "iid"]:
        for qaug in ["qaug_2layer", "qaug_4layer"]:
            for baseline in ["smote", "classical_gan", "product_vqc"]:
                comparisons.append(paired_statistics(results, qaug, baseline, protocol))
    comparison_frame = pd.DataFrame(comparisons)
    if len(comparison_frame):
        for protocol in ["temporal", "iid"]:
            mask = comparison_frame.protocol == protocol
            p_values = comparison_frame.loc[mask, "p_wilcoxon"].fillna(1.0).to_numpy()
            order = np.argsort(p_values)
            adjusted = np.ones(len(p_values))
            for rank, index in enumerate(order, 1):
                adjusted[index] = min(1.0, p_values[index] * (len(p_values) - rank + 1))
            comparison_frame.loc[mask, "p_holm"] = adjusted
    atomic_write_csv(comparison_frame, TABLES / "paired_statistics.csv")
    temporal = comparison_frame[comparison_frame.protocol == "temporal"]
    verdicts = []
    for qaug in ["qaug_2layer", "qaug_4layer"]:
        relevant = temporal[(temporal.comparison.str.startswith(qaug + " vs "))]
        passes = {row.comparison.split(" vs ")[1]: bool(row.ci_low > 0 or row.ci_high < 0) for row in relevant.itertuples()}
        verdicts.append(f"- {qaug}: {'WIN' if all(passes.values()) and len(passes) == 3 else 'DO NOT CLAIM A WIN'}; CI-excluding-zero status: {passes}.")
    failures = results[results.status != "ok"]
    report = ["# Rigorous Q-Aug Evaluation", "", f"Pilot: `{pilot}`. Git hash: `{git_hash()}`.", "", "## Protocol", "", "All preprocessing, mutual-information feature selection, fraud generator training, manifold reassembly, oversampling, and validation threshold selection are performed inside each fold. The outer test fold is not used for fitting or threshold selection. AUPRC is primary.", "", "## Temporal fold fraud counts", "", (RESULTS / "fold_counts.json").read_text(encoding="utf-8"), "", "## Decision rule", "", "Q-Aug wins temporally only when all three paired bootstrap 95% CIs (against SMOTE, matched classical GAN, and product-state VQC) exclude zero. The result is:", *verdicts, "", "## Failures", "", f"Failed runs: `{len(failures)}`."]
    if len(failures):
        report.extend(["", failures.to_csv(index=False)])
    report.extend(["", "## Caveats", "", "The raw dataset path, commit hash, exact configuration, fold counts, long-form checkpoint, summary tables, and statistical comparisons are recorded under `experiments/rigorous/results/`. No failed run is removed from the long-form file. A negative or incomplete result is not interpreted as evidence of quantum advantage."])
    (OUT / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    if len(ok):
        plot_data = ok[ok.protocol == "temporal"]
        figure, axis = plt.subplots(figsize=(11, 6))
        for condition in CONDITIONS:
            values = plot_data[plot_data.condition == condition].groupby("fold")["auprc"].mean()
            if len(values):
                axis.plot(values.index, values.values, marker="o", label=condition)
        axis.set_ylabel("AUPRC")
        axis.set_xlabel("Temporal fold")
        axis.set_title("Per-fold temporal AUPRC")
        axis.legend(fontsize=8, ncol=2)
        axis.grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(FIGURES / "temporal_auprc_by_fold.png", dpi=180)
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true", help="Run two seeds and ten generator epochs per condition/fold")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    if args.analyze_only:
        results = pd.read_csv(RESULTS / "results_long.csv")
        write_summary_and_report(results, pilot=False)
    else:
        results = run_campaign(args.data, args.pilot)
        write_summary_and_report(results, args.pilot)


if __name__ == "__main__":
    main()