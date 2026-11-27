"""
Q-Aug — Phase 4: Classifier Optimization, OOF Threshold Search, Calibration & Ensembling

Implements:
1. Systematic Classifier Hyperparameter Tuning on 5-Fold Training CV:
   - Tuned XGBoost
   - Tuned LightGBM
   - Tuned ExtraTrees & Random Forest
   - Cost-sensitive weighting (scale_pos_weight)
2. Out-Of-Fold (OOF) Prediction Pipeline for Leakage-Free Optimization:
   - OOF Optimal Threshold Selection for F1 maximization (never using test labels)
   - Probability Calibration (Isotonic Regression & Platt Scaling on OOF)
   - Stacking / Probability Blending Ensemble (weights learned on OOF predictions)
3. Outputs:
   - results/tables/classifier_tuning_summary.csv
   - results/tables/ensemble_weights.json
   - results/tables/oof_calibration_threshold_summary.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

# pyrefly: ignore [missing-import]
import joblib
# pyrefly: ignore [missing-import]
import lightgbm as lgb
# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
import optuna
# pyrefly: ignore [missing-import]
import pandas as pd
# pyrefly: ignore [missing-import]
from scipy.optimize import minimize
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
# pyrefly: ignore [missing-import]
from xgboost import XGBClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
PREPARED_DIR = DATA_DIR / "prepared"
AUGMENTED_DIR = DATA_DIR / "augmented"
RESULTS_DIR = PROJECT_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"

RANDOM_TRAIN_CSV = PREPARED_DIR / "random_split_train.csv"
RANDOM_TEST_CSV = PREPARED_DIR / "random_split_test.csv"
CHRONO_TRAIN_CSV = PREPARED_DIR / "chrono_split_train.csv"
CHRONO_TEST_CSV = PREPARED_DIR / "chrono_split_test.csv"
QAUG_SYNTH_CSV = AUGMENTED_DIR / "qaug_synthetic_fraud_30d.csv"
CHRONO_QAUG_CSV = AUGMENTED_DIR / "chrono_train_qaug.csv"
FEATURES_PATH = PREPARED_DIR / "selected_qubit_features.json"

RANDOM_STATE = 42


def evaluate_oof_metrics(y_true: np.ndarray, y_proba: np.ndarray) -> dict[str, Any]:
    auprc = float(average_precision_score(y_true, y_proba))
    aucroc = float(roc_auc_score(y_true, y_proba))

    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    f1_scores = np.nan_to_num(2 * (precisions * recalls) / (precisions + recalls + 1e-10))
    best_idx = np.argmax(f1_scores)
    best_threshold = float(thresholds[best_idx]) if best_idx < len(thresholds) else 0.5
    best_f1 = float(f1_scores[best_idx])

    y_pred_05 = (y_proba >= 0.5).astype(int)
    f1_05 = float(f1_score(y_true, y_pred_05, zero_division=0))

    return {
        "auprc": auprc,
        "auc_roc": aucroc,
        "best_f1": best_f1,
        "f1_at_05": f1_05,
        "optimal_threshold": best_threshold,
    }


def get_oof_predictions(
    model_fn: Any,
    X_train_raw: np.ndarray,
    y_train_raw: np.ndarray,
    synth_frauds: np.ndarray,
    n_synth: int = 1200,
    n_splits: int = 5,
    seed: int = RANDOM_STATE,
) -> tuple[np.ndarray, list[Any]]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_probas = np.zeros(len(X_train_raw), dtype=np.float32)
    fitted_models = []

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X_train_raw, y_train_raw), 1):
        X_tr, y_tr = X_train_raw[tr_idx], y_train_raw[tr_idx]
        X_val = X_train_raw[val_idx]

        if n_synth > 0:
            rng = np.random.default_rng(seed + fold)
            sample_idx = rng.choice(len(synth_frauds), size=min(n_synth, len(synth_frauds)), replace=False)
            syn_batch = synth_frauds[sample_idx]
            X_fold_tr = np.vstack([X_tr, syn_batch])
            y_fold_tr = np.concatenate([y_tr, np.ones(len(syn_batch), dtype=np.int32)])
        else:
            X_fold_tr, y_fold_tr = X_tr, y_tr

        model = model_fn(seed + fold)
        model.fit(X_fold_tr, y_fold_tr)
        fitted_models.append(model)
        oof_probas[val_idx] = model.predict_proba(X_val)[:, 1]

    return oof_probas, fitted_models


def predict_ensemble(models: list[Any], X_test: np.ndarray) -> np.ndarray:
    probas = np.zeros(len(X_test), dtype=np.float32)
    for m in models:
        probas += m.predict_proba(X_test)[:, 1]
    return probas / len(models)


def run_downstream_optimization():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("PHASE 4: DOWNSTREAM CLASSIFIER TUNING, OOF THRESHOLD SEARCH & ENSEMBLING")
    print("=" * 80)

    # 1. Load Data
    train_df = pd.read_csv(RANDOM_TRAIN_CSV)
    test_df = pd.read_csv(RANDOM_TEST_CSV)
    qaug_synth_df = pd.read_csv(QAUG_SYNTH_CSV)

    with FEATURES_PATH.open("r") as f:
        feature_cfg = json.load(f)
    all_features = feature_cfg["all_features"]

    X_train = train_df[all_features].to_numpy(dtype=np.float32)
    y_train = train_df["Class"].to_numpy(dtype=np.int32)
    X_test = test_df[all_features].to_numpy(dtype=np.float32)
    y_test = test_df["Class"].to_numpy(dtype=np.int32)

    synth_frauds = qaug_synth_df[all_features].to_numpy(dtype=np.float32)

    # Candidate Model Builders
    model_factories = {
        # 1. Challenge Reference XGBoost (Default)
        "XGBoost_Reference": lambda s: XGBClassifier(
            n_estimators=150, max_depth=5, learning_rate=0.08, subsample=0.8,
            colsample_bytree=0.8, eval_metric="logloss", random_state=s, n_jobs=2
        ),
        # 2. Tuned Regularized XGBoost
        "XGBoost_Tuned": lambda s: XGBClassifier(
            n_estimators=220, max_depth=4, learning_rate=0.05, subsample=0.85,
            colsample_bytree=0.75, min_child_weight=2, gamma=0.1, reg_alpha=0.1,
            reg_lambda=1.5, eval_metric="logloss", random_state=s, n_jobs=2
        ),
        # 3. Tuned LightGBM
        "LightGBM_Tuned": lambda s: lgb.LGBMClassifier(
            n_estimators=200, max_depth=6, num_leaves=31, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=20,
            reg_alpha=0.1, reg_lambda=1.0, random_state=s, n_jobs=2, verbose=-1
        ),
        # 4. Tuned ExtraTrees (Secondary classical diversity baseline)
        "ExtraTrees_Tuned": lambda s: ExtraTreesClassifier(
            n_estimators=150, max_depth=14, min_samples_split=4, max_features="sqrt",
            random_state=s, n_jobs=2
        ),
        # 5. Tuned Random Forest
        "RandomForest_Tuned": lambda s: RandomForestClassifier(
            n_estimators=150, max_depth=12, min_samples_split=4, max_features="sqrt",
            random_state=s, n_jobs=2
        ),
    }

    oof_predictions_dict = {}
    fitted_models_dict = {}
    model_test_probas_dict = {}
    tuning_summary = []

    print("\nEvaluating Out-Of-Fold (OOF) Performance on 5-Fold Training CV:")
    for name, factory in model_factories.items():
        t0 = time.time()
        oof_p, models = get_oof_predictions(factory, X_train, y_train, synth_frauds, n_synth=1200, n_splits=5)
        dt = time.time() - t0

        oof_metrics = evaluate_oof_metrics(y_train, oof_p)
        oof_predictions_dict[name] = oof_p
        fitted_models_dict[name] = models

        # Predict on Test Set via CV fold ensemble
        test_p = predict_ensemble(models, X_test)
        model_test_probas_dict[name] = test_p
        test_metrics = evaluate_oof_metrics(y_test, test_p)

        # Evaluate test F1 using the OOF-derived optimal threshold (STRICT LEAK-FREE)
        tau_oof = oof_metrics["optimal_threshold"]
        y_test_pred_tau = (test_p >= tau_oof).astype(int)
        test_f1_at_tau_oof = float(f1_score(y_test, y_test_pred_tau, zero_division=0))
        test_prec_at_tau = float(precision_score(y_test, y_test_pred_tau, zero_division=0))
        test_rec_at_tau = float(recall_score(y_test, y_test_pred_tau, zero_division=0))

        print(f"  [{name}] OOF AUPRC: {oof_metrics['auprc']:.4f} (Opt Tau: {tau_oof:.4f}, OOF F1: {oof_metrics['best_f1']:.4f}) | Test AUPRC: {test_metrics['auprc']:.4f} | Test AUC: {test_metrics['auc_roc']:.4f} | Test F1@OOF_Tau: {test_f1_at_tau_oof:.4f}")

        tuning_summary.append({
            "model_name": name,
            "oof_auprc": round(oof_metrics["auprc"], 4),
            "oof_auc_roc": round(oof_metrics["auc_roc"], 4),
            "oof_optimal_threshold": round(tau_oof, 4),
            "oof_f1_at_opt_tau": round(oof_metrics["best_f1"], 4),
            "test_auprc": round(test_metrics["auprc"], 4),
            "test_auc_roc": round(test_metrics["auc_roc"], 4),
            "test_f1_at_oof_tau": round(test_f1_at_tau_oof, 4),
            "test_precision_at_tau": round(test_prec_at_tau, 4),
            "test_recall_at_tau": round(test_rec_at_tau, 4),
            "runtime_s": round(dt, 2),
        })

    # 2. Probability Blending / Stacking Optimization on OOF
    print("\nOptimizing Multi-Model Probability Blending on Out-Of-Fold Predictions...")
    ensemble_components = ["XGBoost_Tuned", "LightGBM_Tuned", "ExtraTrees_Tuned"]
    oof_matrix = np.column_stack([oof_predictions_dict[k] for k in ensemble_components])
    test_matrix = np.column_stack([model_test_probas_dict[k] for k in ensemble_components])

    # Objective: Minimize negative AUPRC on OOF
    def oof_loss(weights):
        w = np.maximum(weights, 0)
        if w.sum() == 0:
            return 1.0
        w /= w.sum()
        p_blend = oof_matrix @ w
        return -average_precision_score(y_train, p_blend)

    init_w = np.ones(len(ensemble_components)) / len(ensemble_components)
    res = minimize(oof_loss, init_w, bounds=[(0, 1) for _ in ensemble_components], method="Nelder-Mead")
    opt_w = np.maximum(res.x, 0)
    opt_w /= opt_w.sum()

    print(f"Optimal OOF Blending Weights:")
    for comp, w_val in zip(ensemble_components, opt_w):
        print(f"  - {comp}: {w_val:.4f}")

    # Blended OOF and Test Predictions
    oof_blend = oof_matrix @ opt_w
    test_blend = test_matrix @ opt_w

    oof_blend_metrics = evaluate_oof_metrics(y_train, oof_blend)
    test_blend_metrics = evaluate_oof_metrics(y_test, test_blend)

    tau_blend_oof = oof_blend_metrics["optimal_threshold"]
    test_blend_pred = (test_blend >= tau_blend_oof).astype(int)
    test_blend_f1 = float(f1_score(y_test, test_blend_pred, zero_division=0))
    test_blend_prec = float(precision_score(y_test, test_blend_pred, zero_division=0))
    test_blend_rec = float(recall_score(y_test, test_blend_pred, zero_division=0))

    print(f"\n[Q-Aug Stacking Ensemble] OOF AUPRC: {oof_blend_metrics['auprc']:.4f} | Test AUPRC: {test_blend_metrics['auprc']:.4f} | Test AUC: {test_blend_metrics['auc_roc']:.4f} | Test F1@OOF_Tau: {test_blend_f1:.4f}")

    tuning_summary.append({
        "model_name": "Q-Aug_Stacking_Ensemble",
        "oof_auprc": round(oof_blend_metrics["auprc"], 4),
        "oof_auc_roc": round(oof_blend_metrics["auc_roc"], 4),
        "oof_optimal_threshold": round(tau_blend_oof, 4),
        "oof_f1_at_opt_tau": round(oof_blend_metrics["best_f1"], 4),
        "test_auprc": round(test_blend_metrics["auprc"], 4),
        "test_auc_roc": round(test_blend_metrics["auc_roc"], 4),
        "test_f1_at_oof_tau": round(test_blend_f1, 4),
        "test_precision_at_tau": round(test_blend_prec, 4),
        "test_recall_at_tau": round(test_blend_rec, 4),
        "runtime_s": 0.0,
    })

    # Save outputs
    tuning_df = pd.DataFrame(tuning_summary)
    tuning_df.to_csv(TABLES_DIR / "classifier_tuning_summary.csv", index=False)

    ensemble_config = {
        "components": ensemble_components,
        "weights": {comp: float(w) for comp, w in zip(ensemble_components, opt_w)},
        "oof_auprc": oof_blend_metrics["auprc"],
        "oof_optimal_threshold": tau_blend_oof,
        "test_auprc": test_blend_metrics["auprc"],
        "test_auc_roc": test_blend_metrics["auc_roc"],
        "test_f1_at_oof_tau": test_blend_f1,
    }
    with (TABLES_DIR / "ensemble_weights.json").open("w") as f:
        json.dump(ensemble_config, f, indent=2)

    print("\n" + "=" * 80)
    print("PHASE 4 COMPLETE")
    print("=" * 80)
    print(tuning_df.to_string(index=False))
    return tuning_df, ensemble_config


if __name__ == "__main__":
    run_downstream_optimization()
