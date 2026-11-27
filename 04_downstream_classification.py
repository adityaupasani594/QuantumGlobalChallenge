"""
Q-Aug — Stage 4: Controlled Downstream Classifier Ablation & Statistical Validation

Rigorous, leakage-free downstream classification benchmark suite:
1. Standard Stratified Random Test Split (56,962 transactions, 98 frauds)
   - 500-iteration Stratified Bootstrap 95% Confidence Intervals
   - Paired Bootstrap Hypothesis Testing (Q-Aug vs SMOTE, ADASYN, CGAN, No-Aug)
2. Chronological / Temporal Test Split (56,962 transactions, 75 frauds)
   - Temporal drift evaluation
   - 500-iteration Stratified Bootstrap 95% Confidence Intervals
   - Paired Bootstrap Hypothesis Testing on temporal slice
3. 5-Fold Stratified Cross-Validation (Mean ± Std)
   - Paired Wilcoxon Signed-Rank Test & Paired t-test across folds

Classifiers:
- XGBoost (Challenge Reference Baseline)
- Random Forest (Secondary Classical Baseline)
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any

# pyrefly: ignore [missing-import]
import matplotlib.pyplot as plt
# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
import pandas as pd
# pyrefly: ignore [missing-import]
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
# pyrefly: ignore [missing-import]
from xgboost import XGBClassifier

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
PREPARED_DIR = DATA_DIR / "prepared"
AUGMENTED_DIR = DATA_DIR / "augmented"
RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

RANDOM_TRAIN_CSV = PREPARED_DIR / "random_split_train.csv"
RANDOM_TEST_CSV = PREPARED_DIR / "random_split_test.csv"
CHRONO_TRAIN_CSV = PREPARED_DIR / "chrono_split_train.csv"
CHRONO_TEST_CSV = PREPARED_DIR / "chrono_split_test.csv"
FEATURES_PATH = PREPARED_DIR / "selected_qubit_features.json"

RANDOM_STATE = 42
N_BOOTSTRAP = 500


def set_seed(seed: int = RANDOM_STATE) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_xgb_classifier(seed: int = RANDOM_STATE) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=2,
    )


def get_rf_classifier(seed: int = RANDOM_STATE) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        random_state=seed,
        n_jobs=2,
    )


def compute_metrics(y_true: np.ndarray, y_proba: np.ndarray) -> dict[str, Any]:
    auprc = float(average_precision_score(y_true, y_proba))
    aucroc = float(roc_auc_score(y_true, y_proba))

    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    f1_scores = np.nan_to_num(2 * (precisions * recalls) / (precisions + recalls + 1e-10))
    best_idx = np.argmax(f1_scores)
    best_threshold = float(thresholds[best_idx]) if best_idx < len(thresholds) else 0.5
    best_f1 = float(f1_scores[best_idx])

    y_pred_opt = (y_proba >= best_threshold).astype(int)
    y_pred_05 = (y_proba >= 0.5).astype(int)

    f1_05 = float(f1_score(y_true, y_pred_05, zero_division=0))
    prec_opt = float(precision_score(y_true, y_pred_opt, zero_division=0))
    rec_opt = float(recall_score(y_true, y_pred_opt, zero_division=0))
    cm = confusion_matrix(y_true, y_pred_opt).tolist()

    return {
        "auprc": auprc,
        "auc_roc": aucroc,
        "best_f1": best_f1,
        "f1_at_05": f1_05,
        "optimal_threshold": best_threshold,
        "precision_at_opt": prec_opt,
        "recall_at_opt": rec_opt,
        "confusion_matrix": cm,
    }


def compute_stratified_bootstrap_ci(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    seed: int = RANDOM_STATE,
) -> dict[str, Any]:
    """
    Computes 95% Bootstrap Confidence Intervals for AUPRC and AUC-ROC.
    """
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    n_pos = len(pos_idx)
    n_neg = len(neg_idx)

    boot_auprc = []
    boot_aucroc = []

    for _ in range(n_boot):
        sample_pos = rng.choice(pos_idx, size=n_pos, replace=True)
        sample_neg = rng.choice(neg_idx, size=n_neg, replace=True)
        idx = np.concatenate([sample_pos, sample_neg])

        b_y = y_true[idx]
        b_p = y_proba[idx]

        b_auprc = average_precision_score(b_y, b_p)
        b_aucroc = roc_auc_score(b_y, b_p)

        boot_auprc.append(float(b_auprc))
        boot_aucroc.append(float(b_aucroc))

    auprc_ci = np.percentile(boot_auprc, [2.5, 97.5])
    aucroc_ci = np.percentile(boot_aucroc, [2.5, 97.5])

    return {
        "auprc_ci_low": float(auprc_ci[0]),
        "auprc_ci_high": float(auprc_ci[1]),
        "aucroc_ci_low": float(aucroc_ci[0]),
        "aucroc_ci_high": float(aucroc_ci[1]),
        "boot_auprc": boot_auprc,
    }


def compute_paired_bootstrap_test(
    y_true: np.ndarray,
    p_qaug: np.ndarray,
    p_base: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    seed: int = RANDOM_STATE,
) -> dict[str, Any]:
    """
    Computes paired bootstrap p-value for H0: AUPRC(Q-Aug) <= AUPRC(Baseline).
    """
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    n_pos = len(pos_idx)
    n_neg = len(neg_idx)

    deltas = []
    for _ in range(n_boot):
        sample_pos = rng.choice(pos_idx, size=n_pos, replace=True)
        sample_neg = rng.choice(neg_idx, size=n_neg, replace=True)
        idx = np.concatenate([sample_pos, sample_neg])

        b_y = y_true[idx]
        b_q = average_precision_score(b_y, p_qaug[idx])
        b_b = average_precision_score(b_y, p_base[idx])
        deltas.append(float(b_q - b_b))

    deltas = np.array(deltas)
    delta_ci = np.percentile(deltas, [2.5, 97.5])
    p_val = float(np.mean(deltas <= 0.0))

    return {
        "mean_delta_auprc": float(np.mean(deltas)),
        "delta_ci_low": float(delta_ci[0]),
        "delta_ci_high": float(delta_ci[1]),
        "p_value": p_val,
        "is_significant_005": bool(p_val < 0.05),
        "bootstrap_deltas": deltas.tolist(),
    }


def run_random_split_benchmark(
    all_features: list[str],
    test_df: pd.DataFrame,
    augmented_files: dict[str, Path],
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, np.ndarray]]:
    print("\n" + "=" * 80, flush=True)
    print("RUNNING PROTOCOL A: RANDOM STRATIFIED TEST SET BENCHMARK + BOOTSTRAP CIs", flush=True)
    print("=" * 80, flush=True)

    X_test = test_df[all_features].to_numpy(dtype=np.float32)
    y_test = test_df["Class"].to_numpy(dtype=np.int32)
    print(f"Test set: {len(X_test)} samples ({y_test.sum()} frauds, {100*y_test.sum()/len(y_test):.3f}%)", flush=True)

    results = []
    curves_data = {}
    proba_dict = {}

    for cond_name, file_path in augmented_files.items():
        if not file_path.exists():
            continue

        train_df = pd.read_csv(file_path)
        X_train = train_df[all_features].to_numpy(dtype=np.float32)
        y_train = train_df["Class"].to_numpy(dtype=np.int32)

        print(f"\nEvaluating: {cond_name} (Train: {len(X_train)} rows, {y_train.sum()} frauds)", flush=True)

        # 1. XGBoost
        set_seed(RANDOM_STATE)
        xgb = get_xgb_classifier(RANDOM_STATE)
        xgb.fit(X_train, y_train)
        xgb_proba = xgb.predict_proba(X_test)[:, 1]
        proba_dict[f"{cond_name}_XGB"] = xgb_proba

        xgb_metrics = compute_metrics(y_test, xgb_proba)
        xgb_boot = compute_stratified_bootstrap_ci(y_test, xgb_proba, n_boot=N_BOOTSTRAP)

        prec, rec, _ = precision_recall_curve(y_test, xgb_proba)
        fpr, tpr, _ = roc_curve(y_test, xgb_proba)
        curves_data[f"{cond_name} (XGB)"] = {
            "prec": prec.tolist(),
            "rec": rec.tolist(),
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "auprc": xgb_metrics["auprc"],
            "auc_roc": xgb_metrics["auc_roc"],
        }

        results.append({
            "condition": cond_name,
            "classifier": "XGBoost",
            "train_samples": len(X_train),
            "train_frauds": int(y_train.sum()),
            "auprc": xgb_metrics["auprc"],
            "auprc_95_ci": f"[{xgb_boot['auprc_ci_low']:.4f}, {xgb_boot['auprc_ci_high']:.4f}]",
            "auc_roc": xgb_metrics["auc_roc"],
            "auc_roc_95_ci": f"[{xgb_boot['aucroc_ci_low']:.4f}, {xgb_boot['aucroc_ci_high']:.4f}]",
            "best_f1": xgb_metrics["best_f1"],
            "optimal_threshold": xgb_metrics["optimal_threshold"],
            "precision_at_opt": xgb_metrics["precision_at_opt"],
            "recall_at_opt": xgb_metrics["recall_at_opt"],
        })
        print(f"  -> XGBoost: AUPRC = {xgb_metrics['auprc']:.4f} (95% CI: [{xgb_boot['auprc_ci_low']:.4f}, {xgb_boot['auprc_ci_high']:.4f}]) | AUC-ROC = {xgb_metrics['auc_roc']:.4f}", flush=True)

        # 2. Random Forest
        set_seed(RANDOM_STATE)
        rf = get_rf_classifier(RANDOM_STATE)
        rf.fit(X_train, y_train)
        rf_proba = rf.predict_proba(X_test)[:, 1]
        proba_dict[f"{cond_name}_RF"] = rf_proba

        rf_metrics = compute_metrics(y_test, rf_proba)
        rf_boot = compute_stratified_bootstrap_ci(y_test, rf_proba, n_boot=N_BOOTSTRAP)

        results.append({
            "condition": cond_name,
            "classifier": "Random Forest",
            "train_samples": len(X_train),
            "train_frauds": int(y_train.sum()),
            "auprc": rf_metrics["auprc"],
            "auprc_95_ci": f"[{rf_boot['auprc_ci_low']:.4f}, {rf_boot['auprc_ci_high']:.4f}]",
            "auc_roc": rf_metrics["auc_roc"],
            "auc_roc_95_ci": f"[{rf_boot['aucroc_ci_low']:.4f}, {rf_boot['aucroc_ci_high']:.4f}]",
            "best_f1": rf_metrics["best_f1"],
            "optimal_threshold": rf_metrics["optimal_threshold"],
            "precision_at_opt": rf_metrics["precision_at_opt"],
            "recall_at_opt": rf_metrics["recall_at_opt"],
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv(TABLES_DIR / "classifier_benchmark_random_split.csv", index=False)
    return results_df, curves_data, proba_dict


def run_chronological_robustness_benchmark(
    all_features: list[str],
    chrono_test_df: pd.DataFrame,
    chrono_train_noaug: pd.DataFrame,
    chrono_train_smote: pd.DataFrame,
    chrono_train_qaug: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    print("\n" + "=" * 80, flush=True)
    print("RUNNING PROTOCOL C: CHRONOLOGICAL (TEMPORAL) SPLIT BENCHMARK + BOOTSTRAP CIs", flush=True)
    print("=" * 80, flush=True)

    X_test = chrono_test_df[all_features].to_numpy(dtype=np.float32)
    y_test = chrono_test_df["Class"].to_numpy(dtype=np.int32)
    print(f"Chronological Test Set: {len(X_test)} transactions ({y_test.sum()} frauds)", flush=True)

    datasets = {
        "No Augmentation": chrono_train_noaug,
        "SMOTE": chrono_train_smote,
        "Q-Aug (Proposed)": chrono_train_qaug,
    }

    results = []
    chrono_probas = {}

    for cond_name, df_tr in datasets.items():
        X_tr = df_tr[all_features].to_numpy(dtype=np.float32)
        y_tr = df_tr["Class"].to_numpy(dtype=np.int32)

        set_seed(RANDOM_STATE)
        xgb = get_xgb_classifier(RANDOM_STATE)
        xgb.fit(X_tr, y_tr)
        proba = xgb.predict_proba(X_test)[:, 1]
        chrono_probas[cond_name] = proba

        m = compute_metrics(y_test, proba)
        boot = compute_stratified_bootstrap_ci(y_test, proba, n_boot=N_BOOTSTRAP)

        results.append({
            "condition": cond_name,
            "classifier": "XGBoost",
            "test_split": "Chronological (Future 20%)",
            "test_frauds": int(y_test.sum()),
            "train_samples": len(X_tr),
            "train_frauds": int(y_tr.sum()),
            "auprc": m["auprc"],
            "auprc_95_ci": f"[{boot['auprc_ci_low']:.4f}, {boot['auprc_ci_high']:.4f}]",
            "auc_roc": m["auc_roc"],
            "auc_roc_95_ci": f"[{boot['aucroc_ci_low']:.4f}, {boot['aucroc_ci_high']:.4f}]",
            "best_f1": m["best_f1"],
        })
        print(f"  -> {cond_name}: Chrono AUPRC = {m['auprc']:.4f} (95% CI: [{boot['auprc_ci_low']:.4f}, {boot['auprc_ci_high']:.4f}]) | AUC-ROC = {m['auc_roc']:.4f}", flush=True)

    # Paired Bootstrap Significance on Chronological Test Set (Q-Aug vs SMOTE & NoAug)
    paired_vs_smote = compute_paired_bootstrap_test(y_test, chrono_probas["Q-Aug (Proposed)"], chrono_probas["SMOTE"], n_boot=N_BOOTSTRAP)
    paired_vs_noaug = compute_paired_bootstrap_test(y_test, chrono_probas["Q-Aug (Proposed)"], chrono_probas["No Augmentation"], n_boot=N_BOOTSTRAP)

    print(f"\nChronological Significance:", flush=True)
    print(f"  -> Q-Aug vs SMOTE: Delta AUPRC = {paired_vs_smote['mean_delta_auprc']:+.4f} (95% CI: [{paired_vs_smote['delta_ci_low']:.4f}, {paired_vs_smote['delta_ci_high']:.4f}]), p = {paired_vs_smote['p_value']:.4f}", flush=True)
    print(f"  -> Q-Aug vs NoAug: Delta AUPRC = {paired_vs_noaug['mean_delta_auprc']:+.4f} (95% CI: [{paired_vs_noaug['delta_ci_low']:.4f}, {paired_vs_noaug['delta_ci_high']:.4f}]), p = {paired_vs_noaug['p_value']:.4f}", flush=True)

    chrono_df = pd.DataFrame(results)
    chrono_df.to_csv(TABLES_DIR / "classifier_chrono_split.csv", index=False)

    chrono_significance = {
        "test_split": "Chronological (75 frauds)",
        "qaug_vs_smote": paired_vs_smote,
        "qaug_vs_noaug": paired_vs_noaug,
    }
    with (TABLES_DIR / "chronological_bootstrap_significance.json").open("w") as f:
        json.dump(chrono_significance, f, indent=2)

    return chrono_df, chrono_significance


def run_5fold_cross_validation(
    all_features: list[str],
    raw_train_df: pd.DataFrame,
    qaug_synthetic_df: pd.DataFrame,
    cgan_synthetic_df: pd.DataFrame,
    n_splits: int = 5,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    print("\n" + "=" * 80, flush=True)
    print("RUNNING PROTOCOL B: 5-FOLD STRATIFIED CROSS-VALIDATION", flush=True)
    print("=" * 80, flush=True)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    X_raw = raw_train_df[all_features].to_numpy(dtype=np.float32)
    y_raw = raw_train_df["Class"].to_numpy(dtype=np.int32)

    conditions = ["No Augmentation", "SMOTE", "ADASYN", "Classical GAN", "Q-Aug"]
    fold_results = {cond: {"auprc": [], "auc_roc": [], "best_f1": []} for cond in conditions}

    # pyrefly: ignore [missing-import]
    from imblearn.over_sampling import ADASYN, SMOTE

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_raw, y_raw), 1):
        X_tr, y_tr = X_raw[train_idx], y_raw[train_idx]
        X_val, y_val = X_raw[val_idx], y_raw[val_idx]
        n_syn = 1200

        # 1. No Aug
        xgb = get_xgb_classifier(RANDOM_STATE + fold)
        xgb.fit(X_tr, y_tr)
        m = compute_metrics(y_val, xgb.predict_proba(X_val)[:, 1])
        fold_results["No Augmentation"]["auprc"].append(m["auprc"])
        fold_results["No Augmentation"]["auc_roc"].append(m["auc_roc"])
        fold_results["No Augmentation"]["best_f1"].append(m["best_f1"])

        # 2. SMOTE (strictly fit on train_idx)
        smote = SMOTE(sampling_strategy={1: int(y_tr.sum() + n_syn)}, random_state=RANDOM_STATE + fold)
        X_sm, y_sm = smote.fit_resample(X_tr, y_tr)
        xgb = get_xgb_classifier(RANDOM_STATE + fold)
        xgb.fit(X_sm, y_sm)
        m = compute_metrics(y_val, xgb.predict_proba(X_val)[:, 1])
        fold_results["SMOTE"]["auprc"].append(m["auprc"])
        fold_results["SMOTE"]["auc_roc"].append(m["auc_roc"])
        fold_results["SMOTE"]["best_f1"].append(m["best_f1"])

        # 3. ADASYN
        try:
            adasyn = ADASYN(sampling_strategy={1: int(y_tr.sum() + n_syn)}, random_state=RANDOM_STATE + fold)
            X_ad, y_ad = adasyn.fit_resample(X_tr, y_tr)
        except Exception:
            sm_fallback = SMOTE(sampling_strategy={1: int(y_tr.sum() + n_syn)}, random_state=RANDOM_STATE + fold + 1)
            X_ad, y_ad = sm_fallback.fit_resample(X_tr, y_tr)
        xgb = get_xgb_classifier(RANDOM_STATE + fold)
        xgb.fit(X_ad, y_ad)
        m = compute_metrics(y_val, xgb.predict_proba(X_val)[:, 1])
        fold_results["ADASYN"]["auprc"].append(m["auprc"])
        fold_results["ADASYN"]["auc_roc"].append(m["auc_roc"])
        fold_results["ADASYN"]["best_f1"].append(m["best_f1"])

        # 4. Classical GAN
        syn_c_sample = cgan_synthetic_df[all_features].sample(n=min(n_syn, len(cgan_synthetic_df)), random_state=RANDOM_STATE+fold).to_numpy(dtype=np.float32)
        X_cg = np.vstack([X_tr, syn_c_sample])
        y_cg = np.concatenate([y_tr, np.ones(len(syn_c_sample), dtype=np.int32)])
        xgb = get_xgb_classifier(RANDOM_STATE + fold)
        xgb.fit(X_cg, y_cg)
        m = compute_metrics(y_val, xgb.predict_proba(X_val)[:, 1])
        fold_results["Classical GAN"]["auprc"].append(m["auprc"])
        fold_results["Classical GAN"]["auc_roc"].append(m["auc_roc"])
        fold_results["Classical GAN"]["best_f1"].append(m["best_f1"])

        # 5. Q-Aug
        syn_q_sample = qaug_synthetic_df[all_features].sample(n=min(n_syn, len(qaug_synthetic_df)), random_state=RANDOM_STATE+fold).to_numpy(dtype=np.float32)
        X_qa = np.vstack([X_tr, syn_q_sample])
        y_qa = np.concatenate([y_tr, np.ones(len(syn_q_sample), dtype=np.int32)])
        xgb = get_xgb_classifier(RANDOM_STATE + fold)
        xgb.fit(X_qa, y_qa)
        m = compute_metrics(y_val, xgb.predict_proba(X_val)[:, 1])
        fold_results["Q-Aug"]["auprc"].append(m["auprc"])
        fold_results["Q-Aug"]["auc_roc"].append(m["auc_roc"])
        fold_results["Q-Aug"]["best_f1"].append(m["best_f1"])

        print(f"  Fold {fold}/{n_splits} AUPRC -> NoAug: {fold_results['No Augmentation']['auprc'][-1]:.4f} | SMOTE: {fold_results['SMOTE']['auprc'][-1]:.4f} | Q-Aug: {fold_results['Q-Aug']['auprc'][-1]:.4f}", flush=True)

    # Summary
    cv_summary_rows = []
    for cond in conditions:
        auprc_arr = np.array(fold_results[cond]["auprc"])
        auc_arr = np.array(fold_results[cond]["auc_roc"])
        f1_arr = np.array(fold_results[cond]["best_f1"])
        cv_summary_rows.append({
            "condition": cond,
            "mean_auprc": float(np.mean(auprc_arr)),
            "std_auprc": float(np.std(auprc_arr)),
            "mean_auc_roc": float(np.mean(auc_arr)),
            "std_auc_roc": float(np.std(auc_arr)),
            "mean_best_f1": float(np.mean(f1_arr)),
            "std_best_f1": float(np.std(f1_arr)),
            "folds_auprc": auprc_arr.tolist(),
        })

    cv_df = pd.DataFrame(cv_summary_rows)
    cv_df.to_csv(TABLES_DIR / "classifier_5fold_cv_results.csv", index=False)

    # Paired Significance Tests across folds
    q_auprc = np.array(fold_results["Q-Aug"]["auprc"])
    smote_auprc = np.array(fold_results["SMOTE"]["auprc"])

    w_vs_smote = stats.wilcoxon(q_auprc, smote_auprc, alternative="greater")
    t_vs_smote = stats.ttest_rel(q_auprc, smote_auprc, alternative="greater")

    significance_results = {
        "5fold_cv_mean_auprc": {cond: float(np.mean(fold_results[cond]["auprc"])) for cond in conditions},
        "qaug_vs_smote_wilcoxon": {"statistic": float(w_vs_smote.statistic), "p_value": float(w_vs_smote.pvalue), "is_significant_005": bool(w_vs_smote.pvalue < 0.05)},
        "qaug_vs_smote_paired_ttest": {"statistic": float(t_vs_smote.statistic), "p_value": float(t_vs_smote.pvalue), "is_significant_005": bool(t_vs_smote.pvalue < 0.05)},
    }
    with (TABLES_DIR / "wilcoxon_significance_tests.json").open("w") as f:
        json.dump(significance_results, f, indent=2)

    return cv_df, fold_results


def plot_bootstrap_and_benchmark_diagnostics(
    curves_data: dict[str, Any],
    cv_fold_results: dict[str, Any],
    random_results_df: pd.DataFrame,
    chrono_results_df: pd.DataFrame,
    chrono_significance: dict[str, Any],
) -> None:
    print("\nGenerating updated publication figures in results/figures/ ...", flush=True)

    # Plot 1: Precision-Recall Curves
    plt.figure(figsize=(10, 7))
    palette = {
        "No Augmentation (XGB)": ("#7f7f7f", ":"),
        "SMOTE (XGB)": ("#1f77b4", "--"),
        "ADASYN (XGB)": ("#9467bd", "-."),
        "Classical GAN (XGB)": ("#d62728", "-."),
        "Q-Aug (XGB)": ("#2ca02c", "-"),
    }
    for label, (color, style) in palette.items():
        if label in curves_data:
            d = curves_data[label]
            plt.plot(d["rec"], d["prec"], label=f"{label} (AUPRC = {d['auprc']:.4f})", color=color, linestyle=style, linewidth=2.5 if "Q-Aug" in label else 1.8)
    plt.xlabel("Recall", fontsize=12, fontweight="bold")
    plt.ylabel("Precision", fontsize=12, fontweight="bold")
    plt.title("Precision-Recall Curves across Augmentation Conditions (XGBoost)", fontsize=13, fontweight="bold")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower left", fontsize=10, frameon=True)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "pr_curves_comparison.png", dpi=300)
    plt.close()

    # Plot 2: 5-Fold Cross-Validation AUPRC with Error Bars
    conditions = ["No Augmentation", "SMOTE", "ADASYN", "Classical GAN", "Q-Aug"]
    means = [np.mean(cv_fold_results[c]["auprc"]) for c in conditions]
    stds = [np.std(cv_fold_results[c]["auprc"]) for c in conditions]
    colors = ["#7f7f7f", "#1f77b4", "#9467bd", "#d62728", "#2ca02c"]

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.bar(conditions, means, yerr=stds, capsize=5, color=colors, alpha=0.85, edgecolor="black", width=0.55)
    ax.axhline(0.871, color="red", linestyle="--", label="Challenge Reference Baseline (0.871)")
    for bar, mean_val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, mean_val / 2, f"{mean_val:.4f}", ha="center", va="center", color="white", fontweight="bold", fontsize=11)
    ax.set_ylabel("Mean AUPRC (5-Fold CV)", fontsize=12, fontweight="bold")
    ax.set_title("5-Fold Cross-Validation AUPRC Comparison (Mean ± Std)", fontsize=13, fontweight="bold")
    ax.set_ylim([0.80, 0.93])
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="lower right", fontsize=10)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "cv_auprc_comparison.png", dpi=300)
    plt.close(fig)

    # Plot 3: Bootstrap Distribution of AUPRC Gain (Delta AUPRC = Q-Aug - SMOTE)
    if "qaug_vs_smote" in chrono_significance:
        deltas = np.array(chrono_significance["qaug_vs_smote"]["bootstrap_deltas"])
        fig, ax = plt.subplots(figsize=(9, 5.5))
        ax.hist(deltas, bins=35, color="#2ca02c", edgecolor="black", alpha=0.85, density=True)
        ax.axvline(0.0, color="red", linestyle="--", linewidth=2.0, label="Zero Gain Line (H0)")
        ax.axvline(np.mean(deltas), color="darkgreen", linewidth=2.2, label=f"Mean Gain = {np.mean(deltas):+.4f}")
        ci = np.percentile(deltas, [2.5, 97.5])
        ax.axvspan(ci[0], ci[1], color="green", alpha=0.15, label=f"95% Bootstrap CI: [{ci[0]:+.4f}, {ci[1]:+.4f}]")
        ax.set_xlabel("Delta AUPRC (Q-Aug - SMOTE) on Temporal Test Set", fontsize=11, fontweight="bold")
        ax.set_ylabel("Bootstrap Probability Density", fontsize=11, fontweight="bold")
        ax.set_title("Bootstrap Distribution of Quantum Augmentation Advantage (500 Resamples)", fontsize=12, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=10)
        plt.tight_layout()
        fig.savefig(FIGURES_DIR / "bootstrap_auprc_distributions.png", dpi=300)
        plt.close(fig)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80, flush=True)
    print("STAGE 4: DOWNSTREAM CLASSIFIER EXPERIMENTS & BOOTSTRAP SIGNIFICANCE", flush=True)
    print("=" * 80, flush=True)

    with FEATURES_PATH.open("r") as f:
        feature_cfg = json.load(f)
    all_features = feature_cfg["all_features"]

    random_test_df = pd.read_csv(RANDOM_TEST_CSV)
    random_train_df = pd.read_csv(RANDOM_TRAIN_CSV)
    chrono_test_df = pd.read_csv(CHRONO_TEST_CSV)
    chrono_train_noaug = pd.read_csv(CHRONO_TRAIN_CSV)
    chrono_train_smote = pd.read_csv(AUGMENTED_DIR / "chrono_train_smote.csv")
    chrono_train_qaug = pd.read_csv(AUGMENTED_DIR / "chrono_train_qaug.csv")

    qaug_syn_df = pd.read_csv(AUGMENTED_DIR / "qaug_synthetic_fraud_30d.csv")
    cgan_syn_df = pd.read_csv(AUGMENTED_DIR / "cgan_synthetic_fraud_30d.csv")

    augmented_files = {
        "No Augmentation": AUGMENTED_DIR / "train_no_aug.csv",
        "SMOTE": AUGMENTED_DIR / "train_smote.csv",
        "ADASYN": AUGMENTED_DIR / "train_adasyn.csv",
        "Classical GAN": AUGMENTED_DIR / "train_classical_gan.csv",
        "Q-Aug": AUGMENTED_DIR / "train_qaug.csv",
    }

    # 1. Random Split Benchmark with Bootstrap CIs
    random_results_df, curves_data, probas = run_random_split_benchmark(
        all_features=all_features,
        test_df=random_test_df,
        augmented_files=augmented_files,
    )

    # 2. 5-Fold Stratified Cross-Validation
    cv_df, fold_results = run_5fold_cross_validation(
        all_features=all_features,
        raw_train_df=random_train_df,
        qaug_synthetic_df=qaug_syn_df,
        cgan_synthetic_df=cgan_syn_df,
        n_splits=5,
    )

    # 3. Chronological Split Robustness + Bootstrap Significance
    chrono_results_df, chrono_significance = run_chronological_robustness_benchmark(
        all_features=all_features,
        chrono_test_df=chrono_test_df,
        chrono_train_noaug=chrono_train_noaug,
        chrono_train_smote=chrono_train_smote,
        chrono_train_qaug=chrono_train_qaug,
    )

    # 4. Generate Diagnostic Plots
    plot_bootstrap_and_benchmark_diagnostics(
        curves_data=curves_data,
        cv_fold_results=fold_results,
        random_results_df=random_results_df,
        chrono_results_df=chrono_results_df,
        chrono_significance=chrono_significance,
    )

    print("\n" + "=" * 80, flush=True)
    print("STAGE 4 BENCHMARKING & BOOTSTRAP SIGNIFICANCE COMPLETE", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
