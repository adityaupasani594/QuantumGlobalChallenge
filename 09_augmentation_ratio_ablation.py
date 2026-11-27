"""
Q-Aug — Phase 3: Controlled Synthetic Fraud Quantity & Augmentation Ratio Ablation

Evaluates downstream classifier performance across varying synthetic minority
augmentation quantities (0% to 400% of real training fraud count):
- Ratios tested: 0%, 10%, 25%, 50%, 75%, 100%, 150%, 200%, 300%, 400%
- Evaluated via 5-Fold Stratified Cross-Validation on training data
- Outputs:
  - results/tables/augmentation_ratio_ablation.csv
  - results/figures/augmentation_ratio_curve.png
"""

from __future__ import annotations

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
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score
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
QAUG_SYNTH_CSV = AUGMENTED_DIR / "qaug_synthetic_fraud_30d.csv"
FEATURES_PATH = PREPARED_DIR / "selected_qubit_features.json"

RANDOM_STATE = 42


def evaluate_augmentation_ratios():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("PHASE 3: AUGMENTATION RATIO & SYNTHETIC QUANTITY ABLATION")
    print("=" * 80)

    train_df = pd.read_csv(RANDOM_TRAIN_CSV)
    qaug_synth_df = pd.read_csv(QAUG_SYNTH_CSV)

    with FEATURES_PATH.open("r") as f:
        feature_cfg = json.load(f)
    all_features = feature_cfg["all_features"]

    X_raw = train_df[all_features].to_numpy(dtype=np.float32)
    y_raw = train_df["Class"].to_numpy(dtype=np.int32)
    n_real_frauds = int(y_raw.sum())

    print(f"Base Training Set: {len(X_raw)} transactions ({n_real_frauds} real frauds).")
    print(f"Available Q-Aug Synthetic Pool: {len(qaug_synth_df)} transactions.")

    ratios = [0.0, 0.10, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00, 3.00, 4.00]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    results = []

    for ratio in ratios:
        n_synth = int(round(ratio * n_real_frauds))
        print(f"\nEvaluating Augmentation Ratio {ratio*100:5.1f}% (+{n_synth:4d} synthetic frauds)...")

        fold_auprcs = []
        fold_aucs = []
        fold_f1s = []

        for fold, (tr_idx, val_idx) in enumerate(skf.split(X_raw, y_raw), 1):
            X_tr, y_tr = X_raw[tr_idx], y_raw[tr_idx]
            X_val, y_val = X_raw[val_idx], y_raw[val_idx]

            if n_synth > 0:
                rng = np.random.default_rng(RANDOM_STATE + fold)
                sample_idx = rng.choice(len(qaug_synth_df), size=min(n_synth, len(qaug_synth_df)), replace=False)
                synth_batch = qaug_synth_df.iloc[sample_idx][all_features].to_numpy(dtype=np.float32)
                X_train_fold = np.vstack([X_tr, synth_batch])
                y_train_fold = np.concatenate([y_tr, np.ones(len(synth_batch), dtype=np.int32)])
            else:
                X_train_fold, y_train_fold = X_tr, y_tr

            xgb = XGBClassifier(
                n_estimators=150, max_depth=5, learning_rate=0.08, subsample=0.8,
                colsample_bytree=0.8, eval_metric="logloss", random_state=RANDOM_STATE + fold, n_jobs=2
            )
            xgb.fit(X_train_fold, y_train_fold)
            val_p = xgb.predict_proba(X_val)[:, 1]

            auprc = average_precision_score(y_val, val_p)
            aucroc = roc_auc_score(y_val, val_p)
            prec, rec, _ = precision_recall_curve(y_val, val_p)
            f1_val = np.max(np.nan_to_num(2 * (prec * rec) / (prec + rec + 1e-10)))

            fold_auprcs.append(float(auprc))
            fold_aucs.append(float(aucroc))
            fold_f1s.append(float(f1_val))

        mean_auprc = float(np.mean(fold_auprcs))
        std_auprc = float(np.std(fold_auprcs))
        mean_auc = float(np.mean(fold_aucs))
        mean_f1 = float(np.mean(fold_f1s))

        print(f"  -> Ratio {ratio*100:.0f}%: 5-Fold AUPRC = {mean_auprc:.4f} ± {std_auprc:.4f} | AUC-ROC = {mean_auc:.4f} | F1 = {mean_f1:.4f}")

        results.append({
            "ratio_percent": round(ratio * 100, 1),
            "n_synthetic_frauds": n_synth,
            "total_fraud_count": n_real_frauds + n_synth,
            "mean_cv_auprc": round(mean_auprc, 4),
            "std_cv_auprc": round(std_auprc, 4),
            "mean_cv_auc_roc": round(mean_auc, 4),
            "mean_cv_f1": round(mean_f1, 4),
        })

    ratio_df = pd.DataFrame(results)
    ratio_df.to_csv(TABLES_DIR / "augmentation_ratio_ablation.csv", index=False)

    # Plot Augmentation Curve
    fig, ax1 = plt.subplots(figsize=(10, 5.5))
    color = "#2ca02c"
    ax1.set_xlabel("Synthetic Augmentation Ratio (% of real fraud count)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("5-Fold CV Mean AUPRC", color=color, fontsize=11, fontweight="bold")
    line1 = ax1.plot(ratio_df["ratio_percent"], ratio_df["mean_cv_auprc"], "o-", color=color, linewidth=2.2, label="AUPRC (Primary Metric)")
    ax1.tick_params(axis="y", labelcolor=color)
    ax1.grid(True, alpha=0.3)

    best_row = ratio_df.loc[ratio_df["mean_cv_auprc"].idxmax()]
    ax1.axvline(best_row["ratio_percent"], color="red", linestyle=":", label=f"Optimal Ratio: {best_row['ratio_percent']:.0f}% (+{best_row['n_synthetic_frauds']} samples)")

    ax2 = ax1.twinx()
    color2 = "#1f77b4"
    ax2.set_ylabel("5-Fold CV Mean AUC-ROC", color=color2, fontsize=11, fontweight="bold")
    line2 = ax2.plot(ratio_df["ratio_percent"], ratio_df["mean_cv_auc_roc"], "s--", color=color2, linewidth=1.8, label="AUC-ROC")
    ax2.tick_params(axis="y", labelcolor=color2)

    lines = line1 + line2 + [plt.Line2D([0], [0], color="red", linestyle=":", label=f"Optimal Ratio: {best_row['ratio_percent']:.0f}%")]
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="lower right", fontsize=10)

    plt.title("Downstream Classification Performance vs Synthetic Augmentation Quantity", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "augmentation_ratio_curve.png", dpi=300)
    plt.close(fig)

    print("\n" + "=" * 80)
    print("PHASE 3 COMPLETE")
    print("=" * 80)
    print(f"Optimal Augmentation Ratio: {best_row['ratio_percent']:.1f}% ({best_row['n_synthetic_frauds']} synthetic samples, Mean CV AUPRC = {best_row['mean_cv_auprc']:.4f})")
    print(f"Results saved to: {TABLES_DIR / 'augmentation_ratio_ablation.csv'}")

    return ratio_df


if __name__ == "__main__":
    import json
    evaluate_augmentation_ratios()
