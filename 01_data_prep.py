"""
Q-Aug — Stage 1: Data prep, feature reduction, holdout splitting.
Output: data/prepared/  — scaler, selected feature list, and all the splits
        stage 2 (generator training) and stage 5 (classification) need.
"""

import json
from pathlib import Path
# pyrefly: ignore [missing-import]
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# Config
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR if (SCRIPT_DIR / "creditcard.csv").exists() or (SCRIPT_DIR / "data").exists() else SCRIPT_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
OUT_DIR = DATA_DIR / "prepared"
RAW_CSV = DATA_DIR / "creditcard.csv" if (DATA_DIR / "creditcard.csv").exists() else PROJECT_ROOT / "creditcard.csv"

N_QUBIT_FEATURES = 8          # how many features feed the quantum generator
FIDELITY_HOLDOUT_FRAC = 0.20  # frauds withheld from the generator entirely
RANDOM_STATE = 42

FEATURE_COLS = [f"V{i}" for i in range(1, 29)] + ["Time", "Amount"]
LABEL_COL = "Class"

def load_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW_CSV)
    assert set(FEATURE_COLS + [LABEL_COL]).issubset(df.columns), "Unexpected columns"
    return df


def select_qubit_features(df: pd.DataFrame, scaler: MinMaxScaler) -> list[str]:
    X_scaled = scaler.transform(df[FEATURE_COLS])
    mi = mutual_info_classif(
        X_scaled, df[LABEL_COL], discrete_features=False, random_state=RANDOM_STATE
    )
    ranked = sorted(zip(FEATURE_COLS, mi), key=lambda t: t[1], reverse=True)
    print("Mutual information ranking (top 12):")
    for name, score in ranked[:12]:
        print(f"  {name:>8s}  {score:.5f}")
    selected = [name for name, _ in ranked[:N_QUBIT_FEATURES]]
    return selected


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_raw()

    fraud = df[df[LABEL_COL] == 1].reset_index(drop=True)
    legit = df[df[LABEL_COL] == 0].reset_index(drop=True)
    print(f"Loaded {len(df)} rows — {len(fraud)} fraud / {len(legit)} legit "
          f"({100 * len(fraud) / len(df):.3f}% fraud rate)")

    # --- Scaler fit on the FULL feature set (all 30 cols), on the whole
    # dataset's distribution — this is what both the quantum generator
    # and the eventual re-assembled synthetic rows will use.
    # MinMax to [0, 2*pi] range is convenient for angle encoding directly;
    # here we scale to [0, 1] and let the circuit-building step handle the
    # final angle scaling, so this scaler stays reusable for other purposes.
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(df[FEATURE_COLS])

    # --- Feature selection for the quantum generator (6-8 dims)
    selected_features = select_qubit_features(df, scaler)
    print(f"\nSelected for qubit encoding ({N_QUBIT_FEATURES}): {selected_features}")

    # --- Fraud-only split: generator-train vs. fidelity-holdout.
    # The holdout NEVER touches the generator or discriminator — it exists
    # solely to score synthetic-sample fidelity (KS-test, Wilcoxon, MMD)
    # against real fraud the model has never seen.
    fraud_train, fraud_holdout = train_test_split(
        fraud, test_size=FIDELITY_HOLDOUT_FRAC, random_state=RANDOM_STATE
    )
    print(f"\nFraud split: {len(fraud_train)} generator-train / "
          f"{len(fraud_holdout)} fidelity-holdout")

    # --- Random k-fold-ready train/test split (for stage 5 classifier
    # comparison: no-aug / SMOTE / Q-Aug, evaluated identically).
    X = df[FEATURE_COLS]
    y = df[LABEL_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # --- Chronological split (dataset is a continuous 2-day window) for
    # the robustness / distribution-shift check the challenge asks for.
    df_sorted = df.sort_values("Time").reset_index(drop=True)
    split_idx = int(len(df_sorted) * 0.8)
    chrono_train = df_sorted.iloc[:split_idx]
    chrono_test = df_sorted.iloc[split_idx:]
    print(f"Chronological split: {len(chrono_train)} train "
          f"({chrono_train[LABEL_COL].sum()} fraud) / "
          f"{len(chrono_test)} test ({chrono_test[LABEL_COL].sum()} fraud)")

    # --- Persist everything stage 2+ needs
    fraud_train.to_csv(OUT_DIR / "fraud_train.csv", index=False)
    fraud_holdout.to_csv(OUT_DIR / "fraud_fidelity_holdout.csv", index=False)
    X_train.assign(Class=y_train).to_csv(OUT_DIR / "random_split_train.csv", index=False)
    X_test.assign(Class=y_test).to_csv(OUT_DIR / "random_split_test.csv", index=False)
    chrono_train.to_csv(OUT_DIR / "chrono_split_train.csv", index=False)
    chrono_test.to_csv(OUT_DIR / "chrono_split_test.csv", index=False)

    # pyrefly: ignore [missing-import]
    import joblib
    joblib.dump(scaler, OUT_DIR / "minmax_scaler.joblib")

    with open(OUT_DIR / "selected_qubit_features.json", "w") as f:
        json.dump(
            {
                "features": selected_features,
                "n_qubits": N_QUBIT_FEATURES,
                "all_features": FEATURE_COLS,
                "random_state": RANDOM_STATE,
            },
            f,
            indent=2,
        )

    print(f"\nWrote prepared data to {OUT_DIR}/")


if __name__ == "__main__":
    main() 