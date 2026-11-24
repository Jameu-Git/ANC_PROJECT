"""
window_eval_baseline.py
-----------------------
Task 2 (v2 - Fixed Feature Order):
Apply the existing clip-level RF model (models/classifier.pkl), UNCHANGED,
using its exact trained feature column order (clf.feature_names_in_),
to:
  - Control: features/mfcc_features.csv (Folds 9-10)
  - C=0.5s, H=100ms
  - C=1.0s, H=100ms
  - C=2.0s, H=100ms

Reports:
  - Window-level accuracy per config
  - Per-class recall per config
  - Confusion matrix per config
  - Saves results/windowed/baseline_transfer_v2.txt and .csv
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, recall_score,
                             confusion_matrix, classification_report)

# ── Paths ─────────────────────────────────────────────────────────────────────
FEAT_DIR    = "features"
MODEL_PATH  = os.path.join("models", "classifier.pkl")
LE_PATH     = os.path.join("models", "label_encoder.pkl")
RESULTS_DIR = os.path.join("results", "windowed")
os.makedirs(RESULTS_DIR, exist_ok=True)

WINDOW_CONFIGS = [
    {"C": 0.5,  "H": 0.1},
    {"C": 1.0,  "H": 0.1},
    {"C": 2.0,  "H": 0.1},
]
TEST_FOLDS = [9, 10]


def load_model():
    with open(MODEL_PATH, "rb") as f:
        clf = joblib.load(f)
    with open(LE_PATH, "rb") as f:
        le = joblib.load(f)
    print(f"Loaded model: {type(clf).__name__} (n_features_in={clf.n_features_in_})")
    print(f"Loaded label encoder: classes = {list(le.classes_)}")
    if hasattr(clf, "feature_names_in_"):
        print(f"Model feature order (first 6): {list(clf.feature_names_in_[:6])}")
    return clf, le


def eval_dataframe(clf, le, df, tag, C=None, H=None):
    test_df = df[df["fold"].isin(TEST_FOLDS)].copy()
    print(f"\n{'─'*70}")
    print(f"  Config {tag}: {len(df):,} total windows/clips; "
          f"{len(test_df):,} test-fold instances "
          f"({len(test_df['slice_file_name'].unique())} clips)")

    if len(test_df) == 0:
        print("  No test windows — skipping.")
        return None

    # Use model's exact expected feature order as a DataFrame
    feature_cols = list(clf.feature_names_in_)
    X_test_df = test_df[feature_cols]
    y_true_str = test_df["class"].values

    y_true = le.transform(y_true_str)
    y_pred_encoded = clf.predict(X_test_df)

    try:
        y_pred = le.transform(y_pred_encoded)
    except Exception:
        y_pred = y_pred_encoded

    acc = accuracy_score(y_true, y_pred)
    recalls = recall_score(y_true, y_pred,
                           labels=list(range(len(le.classes_))),
                           average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred,
                          labels=list(range(len(le.classes_))))
    report = classification_report(y_true, y_pred,
                                   target_names=le.classes_,
                                   digits=4, zero_division=0)

    print(f"  Accuracy : {acc:.4f} ({acc*100:.2f}%)")
    print(f"  Per-class recall:")
    for cls, rec in zip(le.classes_, recalls):
        print(f"    {cls:<20}: {rec:.4f}")
    print(f"\n  Classification report:\n{report}")
    print(f"  Confusion matrix (rows=true, cols=pred):")
    cm_df = pd.DataFrame(cm, index=le.classes_, columns=le.classes_)
    print(cm_df.to_string())

    res = {
        "config": tag,
        "C": C,
        "H": H,
        "n_test_instances": len(test_df),
        "n_test_clips": len(test_df["slice_file_name"].unique()),
        "accuracy": round(acc, 6),
    }
    for cls, r in zip(le.classes_, recalls):
        res[f"recall_{cls}"] = round(r, 6)

    return res, cm_df


def main():
    print("=" * 70)
    print("TASK 1: Baseline Old-Model Transfer Evaluation (v2 - Fixed Feature Order)")
    print("=" * 70)

    clf, le = load_model()
    rows = []
    cm_dict = {}

    # 1. Control evaluation: Phase 4 mfcc_features.csv
    mfcc_path = os.path.join(FEAT_DIR, "mfcc_features.csv")
    if os.path.exists(mfcc_path):
        df_mfcc = pd.read_csv(mfcc_path)
        res_ctrl, cm_ctrl = eval_dataframe(clf, le, df_mfcc, "Phase4_Control (mfcc_features.csv)", C=2.0, H=None)
        if res_ctrl:
            rows.append(res_ctrl)
            cm_dict["Phase4_Control"] = cm_ctrl

    # 2. Window configs
    for cfg in WINDOW_CONFIGS:
        C, H = cfg["C"], cfg["H"]
        tag = f"C{C}_H{int(H*1000)}"
        csv_path = os.path.join(FEAT_DIR, f"windowed_{tag}.csv")
        if not os.path.exists(csv_path):
            print(f"  [SKIP] {csv_path} not found")
            continue
        df_win = pd.read_csv(csv_path)
        res, cm_val = eval_dataframe(clf, le, df_win, tag, C=C, H=H)
        if res:
            rows.append(res)
            cm_dict[tag] = cm_val

    if rows:
        summary_df = pd.DataFrame(rows)
        csv_out = os.path.join(RESULTS_DIR, "baseline_transfer_v2.csv")
        summary_df.to_csv(csv_out, index=False)
        print(f"\nSaved summary → {csv_out}")

        txt_out = os.path.join(RESULTS_DIR, "baseline_transfer_v2.txt")
        with open(txt_out, "w") as f:
            f.write("BASELINE OLD-MODEL TRANSFER EVALUATION (v2 - Fixed Feature Order)\n")
            f.write("=" * 75 + "\n")
            f.write("Evaluating classifier.pkl with named columns matching clf.feature_names_in_\n\n")
            f.write(summary_df.to_string(index=False))
            f.write("\n\n" + "=" * 75 + "\n")
            f.write("CONFUSION MATRICES:\n")
            f.write("=" * 75 + "\n")
            for tag, cm_df in cm_dict.items():
                f.write(f"\n--- {tag} ---\n")
                f.write(cm_df.to_string() + "\n")
        print(f"Saved report   → {txt_out}")

        print("\n" + "=" * 70)
        print("SUMMARY TABLE (v2 fixed order):")
        print("=" * 70)
        print(summary_df[["config", "C", "n_test_instances", "accuracy"]].to_string(index=False))

    print("\n" + "=" * 70)
    print("TASK 1 COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
