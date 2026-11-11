"""
evaluate_confusion_matrix.py
----------------------------
Phase 4 — Diagnostic Visualization: Generates publication-quality Seaborn 
Confusion Matrix for the 80-dimensional MFCC baseline model (Folds 9–10 Held-Out).
"""

import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# Path to the standard 80-dim feature CSV
FEATURE_CSV = os.path.join("features", "mfcc_features.csv")
PLOT_DIR = os.path.join("results", "plots")
PLOT_PATH = os.path.join(PLOT_DIR, "classifier_confusion_matrix.png")


def main():
    if not os.path.exists(FEATURE_CSV):
        print(f"Error: Could not find feature CSV at {FEATURE_CSV}.")
        print("Please run extract_features.py first!")
        return

    print("=" * 70)
    print(f"EVALUATING 80-DIM BASELINE MODEL USING: {FEATURE_CSV}")
    print("=" * 70)

    df = pd.read_csv(FEATURE_CSV)

    # Encode target labels
    label_encoder = LabelEncoder()
    df["label"] = label_encoder.fit_transform(df["class"])
    class_names = label_encoder.classes_

    # Feature columns (80 MFCC features: mfcc_mean_0..39, mfcc_std_0..39)
    feature_cols = [c for c in df.columns if c.startswith("mfcc_")]

    # Leak-free split (Folds 1-8 Train, Folds 9-10 Test)
    train_df = df[df["fold"].isin(range(1, 9))]
    test_df = df[df["fold"].isin([9, 10])]

    X_train, y_train = train_df[feature_cols], train_df["label"]
    X_test, y_test = test_df[feature_cols], test_df["label"]

    print(f"  Training Samples (Folds 1-8) : {len(X_train)}")
    print(f"  Testing Samples  (Folds 9-10): {len(X_test)}")

    # Unconstrained Random Forest (Original Phase 4 Baseline)
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    cm_raw = confusion_matrix(y_test, y_pred)
    cm_norm = (cm_raw.astype("float") / cm_raw.sum(axis=1)[:, np.newaxis]) * 100

    print("\n" + "=" * 70)
    print("HELD-OUT TEST SET EVALUATION REPORT (80-DIM BASELINE):")
    print("=" * 70)
    print(classification_report(y_test, y_pred, target_names=class_names))

    # Save Clean Thesis Heatmap Figure
    os.makedirs(PLOT_DIR, exist_ok=True)
    plt.figure(figsize=(9, 7))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        xticklabels=[c.replace("_", " ").title() for c in class_names],
        yticklabels=[c.replace("_", " ").title() for c in class_names],
        cbar_kws={"label": "Classification Accuracy (%)"},
    )
    plt.title(
        "Phase 4 Noise Classifier Confusion Matrix (Folds 9–10 Held-Out)",
        fontsize=12,
        pad=15,
    )
    plt.xlabel("Predicted Category", fontsize=11)
    plt.ylabel("True Noise Category", fontsize=11)
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=300)
    plt.close()

    print(f"\n[✓] Clean baseline confusion matrix plot saved to: {PLOT_PATH}")


if __name__ == "__main__":
    main()