"""
classifier.py
-------------
Phase 4 — Model Training & Export: Trains 80-dim Random Forest Classifier.
"""

import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder

FEATURE_CSV = os.path.join("features", "mfcc_features.csv")
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "classifier.pkl")
ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")


def main():
    if not os.path.exists(FEATURE_CSV):
        print(f"Error: {FEATURE_CSV} not found. Run extract_features.py first!")
        return

    df = pd.read_csv(FEATURE_CSV)

    label_encoder = LabelEncoder()
    df["label"] = label_encoder.fit_transform(df["class"])

    feature_cols = [c for c in df.columns if c.startswith("mfcc_")]

    train_df = df[df["fold"].isin(range(1, 9))]
    test_df = df[df["fold"].isin([9, 10])]

    X_train, y_train = train_df[feature_cols], train_df["label"]
    X_test, y_test = test_df[feature_cols], test_df["label"]

    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred) * 100

    print("=" * 70)
    print(f"HELD-OUT TEST ACCURACY (Folds 9-10): {acc:.2f}%")
    print("=" * 70)
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(clf, MODEL_PATH)
    joblib.dump(label_encoder, ENCODER_PATH)

    print(f"[✓] Exported: {MODEL_PATH} and {ENCODER_PATH}")


if __name__ == "__main__":
    main()