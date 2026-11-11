"""
isolate_experiments.py
----------------------
Phase 4 Ablation Study: Unbundles Feature Sets (80 vs 88 vs 240 dims),
Model Regularization, and Augmentation to isolate individual effects.
"""

import os
import librosa
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score
from sklearn.preprocessing import LabelEncoder

CSV_PATH = os.path.join("data", "UrbanSound8K", "metadata", "UrbanSound8K.csv")
AUDIO_DIR = os.path.join("data", "UrbanSound8K", "audio")

TARGET_CATEGORIES = [
    "air_conditioner",
    "engine_idling",
    "jackhammer",
    "siren",
    "street_music",
]


def extract_all_feature_sets(filepath):
    """Extracts 80-dim, 88-dim, and 240-dim feature vectors in a single pass."""
    try:
        y, sr = librosa.load(filepath, sr=16000, duration=2.0)

        # Base MFCCs (40 means, 40 stds = 80 features)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        mfcc_mean = np.mean(mfcc.T, axis=0)
        mfcc_std = np.std(mfcc.T, axis=0)
        f_80 = np.hstack([mfcc_mean, mfcc_std])

        # 8 Spectral Texture Features (flatness, centroid, rolloff, zcr)
        spec_flat = librosa.feature.spectral_flatness(y=y)
        spec_cent = librosa.feature.spectral_centroid(y=y, sr=sr)
        spec_roll = librosa.feature.spectral_rolloff(y=y, sr=sr)
        zcr = librosa.feature.zero_crossing_rate(y=y)
        f_spec = np.array(
            [
                np.mean(spec_flat),
                np.std(spec_flat),
                np.mean(spec_cent),
                np.std(spec_cent),
                np.mean(spec_roll),
                np.std(spec_roll),
                np.mean(zcr),
                np.std(zcr),
            ]
        )
        f_88 = np.hstack([f_80, f_spec])

        # Delta + Delta-Delta Features (80 base + 80 delta + 80 delta2 = 240 features)
        mfcc_delta = librosa.feature.delta(mfcc)
        mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
        f_240 = np.hstack(
            [
                f_80,
                np.mean(mfcc_delta.T, axis=0),
                np.std(mfcc_delta.T, axis=0),
                np.mean(mfcc_delta2.T, axis=0),
                np.std(mfcc_delta2.T, axis=0),
            ]
        )

        return f_80, f_88, f_240
    except Exception:
        return None, None, None


def main():
    if not os.path.exists(CSV_PATH):
        print(f"Error: {CSV_PATH} not found.")
        return

    df = pd.read_csv(CSV_PATH)
    df_filtered = df[df["class"].isin(TARGET_CATEGORIES)].copy()

    print("=" * 80)
    print("EXTRACTING UN-AUGMENTED FEATURE SETS FOR ABLATION STUDY...")
    print("=" * 80)

    records = []
    for idx, row in df_filtered.iterrows():
        file_path = os.path.join(
            AUDIO_DIR, f"fold{row['fold']}", row["slice_file_name"]
        )
        f80, f88, f240 = extract_all_feature_sets(file_path)

        if f80 is not None:
            rec = {"fold": int(row["fold"]), "class": row["class"]}
            for i, v in enumerate(f80):
                rec[f"f80_{i}"] = v
            for i, v in enumerate(f88):
                rec[f"f88_{i}"] = v
            for i, v in enumerate(f240):
                rec[f"f240_{i}"] = v
            records.append(rec)

        if len(records) % 300 == 0 and len(records) > 0:
            print(f"  [+] Extracted {len(records)} / {len(df_filtered)} files...")

    data_df = pd.DataFrame(records)
    label_encoder = LabelEncoder()
    data_df["label"] = label_encoder.fit_transform(data_df["class"])
    classes = label_encoder.classes_

    # Strict Leak-Free Split (Folds 1-8 Train, Folds 9-10 Test)
    train_df = data_df[data_df["fold"].isin(range(1, 9))]
    test_df = data_df[data_df["fold"].isin([9, 10])]
    y_train, y_test = train_df["label"], test_df["label"]

    cols_80 = [c for c in data_df.columns if c.startswith("f80_")]
    cols_88 = [c for c in data_df.columns if c.startswith("f88_")]
    cols_240 = [c for c in data_df.columns if c.startswith("f240_")]

    # Models
    rf_default = RandomForestClassifier(
        n_estimators=100, random_state=42, n_jobs=-1
    )
    rf_constrained = RandomForestClassifier(
        n_estimators=150,
        max_depth=15,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )

    experiments = [
        ("Exp 1: 80-dim Baseline", train_df[cols_80], test_df[cols_80], rf_default),
        (
            "Exp 2: 88-dim Spectral",
            train_df[cols_88],
            test_df[cols_88],
            rf_default,
        ),
        (
            "Exp 3: 240-dim Deltas",
            train_df[cols_240],
            test_df[cols_240],
            rf_default,
        ),
        (
            "Exp 4: 240-dim + Constrained RF",
            train_df[cols_240],
            test_df[cols_240],
            rf_constrained,
        ),
    ]

    results = []
    for name, X_tr, X_te, clf in experiments:
        clf.fit(X_tr, y_train)
        preds = clf.predict(X_te)
        acc = accuracy_score(y_test, preds) * 100
        recalls = recall_score(y_test, preds, average=None) * 100

        res = {"Experiment": name, "Overall Acc": f"{acc:.2f}%"}
        for cls_name, r in zip(classes, recalls):
            res[f"{cls_name} Recall"] = f"{r:.1f}%"
        results.append(res)

    res_df = pd.DataFrame(results)

    print("\n" + "=" * 95)
    print("ABLATION STUDY RESULTS (UN-AUGMENTED HELD-OUT TEST FOLDS 9–10)")
    print("=" * 95)
    print(res_df.to_string(index=False))
    print("=" * 95)


if __name__ == "__main__":
    main()