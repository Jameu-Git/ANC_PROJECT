"""
extract_augmented_features.py
-----------------------------
Phase 4: Balanced Training-Set Data Augmentation Across All 5 Classes.

Extracts Delta + Delta-Delta MFCC features (240-dim vector).
Applies 2x targeted augmentation (Pitch Shift, Time Stretch + Noise)
EQUALLY across ALL 5 categories in Folds 1-8 (Training Set). 
Folds 9-10 remain strictly untouched.
"""

import os
import librosa
import numpy as np
import pandas as pd

# Paths and Configuration
CSV_PATH = os.path.join("data", "UrbanSound8K", "metadata", "UrbanSound8K.csv")
AUDIO_DIR = os.path.join("data", "UrbanSound8K", "audio")
OUTPUT_CSV = os.path.join("features", "mfcc_features_augmented.csv")

TARGET_CATEGORIES = [
    "air_conditioner",
    "engine_idling",
    "jackhammer",
    "siren",
    "street_music",
]


def extract_delta_features(y, sr=16000):
    """Computes Base + Delta + Delta-Delta MFCC summary features (240 dimensions)."""
    try:
        # Base MFCCs (40 coefficients)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        # 1st Derivative (Speed of temporal change)
        mfcc_delta = librosa.feature.delta(mfcc)
        # 2nd Derivative (Acceleration of temporal change)
        mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

        return np.hstack(
            [
                np.mean(mfcc.T, axis=0),
                np.std(mfcc.T, axis=0),
                np.mean(mfcc_delta.T, axis=0),
                np.std(mfcc_delta.T, axis=0),
                np.mean(mfcc_delta2.T, axis=0),
                np.std(mfcc_delta2.T, axis=0),
            ]
        )
    except Exception:
        return None


def generate_augmented_audio(y, sr=16000):
    """Generates 2 synthetic variations per audio clip."""
    aug_clips = []

    # Variation 1: Mild pitch shift (+1.0 semitone)
    y_pitch = librosa.effects.pitch_shift(y=y, sr=sr, n_steps=1.0)
    aug_clips.append(y_pitch)

    # Variation 2: Time stretch (1.05x speed) + low-level white noise
    y_fast = librosa.effects.time_stretch(y=y, rate=1.05)
    y_fast = y_fast[: len(y)]  # Maintain original sample length
    noise = np.random.normal(0, 0.003, len(y_fast))
    y_noisy = y_fast + noise
    aug_clips.append(y_noisy)

    return aug_clips


def main():
    if not os.path.exists(CSV_PATH):
        print(f"Error: Could not find UrbanSound8K metadata at {CSV_PATH}")
        return

    df = pd.read_csv(CSV_PATH)
    df_filtered = df[df["class"].isin(TARGET_CATEGORIES)].copy()

    print("=" * 75)
    print("PHASE 4: BALANCED DATA AUGMENTATION (ALL 5 CLASSES, TRAIN FOLDS 1–8 ONLY)")
    print("=" * 75)

    records = []
    aug_counts = {c: 0 for c in TARGET_CATEGORIES}

    for idx, row in df_filtered.iterrows():
        file_path = os.path.join(
            AUDIO_DIR, f"fold{row['fold']}", row["slice_file_name"]
        )
        fold = int(row["fold"])
        cls = row["class"]

        try:
            y, sr = librosa.load(file_path, sr=16000, duration=2.0)
        except Exception:
            continue

        # 1. Original audio sample
        orig_feats = extract_delta_features(y, sr=sr)
        if orig_feats is not None:
            rec = {"fold": fold, "class": cls, "is_augmented": False}
            for i, v in enumerate(orig_feats):
                rec[f"f_{i}"] = v
            records.append(rec)

        # 2. BALANCED AUGMENTATION: Folds 1-8 across ALL 5 classes
        if fold in range(1, 9):
            augmented_versions = generate_augmented_audio(y, sr=sr)
            for aug_y in augmented_versions:
                aug_feats = extract_delta_features(aug_y, sr=sr)
                if aug_feats is not None:
                    aug_rec = {"fold": fold, "class": cls, "is_augmented": True}
                    for i, v in enumerate(aug_feats):
                        aug_rec[f"f_{i}"] = v
                    records.append(aug_rec)
                    aug_counts[cls] += 1

        if len(records) % 500 == 0 and len(records) > 0:
            print(f"  [+] Extracted {len(records)} feature vectors...")

    augmented_df = pd.DataFrame(records)
    os.makedirs("features", exist_ok=True)
    augmented_df.to_csv(OUTPUT_CSV, index=False)

    print("\n" + "=" * 75)
    print("[✓] BALANCED FEATURE EXTRACTION & AUGMENTATION COMPLETE!")
    print(f"    Total Feature Vectors Saved : {len(augmented_df)}")
    print("    Synthetic Samples Added per Category:")
    for cat, count in aug_counts.items():
        print(f"      - {cat:<18}: +{count}")
    print(f"    Output Path                : {OUTPUT_CSV}")
    print("=" * 75)


if __name__ == "__main__":
    main()