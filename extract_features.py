"""
extract_features.py
-------------------
Phase 4 — Core Feature Extraction: 80-dimensional MFCC vector per clip.
(40 MFCC means + 40 MFCC standard deviations)
"""

import os
import librosa
import numpy as np
import pandas as pd

CSV_PATH = os.path.join("data", "UrbanSound8K", "metadata", "UrbanSound8K.csv")
AUDIO_DIR = os.path.join("data", "UrbanSound8K", "audio")
OUTPUT_CSV = os.path.join("features", "mfcc_features.csv")

TARGET_CATEGORIES = [
    "air_conditioner",
    "engine_idling",
    "jackhammer",
    "siren",
    "street_music",
]


def extract_file_features(filepath):
    try:
        y, sr = librosa.load(filepath, sr=16000, duration=2.0)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        mfcc_means = np.mean(mfccs.T, axis=0)
        mfcc_stds = np.std(mfccs.T, axis=0)
        return np.hstack([mfcc_means, mfcc_stds])
    except Exception as e:
        print(f"Error processing {filepath}: {e}")
        return None


def main():
    if not os.path.exists(CSV_PATH):
        print(f"Error: Could not find UrbanSound8K metadata at {CSV_PATH}")
        return

    df = pd.read_csv(CSV_PATH)
    df_filtered = df[df["class"].isin(TARGET_CATEGORIES)].copy()

    print("=" * 70)
    print(
        f"EXTRACTING 80-DIM MFCC FEATURES FOR {len(df_filtered)} AUDIO CLIPS"
    )
    print("=" * 70)

    os.makedirs("features", exist_ok=True)
    records = []

    for idx, row in df_filtered.iterrows():
        file_path = os.path.join(
            AUDIO_DIR, f"fold{row['fold']}", row["slice_file_name"]
        )
        features = extract_file_features(file_path)
        if features is not None:
            record = {
                "slice_file_name": row["slice_file_name"],
                "fold": int(row["fold"]),
                "class": row["class"],
            }
            for i in range(40):
                record[f"mfcc_mean_{i}"] = features[i]
                record[f"mfcc_std_{i}"] = features[40 + i]
            records.append(record)

        if len(records) % 250 == 0 and len(records) > 0:
            print(
                f"  [+] Processed {len(records)} / {len(df_filtered)} files..."
            )

    features_df = pd.DataFrame(records)
    features_df.to_csv(OUTPUT_CSV, index=False)

    print("\n" + "=" * 70)
    print(f"[✓] 80-DIM FEATURE EXTRACTION COMPLETE -> {OUTPUT_CSV}")
    print("=" * 70)


if __name__ == "__main__":
    main()