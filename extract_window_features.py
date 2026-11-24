"""
extract_window_features.py
--------------------------
Task 1: Windowed MFCC feature extraction for Phase 5 pipeline evaluation.

Phase 4 recipe (matched exactly):
  sr=16000, n_mfcc=40, librosa defaults (n_fft=2048, hop_length=512)
  Feature: 40 MFCC means + 40 MFCC stds = 80-dim vector
  Computed on raw audio slice directly (not by slicing precomputed matrix)

Sliding window: length C seconds, hop H ms (default C=1.0s, H=100ms)
Clips shorter than C are SKIPPED (not padded).
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import librosa

# ── Paths ────────────────────────────────────────────────────────────────────
CSV_PATH  = os.path.join("data", "UrbanSound8K", "metadata", "UrbanSound8K.csv")
AUDIO_DIR = os.path.join("data", "UrbanSound8K", "audio")
FEAT_DIR  = "features"

# ── Phase 4 feature constants (DO NOT CHANGE) ────────────────────────────────
SR        = 16000
CLIP_DUR  = 2.0        # Phase 4 loads up to 2 s
N_MFCC    = 40         # Phase 4 uses n_mfcc=40
# librosa defaults (Phase 4 passes no n_fft or hop_length -> librosa defaults)
N_FFT     = 2048
HOP_LEN   = 512

TARGET_CATEGORIES = [
    "air_conditioner",
    "engine_idling",
    "jackhammer",
    "siren",
    "street_music",
]

# ── Windowing config ─────────────────────────────────────────────────────────
WINDOW_CONFIGS = [
    {"C": 0.5,  "H": 0.1},
    {"C": 1.0,  "H": 0.1},
    {"C": 2.0,  "H": 0.1},
]

# ── Low-RMS threshold for reporting (not filtering) ───────────────────────────
LOW_RMS_THRESHOLD = 0.001


def compute_window_feature(audio_slice):
    """Compute 80-dim MFCC mean+std on raw audio slice (Phase 4 recipe)."""
    mfccs = librosa.feature.mfcc(y=audio_slice, sr=SR, n_mfcc=N_MFCC,
                                  n_fft=N_FFT, hop_length=HOP_LEN)
    means = np.mean(mfccs.T, axis=0)
    stds  = np.std(mfccs.T, axis=0)
    return np.hstack([means, stds])


def process_one_config(df_filtered, C, H, run_label=""):
    """Extract windowed features for a single (C, H) config."""
    C_samples = int(C * SR)
    H_samples = int(H * SR)

    records        = []
    skipped_clips  = []   # (filename, fold, cls, reason)
    failed_windows = []   # (filename, window_start, error)

    total_clips = len(df_filtered)
    t0 = time.time()

    for i, (_, row) in enumerate(df_filtered.iterrows()):
        fname = row["slice_file_name"]
        fold  = int(row["fold"])
        cls   = row["class"]
        fpath = os.path.join(AUDIO_DIR, f"fold{fold}", fname)

        if not os.path.exists(fpath):
            skipped_clips.append((fname, fold, cls, "file_not_found"))
            continue

        try:
            # Load once per clip (Phase 4 recipe: sr=16000, duration=2.0)
            y, _ = librosa.load(fpath, sr=SR, duration=CLIP_DUR)
        except Exception as e:
            skipped_clips.append((fname, fold, cls, f"load_error:{e}"))
            continue

        n_samples = len(y)
        if n_samples < C_samples:
            skipped_clips.append((fname, fold, cls,
                                   f"too_short:{n_samples/SR:.3f}s<{C}s"))
            continue

        # Slide windows
        starts = range(0, n_samples - C_samples + 1, H_samples)
        for ws in starts:
            we = ws + C_samples
            slc = y[ws:we]
            rms = float(np.sqrt(np.mean(slc ** 2)))
            try:
                feat = compute_window_feature(slc)
                rec = {
                    "slice_file_name": fname,
                    "fold": fold,
                    "class": cls,
                    "window_start_s": round(ws / SR, 4),
                    "window_rms": round(rms, 6),
                }
                for fi in range(40):
                    rec[f"mfcc_mean_{fi}"] = feat[fi]
                    rec[f"mfcc_std_{fi}"]  = feat[40 + fi]
                records.append(rec)
            except Exception as e:
                failed_windows.append((fname, ws / SR, str(e)))

        # Timing estimate from first fold
        if run_label == "fold1_estimate" and i >= 0:
            # only used when called in estimation mode
            pass

    elapsed = time.time() - t0
    return records, skipped_clips, failed_windows, elapsed


def print_summary(df_wins, C, H, skipped_clips):
    """Print window counts per fold/class."""
    tag = f"C={C}s H={int(H*1000)}ms"
    print(f"\n{'='*70}")
    print(f"  WINDOW COUNTS  [{tag}]")
    print(f"{'='*70}")

    # Per class
    cc = df_wins.groupby("class").size()
    print("\nPer class:")
    for cls, cnt in cc.items():
        print(f"  {cls:<20}: {cnt:6d} windows")

    # Per fold
    fc = df_wins.groupby("fold").size()
    print("\nPer fold:")
    for fold, cnt in fc.items():
        print(f"  Fold {fold:2d}: {cnt:6d} windows")

    # Per class × fold pivot
    pivot = df_wins.groupby(["class", "fold"]).size().unstack(fill_value=0)
    print(f"\nPer class × fold:\n{pivot.to_string()}")

    # Skipped clips
    skip_df = pd.DataFrame(skipped_clips,
                            columns=["filename", "fold", "class", "reason"])
    if len(skip_df):
        print(f"\nSkipped clips ({len(skip_df)} total):")
        by_cls = skip_df.groupby("class").size()
        for cls, cnt in by_cls.items():
            print(f"  {cls:<20}: {cnt} skipped")
        by_fold = skip_df.groupby("fold").size()
        for fold, cnt in by_fold.items():
            print(f"  Fold {fold:2d}: {cnt} skipped")
        # Show reason sample
        for reason, grp in skip_df.groupby("reason"):
            print(f"  Reason '{reason}': {len(grp)} clips")
    else:
        print("\n  No clips skipped.")

    # Low-RMS fraction per class
    print(f"\nLow-RMS fraction (RMS < {LOW_RMS_THRESHOLD}) per class:")
    for cls in TARGET_CATEGORIES:
        sub = df_wins[df_wins["class"] == cls]
        if len(sub):
            frac = (sub["window_rms"] < LOW_RMS_THRESHOLD).sum() / len(sub)
            print(f"  {cls:<20}: {frac:.3%} low-RMS windows")


def main():
    os.makedirs(FEAT_DIR, exist_ok=True)

    if not os.path.exists(CSV_PATH):
        print(f"Error: Metadata CSV not found at {CSV_PATH}")
        sys.exit(1)

    df = pd.read_csv(CSV_PATH)
    df_filtered = df[df["class"].isin(TARGET_CATEGORIES)].copy()
    print(f"Total clips in 5 classes: {len(df_filtered)}")

    for cfg in WINDOW_CONFIGS:
        C = cfg["C"]
        H = cfg["H"]
        tag = f"C{C}_H{int(H*1000)}"
        out_path = os.path.join(FEAT_DIR, f"windowed_{tag}.csv")

        print(f"\n{'#'*70}")
        print(f"# Processing config: C={C}s, H={int(H*1000)}ms")
        print(f"{'#'*70}")

        # ── Timing estimate on fold 1 only ──────────────────────────────────
        df_fold1 = df_filtered[df_filtered["fold"] == 1]
        print(f"\n  Timing estimate using Fold 1 ({len(df_fold1)} clips)...")
        _, sk1, fw1, t_fold1 = process_one_config(df_fold1, C, H, "fold1_estimate")
        clips_per_fold_avg = len(df_filtered) / 10.0
        estimated_total_s  = t_fold1 * (len(df_filtered) / max(len(df_fold1), 1))
        print(f"  Fold 1 done in {t_fold1:.1f}s  →  estimated full run: "
              f"~{estimated_total_s/60:.1f} min ({estimated_total_s:.0f}s)")

        # ── Full run ────────────────────────────────────────────────────────
        print(f"\n  Running full extraction...")
        t_start = time.time()
        records, skipped_clips, failed_windows, _ = process_one_config(
            df_filtered, C, H)
        t_total = time.time() - t_start
        print(f"  Full run completed in {t_total:.1f}s")

        if failed_windows:
            print(f"  WARNING: {len(failed_windows)} window(s) failed during "
                  f"feature computation.")

        df_wins = pd.DataFrame(records)
        df_wins.to_csv(out_path, index=False)
        print(f"  Saved → {out_path}  ({len(df_wins):,} windows)")

        print_summary(df_wins, C, H, skipped_clips)

    print(f"\n{'='*70}")
    print("EXTRACTION COMPLETE")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
