"""
inspect_stream_inputs.py
------------------------
Read-only inspection before building the non-stationary test streams.
Prints only; writes no files and builds no streams.
"""

import json
import os

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

CSV_PATH = os.path.join("data", "UrbanSound8K", "metadata", "UrbanSound8K.csv")
AUDIO_DIR = os.path.join("data", "UrbanSound8K", "audio")
STATS_PATH = os.path.join("results", "optuna", "study_stats.json")
CLASSES = ["air_conditioner", "engine_idling", "jackhammer", "siren", "street_music"]
SR = 16000
N2 = 32000          # first 2 s at 16 kHz
FRAME = 1600        # 100 ms
RMS_MIN = 1e-3


def path_of(row):
    return os.path.join(AUDIO_DIR, f"fold{int(row['fold'])}", row["slice_file_name"])


def parity_test(df):
    print("\n=== [2] duration=2.0 vs no cap, first 32000 samples ===")
    df = df.copy()
    df["native_dur"] = [sf.info(path_of(r)).duration for _, r in df.iterrows()]
    d = df["native_dur"]
    print(f"5-class clips (all folds): {len(df)}; header duration max = {d.max():.6f} s")
    print(f"count > 4.0 s: {(d > 4.0).sum()}; == 4.0 s: {(d == 4.0).sum()}; >= 4.0 s: {(d >= 4.0).sum()}")

    pool = df[d > 4.0]
    label = "duration > 4.0 s"
    if len(pool) < 10:
        pool = df[d >= 4.0]
        label = "FALLBACK duration >= 4.0 s (fewer than 10 clips are > 4.0 s)"
    sample = pool.sample(n=min(10, len(pool)), random_state=42)
    print(f"pool: {label}; pool size {len(pool)}; sampled {len(sample)} (random_state=42)")
    print(f"{'file':<20}{'sr_nat':>7}{'ch':>3}{'len_2s':>8}{'len_full':>9}"
          f"{'maxdiff_32000':>15}{'n_diff':>8}{'first_diff':>11}  dtype")
    worst = 0.0
    for _, r in sample.iterrows():
        p = path_of(r)
        info = sf.info(p)
        a, _ = librosa.load(p, sr=SR, duration=2.0)   # ANC loading
        b, _ = librosa.load(p, sr=SR)                 # same, no cap
        n = min(N2, len(a), len(b))
        diff = np.abs(a[:n].astype(np.float64) - b[:n].astype(np.float64))
        nz = np.flatnonzero(diff)
        md = float(diff.max())
        worst = max(worst, md)
        first = int(nz[0]) if len(nz) else -1
        print(f"{r['slice_file_name']:<20}{info.samplerate:>7}{info.channels:>3}{len(a):>8}{len(b):>9}"
              f"{md:>15.3e}{len(nz):>8}{first:>11}  {a.dtype}/{b.dtype}")
    print(f"overall max abs difference over first 32000 samples: {worst:.6e}")


def tuning_files(df):
    print("\n=== [5] paths and tuning files ===")
    for p in (AUDIO_DIR, CSV_PATH, STATS_PATH):
        print(f"{os.path.abspath(p)}  exists={os.path.exists(p)}")
    with open(STATS_PATH, "r", encoding="utf-8") as f:
        stats = json.load(f)
    names = [n for c in stats for n in stats[c]["train_files"]]
    uniq = sorted(set(names))
    print(f"train_files entries: {len(names)}; unique: {len(uniq)}")
    rows = df[df["slice_file_name"].isin(uniq)]
    print(f"matched metadata rows: {len(rows)}")
    counts = rows.groupby("fold").size().reindex(range(1, 11), fill_value=0)
    print("per fold: " + ", ".join(f"{k}:{v}" for k, v in counts.items()))
    missing = [path_of(r) for _, r in rows.iterrows() if not os.path.exists(path_of(r))]
    print(f"tuning audio files missing on disk: {len(missing)}")
    return set(uniq)


def eligibility(df, tuning):
    print("\n=== [6] eligibility, folds 9-10, librosa.load(sr=16000), no cap ===")
    sub = df[df["fold"].isin([9, 10])]
    audio = {}
    for _, r in sub.iterrows():
        y, _ = librosa.load(path_of(r), sr=SR)
        audio[r["slice_file_name"]] = y
    lens = np.array([len(y) for y in audio.values()])
    print(f"loaded clips: {len(audio)}; length min {lens.min()}, max {lens.max()}; "
          f">=64000: {(lens >= 64000).sum()}; 63900..63999: {((lens >= 63900) & (lens < 64000)).sum()}; "
          f">=48000: {(lens >= 48000).sum()}")

    for t_seg in (4.0, 3.0):
        need = int(t_seg * SR)
        n_frames = need // FRAME
        print(f"\nT_SEG = {t_seg} s (need {need} samples; {n_frames} frames; silent frame RMS < {RMS_MIN})")
        print(f"{'class':<18}{'total':>6}{'tuning':>8}{'length':>8}{'silence':>9}{'eligible':>10}{'fsID':>6}")
        for cls in CLASSES:
            rows = sub[sub["class"] == cls]
            n_tune = n_len = n_sil = 0
            ok_ids = []
            n_ok = 0
            for _, r in rows.iterrows():
                name = r["slice_file_name"]
                if name in tuning:
                    n_tune += 1
                    continue
                y = audio[name]
                if len(y) < need:
                    n_len += 1
                    continue
                frames = y[:need].astype(np.float64).reshape(n_frames, FRAME)
                silent = int((np.sqrt(np.mean(frames ** 2, axis=1)) < RMS_MIN).sum())
                if silent * 10 > n_frames:      # more than 10 %
                    n_sil += 1
                    continue
                n_ok += 1
                ok_ids.append(r["fsID"])
            print(f"{cls:<18}{len(rows):>6}{n_tune:>8}{n_len:>8}{n_sil:>9}{n_ok:>10}{len(set(ok_ids)):>6}")


def main():
    df = pd.read_csv(CSV_PATH)
    df = df[df["class"].isin(CLASSES)].reset_index(drop=True)
    parity_test(df)
    tuning = tuning_files(df)
    eligibility(df, tuning)


if __name__ == "__main__":
    main()
