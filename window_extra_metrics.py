"""
window_extra_metrics.py
-----------------------
Computes comprehensive evaluation metrics for RF_C1.0_H100 and HGBC_C1.0_H100:
1. Confusion matrices (counts and row-normalized %) with per-class precision, recall, and F1.
2. Window-level accuracy with causal smoothing over all windows (k=1, 3, 5, 10) and last-window accuracy.
3. Accurate latency profiling (median of 200 repetitions) for feature extraction and inference.
4. Model size reporting matching Windows Explorer convention (1024 bytes/KB, 1024 KB/MB).

Inputs are built as raw NumPy arrays in means-first column order from feature_columns.json.
Outputs are saved to results/windowed/extra_metrics_C1.0.csv and extra_metrics_C1.0.txt.
"""

import os
import sys
import time
import json
import joblib
import librosa
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, classification_report)

# Paths
FEAT_CSV    = os.path.join("features", "windowed_C1.0_H100.csv")
FEAT_JSON   = os.path.join("models", "windowed", "feature_columns.json")
MODEL_DIR   = os.path.join("models", "windowed")
OUT_DIR     = os.path.join("results", "windowed")
OUT_CSV     = os.path.join(OUT_DIR, "extra_metrics_C1.0.csv")
OUT_TXT     = os.path.join(OUT_DIR, "extra_metrics_C1.0.txt")

os.makedirs(OUT_DIR, exist_ok=True)

# Audio feature parameters matching extract_window_features.py
SR = 16000
N_MFCC = 40
N_FFT = 2048
HOP_LEN = 512
C_SEC = 1.0


def compute_single_window_feature(audio_slice):
    """Compute 80-dim MFCC mean+std on raw audio slice in means-first order."""
    mfccs = librosa.feature.mfcc(y=audio_slice, sr=SR, n_mfcc=N_MFCC,
                                 n_fft=N_FFT, hop_length=HOP_LEN)
    means = np.mean(mfccs.T, axis=0)
    stds  = np.std(mfccs.T, axis=0)
    return np.hstack([means, stds]).reshape(1, -1)


def causal_smoothing_eval(test_df, probs, y_true, k_values=[1, 3, 5, 10]):
    """
    Evaluates causal smoothing across all windows and on last-window only.
    Smoothed prob at window t = mean(probs[max(0, t-k+1):t+1]).
    """
    test_df_copy = test_df.copy()
    test_df_copy["prob"] = list(probs)

    results = {}
    for k in k_values:
        all_preds = []
        all_trues = []
        last_preds = []
        last_trues = []

        for fname, grp in test_df_copy.groupby("slice_file_name"):
            grp_sorted = grp.sort_values("window_start_s").reset_index(drop=True)
            p_arr = np.stack(grp_sorted["prob"].to_numpy())
            y_arr = grp_sorted["label"].to_numpy()
            T = len(grp_sorted)

            for t in range(T):
                start_idx = max(0, t - k + 1)
                smoothed_p = np.mean(p_arr[start_idx : t + 1], axis=0)
                pred_label = np.argmax(smoothed_p)
                all_preds.append(pred_label)
                all_trues.append(y_arr[t])

                if t == T - 1:
                    last_preds.append(pred_label)
                    last_trues.append(y_arr[t])

        acc_all = accuracy_score(all_trues, all_preds)
        acc_last = accuracy_score(last_trues, last_preds)
        results[k] = {
            "all_window_acc": acc_all,
            "last_window_acc": acc_last,
            "n_clips": len(last_trues),
            "n_windows": len(all_trues)
        }
    return results


def measure_latencies(rf_model, hgbc_model, dummy_x, n_reps=200):
    """Measures latency of feature extraction and model inference (median over n_reps)."""
    dummy_audio = np.random.randn(int(SR * C_SEC)).astype(np.float32)

    # 1. Feature extraction
    for _ in range(10):  # Warmup
        compute_single_window_feature(dummy_audio)
    t_feat = []
    for _ in range(n_reps):
        t0 = time.perf_counter()
        compute_single_window_feature(dummy_audio)
        t_feat.append((time.perf_counter() - t0) * 1000.0)
    feat_latency = np.median(t_feat)

    # 2. RF default (n_jobs=-1)
    rf_model.n_jobs = -1
    for _ in range(10):
        rf_model.predict_proba(dummy_x)
    t_rf_def = []
    for _ in range(n_reps):
        t0 = time.perf_counter()
        rf_model.predict_proba(dummy_x)
        t_rf_def.append((time.perf_counter() - t0) * 1000.0)
    rf_def_latency = np.median(t_rf_def)

    # 3. RF single-threaded (n_jobs=1)
    rf_model.n_jobs = 1
    for _ in range(10):
        rf_model.predict_proba(dummy_x)
    t_rf_1 = []
    for _ in range(n_reps):
        t0 = time.perf_counter()
        rf_model.predict_proba(dummy_x)
        t_rf_1.append((time.perf_counter() - t0) * 1000.0)
    rf_1_latency = np.median(t_rf_1)

    # 4. HGBC
    for _ in range(10):
        hgbc_model.predict_proba(dummy_x)
    t_hgbc = []
    for _ in range(n_reps):
        t0 = time.perf_counter()
        hgbc_model.predict_proba(dummy_x)
        t_hgbc.append((time.perf_counter() - t0) * 1000.0)
    hgbc_latency = np.median(t_hgbc)

    return {
        "feat_ms": feat_latency,
        "rf_def_ms": rf_def_latency,
        "rf_1_ms": rf_1_latency,
        "hgbc_ms": hgbc_latency
    }


def main():
    print("=" * 80)
    print("WINDOW EXTRA METRICS (C=1.0s, H=100ms) - RF vs HGBC")
    print("=" * 80)

    # Load feature column definitions
    with open(FEAT_JSON, "r") as f:
        fc = json.load(f)
    feat_cols = fc["windowed_models"]["columns"]
    print(f"Loaded {len(feat_cols)} feature columns from {FEAT_JSON}")

    # Load test dataset
    df = pd.read_csv(FEAT_CSV)
    test_df = df[df["fold"].isin([9, 10])].copy()
    classes = sorted(test_df["class"].unique())
    le = LabelEncoder()
    le.fit(classes)
    test_df["label"] = le.transform(test_df["class"])

    print(f"Test instances: {len(test_df):,} windows across {len(test_df['slice_file_name'].unique())} clips")
    print(f"Classes ({len(classes)}): {classes}")

    # Convert to pure NumPy array in means-first column order
    X_test = test_df[feat_cols].to_numpy()
    y_test = test_df["label"].to_numpy()

    # Load models
    rf_path = os.path.join(MODEL_DIR, "RF_C1.0_H100.joblib")
    hgbc_path = os.path.join(MODEL_DIR, "HGBC_C1.0_H100.joblib")
    rf_model = joblib.load(rf_path)
    hgbc_model = joblib.load(hgbc_path)

    # 1. Model sizes
    def get_sizes(path):
        b = os.path.getsize(path)
        kb = b / 1024.0
        mb = kb / 1024.0
        return b, kb, mb

    rf_bytes, rf_kb, rf_mb = get_sizes(rf_path)
    hgbc_bytes, hgbc_kb, hgbc_mb = get_sizes(hgbc_path)

    txt_lines = []
    txt_lines.append("=" * 85)
    txt_lines.append("EXTRA METRICS REPORT: C=1.0s, H=100ms (Test Folds 9-10)")
    txt_lines.append("=" * 85)
    txt_lines.append("\n1. MODEL SIZES (Windows Explorer convention: 1 KB = 1024 B, 1 MB = 1024 KB):")
    txt_lines.append(f"  RF_C1.0_H100.joblib   : {rf_bytes:,} bytes | {rf_kb:,.2f} KB | {rf_mb:,.2f} MB")
    txt_lines.append(f"  HGBC_C1.0_H100.joblib : {hgbc_bytes:,} bytes | {hgbc_kb:,.2f} KB | {hgbc_mb:,.2f} MB")
    txt_lines.append(f"  Compression ratio     : HGBC is {rf_bytes / hgbc_bytes:.2f}x smaller than RF")

    print(txt_lines[-4])
    print(txt_lines[-3])
    print(txt_lines[-2])
    print(txt_lines[-1])

    # 2. Confusion Matrices & Per-Class Metrics
    models = [("RF_C1.0_H100", rf_model), ("HGBC_C1.0_H100", hgbc_model)]
    csv_rows = []

    for name, model in models:
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)
        acc = accuracy_score(y_test, preds)

        cm = confusion_matrix(y_test, preds, labels=range(len(classes)))
        cm_norm = cm.astype(float) / cm.sum(axis=1)[:, np.newaxis] * 100.0

        p, r, f1, s = precision_recall_fscore_support(y_test, preds, labels=range(len(classes)), zero_division=0)

        header = f"\n2. METRICS & CONFUSION MATRIX FOR {name} (Window Accuracy = {acc:.4f} / {acc*100:.2f}%):"
        txt_lines.append(header)
        print(header)

        # Per-class table
        txt_lines.append(f"{'Class':<20} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'Support':<8}")
        txt_lines.append("-" * 65)
        print(txt_lines[-2])
        print(txt_lines[-1])
        for i, cls in enumerate(classes):
            line = f"{cls:<20} | {p[i]:<10.4f} | {r[i]:<10.4f} | {f1[i]:<10.4f} | {s[i]:<8}"
            txt_lines.append(line)
            print(line)
            csv_rows.append({
                "model": name, "metric_type": "per_class", "class": cls,
                "precision": round(p[i], 4), "recall": round(r[i], 4), "f1": round(f1[i], 4), "support": int(s[i])
            })

        # Confusion Matrix Raw Counts
        cm_header_raw = "True \\ Pred"
        txt_lines.append("\n  Confusion Matrix (Raw Counts):")
        txt_lines.append("  " + f"{cm_header_raw:<18} " + " ".join([f"{c[:10]:>10}" for c in classes]))
        print(txt_lines[-2])
        print(txt_lines[-1])
        for i, cls in enumerate(classes):
            row_str = f"  {cls:<18} " + " ".join([f"{cm[i, j]:10d}" for j in range(len(classes))])
            txt_lines.append(row_str)
            print(row_str)

        # Confusion Matrix Row-Normalized (%)
        cm_header_pct = "True \\ Pred (%)"
        txt_lines.append("\n  Confusion Matrix (Row-Normalized %):")
        txt_lines.append("  " + f"{cm_header_pct:<18} " + " ".join([f"{c[:10]:>10}" for c in classes]))
        print(txt_lines[-2])
        print(txt_lines[-1])
        for i, cls in enumerate(classes):
            row_str = f"  {cls:<18} " + " ".join([f"{cm_norm[i, j]:9.2f}%" for j in range(len(classes))])
            txt_lines.append(row_str)
            print(row_str)

        # 3. Causal Smoothing Evaluation
        smooth_res = causal_smoothing_eval(test_df, probs, y_test, k_values=[1, 3, 5, 10])
        txt_lines.append(f"\n  Causal Smoothing Performance ({name}):")
        txt_lines.append(f"  {'Window Context (k)':<22} | {'All-Windows Acc (10,084)':<25} | {'Last-Window Acc (924 clips)':<25}")
        txt_lines.append("  " + "-" * 75)
        print(txt_lines[-2])
        print(txt_lines[-1])

        for k, v in smooth_res.items():
            label = "No smoothing (k=1)" if k == 1 else f"k = {k}"
            line = f"  {label:<22} | {v['all_window_acc']:.4f} ({v['all_window_acc']*100:.2f}%)       | {v['last_window_acc']:.4f} ({v['last_window_acc']*100:.2f}%)"
            txt_lines.append(line)
            print(line)
            csv_rows.append({
                "model": name, "metric_type": "causal_smoothing", "class": f"k={k}",
                "precision": None, "recall": None, "f1": None, "support": v["n_windows"],
                "all_window_acc": round(v["all_window_acc"], 4),
                "last_window_acc": round(v["last_window_acc"], 4)
            })

    # 4. Latency Measurements
    print("\nMeasuring execution latencies (200 repetitions each)...")
    latencies = measure_latencies(rf_model, hgbc_model, X_test[:1], n_reps=200)

    txt_lines.append("\n" + "=" * 85)
    txt_lines.append("3. TIMING & LATENCY PROFILING (Median of 200 repetitions on 1.0 s window / shape (1, 80)):")
    txt_lines.append("=" * 85)
    txt_lines.append(f"  Feature extraction per window (raw audio -> MFCC mean+std) : {latencies['feat_ms']:.3f} ms")
    txt_lines.append(f"  RF predict_proba (default n_jobs=-1, multi-process pool)   : {latencies['rf_def_ms']:.3f} ms")
    txt_lines.append(f"  RF predict_proba (n_jobs=1, single thread)                 : {latencies['rf_1_ms']:.3f} ms")
    txt_lines.append(f"  HGBC predict_proba                                         : {latencies['hgbc_ms']:.3f} ms")
    txt_lines.append("\n  Total Pipeline Latency (Extraction + Inference) vs 100 ms Hop Budget:")
    txt_lines.append(f"  - RF (n_jobs=1)  : {latencies['feat_ms'] + latencies['rf_1_ms']:.3f} ms  ({(latencies['feat_ms'] + latencies['rf_1_ms']) / 100.0 * 100:.1f}% of 100ms budget)")
    txt_lines.append(f"  - RF (n_jobs=-1) : {latencies['feat_ms'] + latencies['rf_def_ms']:.3f} ms  ({(latencies['feat_ms'] + latencies['rf_def_ms']) / 100.0 * 100:.1f}% of 100ms budget)")
    txt_lines.append(f"  - HGBC           : {latencies['feat_ms'] + latencies['hgbc_ms']:.3f} ms  ({(latencies['feat_ms'] + latencies['hgbc_ms']) / 100.0 * 100:.1f}% of 100ms budget)")

    for line in txt_lines[-10:]:
        print(line)

    for mode, lat in [("feat_extraction", latencies["feat_ms"]),
                      ("rf_njobs_neg1", latencies["rf_def_ms"]),
                      ("rf_njobs_1", latencies["rf_1_ms"]),
                      ("hgbc", latencies["hgbc_ms"])]:
        csv_rows.append({
            "model": mode, "metric_type": "latency_ms", "class": None,
            "precision": None, "recall": None, "f1": None, "support": None,
            "latency_median_ms": round(lat, 4)
        })

    # Save to files
    with open(OUT_TXT, "w") as f:
        f.write("\n".join(txt_lines) + "\n")
    print(f"\nWrote full metrics report -> {OUT_TXT}")

    df_out = pd.DataFrame(csv_rows)
    df_out.to_csv(OUT_CSV, index=False)
    print(f"Wrote metrics table CSV   -> {OUT_CSV}")


if __name__ == "__main__":
    main()
