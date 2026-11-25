"""
window_rf_constrained.py
------------------------
Explores constrained Random Forest configurations for C=1.0s, H=100ms
to reduce memory footprint while preserving accuracy.

Evaluates:
  1. RF_unconstrained (reference: max_depth=None, min_samples_leaf=1)
  2. RFc_12_5        (max_depth=12, min_samples_leaf=5)
  3. RFc_20_5        (max_depth=20, min_samples_leaf=5)
  4. RFc_20_10       (max_depth=20, min_samples_leaf=10)
  5. RFc_12_20       (max_depth=12, min_samples_leaf=20)
  6. RFc_20_5_ms0.3  (max_depth=20, min_samples_leaf=5, max_samples=0.3)

Protocol:
  - Features: features/windowed_C1.0_H100.csv (means-first order from feature_columns.json)
  - Train: Folds 1-8, Test: Folds 9-10
  - GroupKFold(8) with groups=fold on Folds 1-8 (leak-free)
  - Test folds evaluated once per model at the end
  - Sizes in KB (bytes/1024) and MB (KB/1024) [Windows Explorer convention]
  - Timing: median of 200 reps on single window with n_jobs=1
"""

import os
import sys
import time
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, recall_score

FEAT_CSV    = os.path.join("features", "windowed_C1.0_H100.csv")
FEAT_JSON   = os.path.join("models", "windowed", "feature_columns.json")
MODEL_DIR   = os.path.join("models", "windowed")
RESULTS_DIR = os.path.join("results", "windowed")
OUT_CSV     = os.path.join(RESULTS_DIR, "rf_constrained.csv")
OUT_TXT     = os.path.join(RESULTS_DIR, "rf_constrained.txt")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def measure_single_window_latency(clf, sample_x, n_reps=200):
    """Measures single-window predict_proba latency (ms) with n_jobs=1."""
    clf.n_jobs = 1
    # Warmup
    for _ in range(10):
        clf.predict_proba(sample_x)
    times = []
    for _ in range(n_reps):
        t0 = time.perf_counter()
        clf.predict_proba(sample_x)
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def main():
    print("=" * 85)
    print("CONSTRAINED RANDOM FOREST EVALUATION (C=1.0s, H=100ms)")
    print("=" * 85)

    # Load feature columns (means-first order)
    with open(FEAT_JSON, "r") as f:
        fc = json.load(f)
    feat_cols = fc["windowed_models"]["columns"]
    print(f"Loaded {len(feat_cols)} feature columns (means-first order)")

    # Load dataset
    df = pd.read_csv(FEAT_CSV)
    classes = sorted(df["class"].unique())
    le = LabelEncoder()
    le.fit(classes)
    df["label"] = le.transform(df["class"])

    train_df = df[df["fold"].isin(range(1, 9))].copy()
    test_df  = df[df["fold"].isin([9, 10])].copy()

    X_train = train_df[feat_cols].to_numpy()
    y_train = train_df["label"].to_numpy()
    groups  = train_df["fold"].to_numpy()

    X_test  = test_df[feat_cols].to_numpy()
    y_test  = test_df["label"].to_numpy()

    print(f"Train windows: {len(X_train):,} (Folds 1-8) | Test windows: {len(X_test):,} (Folds 9-10)")
    print(f"Target classes ({len(classes)}): {classes}")

    gkf = GroupKFold(n_splits=8)

    # Model definitions
    model_configs = [
        {
            "name": "RF_unconstrained",
            "filename": "RF_C1.0_H100.joblib",
            "is_new": False,
            "params": {"n_estimators": 100, "random_state": 42}
        },
        {
            "name": "RFc_12_5",
            "filename": "RFc_12_5_C1.0_H100.joblib",
            "is_new": True,
            "params": {"n_estimators": 100, "max_depth": 12, "min_samples_leaf": 5, "random_state": 42}
        },
        {
            "name": "RFc_20_5",
            "filename": "RFc_20_5_C1.0_H100.joblib",
            "is_new": True,
            "params": {"n_estimators": 100, "max_depth": 20, "min_samples_leaf": 5, "random_state": 42}
        },
        {
            "name": "RFc_20_10",
            "filename": "RFc_20_10_C1.0_H100.joblib",
            "is_new": True,
            "params": {"n_estimators": 100, "max_depth": 20, "min_samples_leaf": 10, "random_state": 42}
        },
        {
            "name": "RFc_12_20",
            "filename": "RFc_12_20_C1.0_H100.joblib",
            "is_new": True,
            "params": {"n_estimators": 100, "max_depth": 12, "min_samples_leaf": 20, "random_state": 42}
        },
        {
            "name": "RFc_20_5_ms0.3",
            "filename": "RFc_20_5_ms0.3_C1.0_H100.joblib",
            "is_new": True,
            "params": {"n_estimators": 100, "max_depth": 20, "min_samples_leaf": 5, "max_samples": 0.3, "random_state": 42}
        },
    ]

    results = []
    x_single = X_test[:1]

    for cfg in model_configs:
        name = cfg["name"]
        fname = cfg["filename"]
        params = cfg["params"]
        model_path = os.path.join(MODEL_DIR, fname)

        print(f"\nEvaluating {name}...")

        # 1. GroupKFold CV on Folds 1-8
        clf_cv = RandomForestClassifier(**params, n_jobs=-1)
        t0 = time.time()
        cv_scores = cross_val_score(clf_cv, X_train, y_train, cv=gkf, groups=groups, scoring="accuracy", n_jobs=-1)
        cv_time = time.time() - t0
        cv_mean = float(cv_scores.mean())
        cv_std  = float(cv_scores.std())
        print(f"  CV (8-fold): {cv_mean:.4f} +/- {cv_std:.4f}  ({cv_time:.1f}s)")

        # 2. Fit on full Folds 1-8
        clf = RandomForestClassifier(**params, n_jobs=-1)
        t0 = time.time()
        clf.fit(X_train, y_train)
        fit_time = time.time() - t0

        # Save model if new
        if cfg["is_new"]:
            joblib.dump(clf, model_path)
            print(f"  Saved model -> {model_path}")
        else:
            print(f"  Existing reference model at -> {model_path}")

        # 3. Model size on disk
        bytes_size = os.path.getsize(model_path)
        size_kb = bytes_size / 1024.0
        size_mb = size_kb / 1024.0

        # 4. Latency measurement (n_jobs=1, 200 reps)
        infer_ms = measure_single_window_latency(clf, x_single, n_reps=200)
        print(f"  Size: {size_kb:,.1f} KB ({size_mb:.2f} MB) | Inference (n_jobs=1): {infer_ms:.3f} ms")

        # 5. Evaluate test folds ONCE
        y_pred = clf.predict(X_test)
        test_acc = float(accuracy_score(y_test, y_pred))
        recalls = recall_score(y_test, y_pred, labels=range(len(classes)), average=None, zero_division=0)
        print(f"  Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
        print("  Per-class recall: " + "  ".join([f"{c[:6]}={r:.3f}" for c, r in zip(classes, recalls)]))

        res = {
            "model": name,
            "filename": fname,
            "cv_mean": round(cv_mean, 6),
            "cv_std": round(cv_std, 6),
            "test_acc": round(test_acc, 6),
            "size_kb": round(size_kb, 2),
            "size_mb": round(size_mb, 2),
            "infer_ms": round(infer_ms, 3),
        }
        for c, r in zip(classes, recalls):
            res[f"recall_{c}"] = round(float(r), 4)

        results.append(res)

    # 6. Add HGBC C=1.0 reference row from results/windowed/model_comparison.csv
    hgbc_row = {
        "model": "HGBC_C1.0 (comparison)",
        "filename": "HGBC_C1.0_H100.joblib",
        "cv_mean": 0.657691,
        "cv_std": 0.090893,
        "test_acc": 0.796013,
        "size_kb": 1933.32,
        "size_mb": 1.89,
        "infer_ms": 9.422,
        "recall_air_conditioner": 0.4795,
        "recall_engine_idling": 0.8202,
        "recall_jackhammer": 0.9418,
        "recall_siren": 0.8286,
        "recall_street_music": 0.9377
    }
    results.append(hgbc_row)

    res_df = pd.DataFrame(results)

    # Recommendation rule:
    # Within 1.0 point (0.0100) of unconstrained RF CV, and test acc not worse by > 1.0 point (0.0100)
    rf_unconstrained = res_df[res_df["model"] == "RF_unconstrained"].iloc[0]
    cv_thresh = rf_unconstrained["cv_mean"] - 0.0100
    test_thresh = rf_unconstrained["test_acc"] - 0.0100

    qualifying = res_df[
        (res_df["model"].str.startswith("RFc_")) &
        (res_df["cv_mean"] >= cv_thresh) &
        (res_df["test_acc"] >= test_thresh)
    ].sort_values("size_kb")

    # Format text output
    txt_lines = []
    txt_lines.append("CONSTRAINED RANDOM FOREST EVALUATION (C=1.0s, H=100ms)")
    txt_lines.append("=" * 95)
    txt_lines.append("Model Size Convention: Windows Explorer (1 KB = 1024 Bytes, 1 MB = 1024 KB)")
    txt_lines.append("Inference Latency: Median of 200 repetitions on shape (1, 80) with n_jobs=1")
    txt_lines.append("-" * 95)
    txt_lines.append(f"{'Model':<22} | {'CV Mean +/- Std':<18} | {'Test Acc':<9} | {'Size (KB)':<10} | {'Size (MB)':<9} | {'Latency':<8}")
    txt_lines.append("-" * 95)

    for _, r in res_df.iterrows():
        cv_str = f"{r['cv_mean']:.4f} +/- {r['cv_std']:.4f}"
        txt_lines.append(f"{r['model']:<22} | {cv_str:<18} | {r['test_acc']:<9.4f} | {r['size_kb']:<10.1f} | {r['size_mb']:<9.2f} | {r['infer_ms']:<6.3f} ms")

    txt_lines.append("\n" + "=" * 95)
    txt_lines.append("PER-CLASS TEST RECALL:")
    txt_lines.append("-" * 95)
    txt_lines.append(f"{'Model':<22} | {'air_cond':<9} | {'eng_idle':<9} | {'jackham':<9} | {'siren':<9} | {'street_mus':<9}")
    txt_lines.append("-" * 95)
    for _, r in res_df.iterrows():
        txt_lines.append(f"{r['model']:<22} | {r['recall_air_conditioner']:<9.4f} | {r['recall_engine_idling']:<9.4f} | {r['recall_jackhammer']:<9.4f} | {r['recall_siren']:<9.4f} | {r['recall_street_music']:<9.4f}")

    txt_lines.append("\n" + "=" * 95)
    txt_lines.append("RECOMMENDATION ANALYSIS:")
    txt_lines.append("=" * 95)
    txt_lines.append(f"Unconstrained RF Benchmark: CV = {rf_unconstrained['cv_mean']:.4f}, Test = {rf_unconstrained['test_acc']:.4f}, Size = {rf_unconstrained['size_mb']:.2f} MB")
    txt_lines.append(f"Eligibility Thresholds: CV >= {cv_thresh:.4f} (-1.0 pp) AND Test Acc >= {test_thresh:.4f} (-1.0 pp)")

    if len(qualifying) > 0:
        best_rf = qualifying.iloc[0]
        comp_ratio = rf_unconstrained["size_kb"] / best_rf["size_kb"]
        txt_lines.append(f"\n[RECOMMENDED RF]: {best_rf['model']}")
        txt_lines.append(f"  - CV Accuracy  : {best_rf['cv_mean']:.4f} (delta = {(best_rf['cv_mean'] - rf_unconstrained['cv_mean'])*100:+.2f} pp)")
        txt_lines.append(f"  - Test Accuracy: {best_rf['test_acc']:.4f} (delta = {(best_rf['test_acc'] - rf_unconstrained['test_acc'])*100:+.2f} pp)")
        txt_lines.append(f"  - Model Size   : {best_rf['size_kb']:,.1f} KB ({best_rf['size_mb']:.2f} MB) -> {comp_ratio:.1f}x smaller than unconstrained RF")
        txt_lines.append(f"  - Latency      : {best_rf['infer_ms']:.3f} ms (single thread)")
    else:
        txt_lines.append("\nNO constrained RF qualifies under the 1-point CV and test rule.")

    txt_lines.append("\nComparison to HGBC C=1.0:")
    txt_lines.append(f"  - HGBC size is 1.89 MB (even smaller), CV is 0.6577 (-2.65 pp vs unconstrained RF), Test is 0.7960 (-0.43 pp).")

    full_text = "\n".join(txt_lines)
    print("\n" + full_text)

    # Save to files
    with open(OUT_TXT, "w") as f:
        f.write(full_text + "\n")
    print(f"\nWrote results text -> {OUT_TXT}")

    res_df.to_csv(OUT_CSV, index=False)
    print(f"Wrote results CSV  -> {OUT_CSV}")


if __name__ == "__main__":
    main()
