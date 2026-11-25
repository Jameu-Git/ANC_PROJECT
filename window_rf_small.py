"""
window_rf_small.py
------------------
Evaluates small Random Forest configurations for C=1.0s, H=100ms to find
models under 3 MB with strong CV accuracy.

Grid:
  n_estimators in {10, 20, 30, 50}
  (max_depth, min_samples_leaf) in {(12, 10), (16, 5), (20, 10)}
  random_state=42, n_jobs=1

Reuses data loading, split, and GroupKFold-8 CV protocol from window_rf_constrained.py.
Saves models ONLY if file size < 3 MB (1 MB = 1024 KB, 1 KB = 1024 bytes).
Appends reference rows from results/windowed/rf_constrained.csv:
  RF_unconstrained, RFc_20_10, HGBC_C1.0 (comparison).
Saves results to results/windowed/rf_small.csv and results/windowed/rf_small.txt.
"""

import os
import json
import time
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
REF_CSV     = os.path.join(RESULTS_DIR, "rf_constrained.csv")
OUT_CSV     = os.path.join(RESULTS_DIR, "rf_small.csv")
OUT_TXT     = os.path.join(RESULTS_DIR, "rf_small.txt")

SIZE_LIMIT_MB = 3.0
SIZE_LIMIT_BYTES = int(SIZE_LIMIT_MB * 1024 * 1024)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def measure_single_window_latency(clf, sample_x, n_reps=200):
    """Measures single-window predict_proba latency (ms) with n_jobs=1."""
    clf.n_jobs = 1
    for _ in range(10):
        clf.predict_proba(sample_x)
    times = []
    for _ in range(n_reps):
        t0 = time.perf_counter()
        clf.predict_proba(sample_x)
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def main():
    print("=" * 90, flush=True)
    print("SMALL RANDOM FOREST GRID EVALUATION (C=1.0s, H=100ms)", flush=True)
    print("=" * 90, flush=True)

    with open(FEAT_JSON, "r") as f:
        fc = json.load(f)
    feat_cols = fc["windowed_models"]["columns"]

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

    print(
        f"Train windows: {len(X_train):,} (Folds 1-8) | "
        f"Test windows: {len(X_test):,} (Folds 9-10)",
        flush=True,
    )

    gkf = GroupKFold(n_splits=8)
    n_est_list = [10, 20, 30, 50]
    depth_leaf_list = [(12, 10), (16, 5), (20, 10)]

    results = []
    x_single = X_test[:1]
    total_cfgs = len(n_est_list) * len(depth_leaf_list)
    idx = 0

    for n_est in n_est_list:
        for depth, leaf in depth_leaf_list:
            idx += 1
            name = f"RF_n{n_est}_d{depth}_l{leaf}"
            fname = f"RFsmall_n{n_est}_d{depth}_l{leaf}_C1.0_H100.joblib"
            final_path = os.path.join(MODEL_DIR, fname)
            tmp_path = os.path.join(MODEL_DIR, f"_tmp_{fname}")

            print(f"\n[{idx}/{total_cfgs}] Running {name} ...", flush=True)

            # GroupKFold-8 CV on Folds 1-8 (8 folds in parallel, RF n_jobs=1 -> no nesting)
            clf_cv = RandomForestClassifier(
                n_estimators=n_est, max_depth=depth, min_samples_leaf=leaf,
                random_state=42, n_jobs=1
            )
            t0 = time.time()
            cv_scores = cross_val_score(
                clf_cv, X_train, y_train, cv=gkf, groups=groups,
                scoring="accuracy", n_jobs=-1
            )
            cv_time = time.time() - t0
            cv_mean = float(cv_scores.mean())
            cv_std  = float(cv_scores.std())

            # Fit on full Folds 1-8
            clf = RandomForestClassifier(
                n_estimators=n_est, max_depth=depth, min_samples_leaf=leaf,
                random_state=42, n_jobs=1
            )
            clf.fit(X_train, y_train)

            # Check size via temporary dump; keep only if < 3 MB
            joblib.dump(clf, tmp_path)
            bytes_size = os.path.getsize(tmp_path)
            size_kb = bytes_size / 1024.0
            size_mb = size_kb / 1024.0
            saved = bytes_size < SIZE_LIMIT_BYTES
            if saved:
                os.replace(tmp_path, final_path)
            else:
                os.remove(tmp_path)

            # Latency (median of 200 reps, single window, n_jobs=1)
            infer_ms = measure_single_window_latency(clf, x_single, n_reps=200)

            # Evaluate test folds ONCE at the end
            y_pred = clf.predict(X_test)
            test_acc = float(accuracy_score(y_test, y_pred))
            recalls = recall_score(
                y_test, y_pred, labels=range(len(classes)),
                average=None, zero_division=0
            )

            status_str = f"SAVED -> {fname}" if saved else "NOT SAVED (>= 3 MB)"
            print(
                f"  CV={cv_mean:.4f}+/-{cv_std:.4f} ({cv_time:.1f}s) | "
                f"Test={test_acc:.4f} | Size={size_kb:,.1f} KB ({size_mb:.2f} MB) | "
                f"Lat={infer_ms:.3f} ms | {status_str}",
                flush=True,
            )

            res = {
                "model": name,
                "filename": fname if saved else "(not_saved_ge_3MB)",
                "saved": saved,
                "n_estimators": n_est,
                "max_depth": depth,
                "min_samples_leaf": leaf,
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

    # Append reference rows from rf_constrained.csv
    ref_df = pd.read_csv(REF_CSV)
    ref_targets = ["RF_unconstrained", "RFc_20_10", "HGBC_C1.0 (comparison)"]
    for ref_name in ref_targets:
        row = ref_df[ref_df["model"] == ref_name].iloc[0]
        res = {
            "model": ref_name,
            "filename": row["filename"],
            "saved": True,
            "n_estimators": 100 if "RF" in ref_name else None,
            "max_depth": 20 if ref_name == "RFc_20_10" else None,
            "min_samples_leaf": 10 if ref_name == "RFc_20_10" else (1 if "RF_unconstrained" in ref_name else None),
            "cv_mean": round(float(row["cv_mean"]), 6),
            "cv_std": round(float(row["cv_std"]), 6),
            "test_acc": round(float(row["test_acc"]), 6),
            "size_kb": round(float(row["size_kb"]), 2),
            "size_mb": round(float(row["size_mb"]), 2),
            "infer_ms": round(float(row["infer_ms"]), 3),
        }
        for c in classes:
            res[f"recall_{c}"] = round(float(row[f"recall_{c}"]), 4)
        results.append(res)

    res_df = pd.DataFrame(results)

    # Recommendation (choose by CV ONLY among grid configs under 3 MB)
    grid_df = res_df[res_df["model"].str.startswith("RF_n")].copy()
    under_3mb = grid_df[grid_df["saved"]].sort_values("cv_mean", ascending=False)
    ref_rf = res_df[res_df["model"] == "RF_unconstrained"].iloc[0]

    txt_lines = []
    txt_lines.append("SMALL RANDOM FOREST GRID EVALUATION (C=1.0s, H=100ms)")
    txt_lines.append("=" * 102)
    txt_lines.append("Size convention: Windows Explorer (1 KB = 1024 bytes, 1 MB = 1024 KB). Saved only if < 3.00 MB.")
    txt_lines.append("Inference latency: median of 200 predict_proba calls on (1, 80) NumPy array, n_jobs=1.")
    txt_lines.append("-" * 102)
    txt_lines.append(
        f"{'Model':<24} | {'CV Mean +/- Std':<18} | {'Test Acc':<8} | "
        f"{'Size (KB)':<10} | {'Size (MB)':<9} | {'Latency':<9} | {'Saved'}"
    )
    txt_lines.append("-" * 102)
    for _, r in res_df.iterrows():
        cv_str = f"{r['cv_mean']:.4f} +/- {r['cv_std']:.4f}"
        txt_lines.append(
            f"{r['model']:<24} | {cv_str:<18} | {r['test_acc']:<8.4f} | "
            f"{r['size_kb']:<10.2f} | {r['size_mb']:<9.2f} | {r['infer_ms']:<6.3f} ms | {r['saved']}"
        )

    txt_lines.append("\n" + "=" * 102)
    txt_lines.append("PER-CLASS TEST RECALL:")
    txt_lines.append("-" * 102)
    txt_lines.append(
        f"{'Model':<24} | {'air_cond':<9} | {'eng_idle':<9} | {'jackham':<9} | {'siren':<9} | {'street_mus':<10}"
    )
    txt_lines.append("-" * 102)
    for _, r in res_df.iterrows():
        txt_lines.append(
            f"{r['model']:<24} | {r['recall_air_conditioner']:<9.4f} | "
            f"{r['recall_engine_idling']:<9.4f} | {r['recall_jackhammer']:<9.4f} | "
            f"{r['recall_siren']:<9.4f} | {r['recall_street_music']:<10.4f}"
        )

    txt_lines.append("\n" + "=" * 102)
    txt_lines.append("RECOMMENDATION (selected by CV ONLY among configs < 3.00 MB):")
    txt_lines.append("=" * 102)
    if len(under_3mb) > 0:
        txt_lines.append("Configs under 3 MB:")
        for _, r in under_3mb.iterrows():
            txt_lines.append(
                f"  - {r['model']:<18}: Size={r['size_mb']:.2f} MB ({r['size_kb']:.1f} KB), "
                f"CV={r['cv_mean']:.4f}, Test={r['test_acc']:.4f}"
            )
        best = under_3mb.iloc[0]
        cv_diff_pp = (best["cv_mean"] - ref_rf["cv_mean"]) * 100.0
        within_1pt = best["cv_mean"] >= (ref_rf["cv_mean"] - 0.0100)
        txt_lines.append(f"\nBest CV under 3 MB : {best['model']}")
        txt_lines.append(
            f"  CV = {best['cv_mean']:.4f} +/- {best['cv_std']:.4f} "
            f"(delta vs RF_unconstrained = {cv_diff_pp:+.2f} pp; within 1.0 pp? {within_1pt})"
        )
        txt_lines.append(
            f"  Check Test Acc = {best['test_acc']:.4f} "
            f"(delta vs RF_unconstrained = {(best['test_acc'] - ref_rf['test_acc'])*100:+.2f} pp)"
        )
    else:
        txt_lines.append("No grid configurations were under 3.00 MB.")

    txt_lines.append("\nNote: Differences under about 1.5 percentage points are within seed/fold noise.")

    full_txt = "\n".join(txt_lines)
    print("\n" + full_txt, flush=True)

    res_df.to_csv(OUT_CSV, index=False)
    with open(OUT_TXT, "w") as f:
        f.write(full_txt + "\n")

    print(f"\nWrote CSV -> {OUT_CSV}", flush=True)
    print(f"Wrote TXT -> {OUT_TXT}", flush=True)


if __name__ == "__main__":
    main()
