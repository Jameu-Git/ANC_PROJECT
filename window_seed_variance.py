"""
window_seed_variance.py
-----------------------
Diagnostic script to measure Random Forest and HGBC variance across random
seeds and feature column orders (interleaved vs means-first).

1. Retrains RF(n_estimators=100) on mfcc_features.csv restricted to the 3,878
   train / 905 test clips present in windowed_C2.0_H100.csv across seeds
   {0, 1, 2, 3, 4, 42} for both interleaved and means-first column orders.
2. Prints and compares RF hyperparameters from classifier.pkl (classifier.py)
   and RF_C2.0_H100.joblib (window_model_comparison.py).
3. Trains unconstrained RF and HGBC on windowed_C1.0_H100.csv (means-first)
   across 5 seeds {0, 1, 2, 3, 4} and reports test window accuracy mean +/- std.

Saves results to results/windowed/seed_variance.csv and .txt.
"""

import os
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, recall_score

MFCC_CSV   = os.path.join("features", "mfcc_features.csv")
WIN_C2_CSV = os.path.join("features", "windowed_C2.0_H100.csv")
WIN_C1_CSV = os.path.join("features", "windowed_C1.0_H100.csv")
FEAT_JSON  = os.path.join("models", "windowed", "feature_columns.json")

OLD_MODEL_PATH = os.path.join("models", "classifier.pkl")
C2_RF_PATH     = os.path.join("models", "windowed", "RF_C2.0_H100.joblib")

OUT_DIR = os.path.join("results", "windowed")
OUT_CSV = os.path.join(OUT_DIR, "seed_variance.csv")
OUT_TXT = os.path.join(OUT_DIR, "seed_variance.txt")

os.makedirs(OUT_DIR, exist_ok=True)


def main():
    lines = []
    csv_rows = []

    def log(msg=""):
        print(msg)
        lines.append(msg)

    with open(FEAT_JSON, "r") as f:
        fc = json.load(f)
    interleaved_cols = fc["old_clip_model"]["columns"]
    means_first_cols = fc["windowed_models"]["columns"]

    # ── Part 1: 3,878 train / 905 test clips on mfcc_features.csv ────────────
    log("=" * 85)
    log("PART 1: SEED & COLUMN-ORDER VARIANCE (mfcc_features.csv on C=2.0 common clips)")
    log("=" * 85)

    df_mfcc = pd.read_csv(MFCC_CSV)
    df_c2   = pd.read_csv(WIN_C2_CSV)
    c2_clips = set(df_c2["slice_file_name"])

    df_sub = df_mfcc[df_mfcc["slice_file_name"].isin(c2_clips)].copy()
    le = LabelEncoder()
    df_sub["label"] = le.fit_transform(df_sub["class"])
    classes = list(le.classes_)
    air_idx = classes.index("air_conditioner")

    train_df = df_sub[df_sub["fold"].isin(range(1, 9))]
    test_df  = df_sub[df_sub["fold"].isin([9, 10])]
    log(f"Train clips: {len(train_df)} | Test clips: {len(test_df)} | Classes: {classes}")

    y_train = train_df["label"].to_numpy()
    y_test  = test_df["label"].to_numpy()

    # Check row alignment vs windowed_C2.0_H100.csv
    train_c2 = df_c2[df_c2["fold"].isin(range(1, 9))]
    same_row_order = (train_df["slice_file_name"].tolist() == train_c2["slice_file_name"].tolist())
    log(f"Same train row order as windowed_C2.0_H100.csv: {same_row_order}")

    seeds_p1 = [0, 1, 2, 3, 4, 42]
    orders = [("interleaved", interleaved_cols), ("means_first", means_first_cols)]

    log(f"\n{'Order':<14} | {'Seed':<5} | {'Test Acc':<10} | {'AirCond Recall':<14}")
    log("-" * 52)

    for order_name, cols in orders:
        X_train = train_df[cols].to_numpy()
        X_test  = test_df[cols].to_numpy()

        accs = []
        airs = []
        for seed in seeds_p1:
            clf = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)
            acc = float(accuracy_score(y_test, y_pred))
            air_rec = float(recall_score(y_test, y_pred, labels=[air_idx], average=None)[0])
            accs.append(acc)
            airs.append(air_rec)
            log(f"{order_name:<14} | {seed:<5} | {acc:<10.4f} | {air_rec:<14.4f}")
            csv_rows.append({
                "experiment": "part1_c2_common_clips",
                "dataset": "mfcc_features_3878_905",
                "model": "RF",
                "column_order": order_name,
                "seed": seed,
                "test_acc": round(acc, 6),
                "air_conditioner_recall": round(air_rec, 6),
            })

        log(
            f"  -> {order_name:<12} summary (n={len(seeds_p1)}): "
            f"Test Acc = {np.mean(accs):.4f} +/- {np.std(accs, ddof=1):.4f} (ddof=1) "
            f"[ddof=0: {np.std(accs, ddof=0):.4f}], "
            f"AirCond Recall = {np.mean(airs):.4f} +/- {np.std(airs, ddof=1):.4f}\n"
        )

    # ── Part 2: Hyperparameter inspection ────────────────────────────────────
    log("=" * 85)
    log("PART 2: RF HYPERPARAMETERS (classifier.py vs window_model_comparison.py)")
    log("=" * 85)

    clf_old = joblib.load(OLD_MODEL_PATH)
    clf_c2  = joblib.load(C2_RF_PATH)
    p_old = clf_old.get_params()
    p_c2  = clf_c2.get_params()

    key_params = [
        "n_estimators", "max_depth", "class_weight", "max_features",
        "min_samples_split", "min_samples_leaf", "min_weight_fraction_leaf",
        "max_leaf_nodes", "min_impurity_decrease", "bootstrap",
        "oob_score", "max_samples", "criterion", "random_state", "n_jobs"
    ]
    log(f"{'Hyperparameter':<26} | {'classifier.pkl':<18} | {'RF_C2.0_H100':<18} | {'Diff?'}")
    log("-" * 74)
    diffs = []
    for k in key_params:
        v1 = p_old.get(k)
        v2 = p_c2.get(k)
        is_diff = (v1 != v2)
        if is_diff:
            diffs.append(k)
        log(f"{k:<26} | {str(v1):<18} | {str(v2):<18} | {is_diff}")

    all_diff_keys = [k for k in sorted(set(p_old) | set(p_c2)) if p_old.get(k) != p_c2.get(k)]
    log(f"All differing get_params() keys across entire dict: {all_diff_keys}")

    # ── Part 3: C=1.0 windowed RF and HGBC across 5 seeds (0..4) ─────────────
    log("\n" + "=" * 85)
    log("PART 3: C=1.0 WINDOWED SEED VARIANCE (RF & HGBC, means-first, seeds 0-4)")
    log("=" * 85)

    df_c1 = pd.read_csv(WIN_C1_CSV)
    df_c1 = df_c1[df_c1["class"].isin(classes)].copy()
    df_c1["label"] = le.transform(df_c1["class"])

    tr_c1 = df_c1[df_c1["fold"].isin(range(1, 9))]
    te_c1 = df_c1[df_c1["fold"].isin([9, 10])]
    X_tr_c1 = tr_c1[means_first_cols].to_numpy()
    y_tr_c1 = tr_c1["label"].to_numpy()
    X_te_c1 = te_c1[means_first_cols].to_numpy()
    y_te_c1 = te_c1["label"].to_numpy()
    log(f"C=1.0 Train windows: {len(X_tr_c1):,} | Test windows: {len(X_te_c1):,}")

    seeds_p3 = [0, 1, 2, 3, 4]
    log(f"\n{'Model':<8} | {'Seed':<5} | {'Test Window Acc':<16} | {'AirCond Recall':<14} | {'Fit Time'}")
    log("-" * 65)

    for mname in ["RF", "HGBC"]:
        accs = []
        airs = []
        for seed in seeds_p3:
            t0 = time.time()
            if mname == "RF":
                model = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
            else:
                model = HistGradientBoostingClassifier(random_state=seed)
            model.fit(X_tr_c1, y_tr_c1)
            fit_s = time.time() - t0
            y_pred = model.predict(X_te_c1)
            acc = float(accuracy_score(y_te_c1, y_pred))
            air_rec = float(recall_score(y_te_c1, y_pred, labels=[air_idx], average=None)[0])
            accs.append(acc)
            airs.append(air_rec)
            log(f"{mname:<8} | {seed:<5} | {acc:<16.4f} | {air_rec:<14.4f} | {fit_s:.1f}s")
            csv_rows.append({
                "experiment": "part3_c1_windowed",
                "dataset": "windowed_C1.0_H100",
                "model": mname,
                "column_order": "means_first",
                "seed": seed,
                "test_acc": round(acc, 6),
                "air_conditioner_recall": round(air_rec, 6),
            })

        log(
            f"  -> {mname:<6} C=1.0 summary (n=5): "
            f"Test Acc = {np.mean(accs):.4f} +/- {np.std(accs, ddof=1):.4f} (ddof=1) "
            f"[ddof=0: {np.std(accs, ddof=0):.4f}], "
            f"range=[{min(accs):.4f}, {max(accs):.4f}]\n"
        )

    # Save CSV and TXT
    pd.DataFrame(csv_rows).to_csv(OUT_CSV, index=False)
    with open(OUT_TXT, "w") as f:
        f.write("\n".join(lines) + "\n")

    log(f"Saved -> {OUT_CSV}")
    log(f"Saved -> {OUT_TXT}")


if __name__ == "__main__":
    main()
