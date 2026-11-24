"""
window_model_comparison.py
--------------------------
Task 3: Retrain 5 model families on windowed features and compare.

For each C in {0.5, 1.0, 2.0}:
  - Load features/windowed_C{C}_H100.csv
  - Train/test split: Folds 1-8 train, Folds 9-10 test  (leak-free)
  - 5 model families with GroupKFold(8) CV on train folds (groups=fold)
  - Best config: clip majority-vote and smoothed (3-window, 5-window) accuracy
  - Save model artifacts to models/windowed/
  - Save results to results/windowed/model_comparison.csv + .txt

Model families:
  RF   : RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
  ET   : ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1)
  SVM  : Pipeline([StandardScaler, SVC(C=10, gamma='scale', probability=True)])
  LR   : Pipeline([StandardScaler, LogisticRegression(max_iter=1000)])
  HGBC : HistGradientBoostingClassifier(random_state=42)
"""

import os
import sys
import time
import pickle
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier)
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.metrics import (accuracy_score, recall_score,
                             confusion_matrix, classification_report)

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
FEAT_DIR     = "features"
MODEL_DIR    = os.path.join("models", "windowed")
RESULTS_DIR  = os.path.join("results", "windowed")
os.makedirs(MODEL_DIR,   exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

WINDOW_CONFIGS = [
    {"C": 0.5,  "H": 0.1},
    {"C": 1.0,  "H": 0.1},
    {"C": 2.0,  "H": 0.1},
]
TRAIN_FOLDS = list(range(1, 9))
TEST_FOLDS  = [9, 10]

FEAT_COLS = ([f"mfcc_mean_{i}" for i in range(40)] +
             [f"mfcc_std_{i}"  for i in range(40)])

CLASSES = ["air_conditioner", "engine_idling", "jackhammer",
           "siren", "street_music"]

N_CV_SPLITS = 8   # GroupKFold(8) on 8 train folds → leave-1-fold-out


def make_models():
    return {
        "RF":   RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "ET":   ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "SVM":  Pipeline([
                    ("scaler", StandardScaler()),
                    ("svc",    SVC(C=10, gamma="scale", probability=True, random_state=42))
                ]),
        "LR":   Pipeline([
                    ("scaler", StandardScaler()),
                    ("lr",     LogisticRegression(max_iter=1000, random_state=42))
                ]),
        "HGBC": HistGradientBoostingClassifier(random_state=42),
    }


def clip_majority_vote(clf, le, test_df, feat_cols):
    """Clip-level accuracy via per-window majority vote."""
    X = test_df[feat_cols].values
    preds = clf.predict(X)
    test_df = test_df.copy()
    test_df["pred"] = preds

    clip_results = []
    for fname, grp in test_df.groupby("slice_file_name"):
        true_cls = grp["class"].iloc[0]
        majority = grp["pred"].value_counts().idxmax()
        clip_results.append(true_cls == majority)
    return float(np.mean(clip_results)), len(clip_results)


def clip_smoothed_vote(clf, le, test_df, feat_cols, window_k):
    """
    Smoothed accuracy: average predict_proba over last `window_k` windows
    (temporal order within clip), then argmax → clip label.
    """
    X = test_df[feat_cols].values
    probas = clf.predict_proba(X)
    test_df = test_df.copy()
    test_df["pred_idx"] = np.argmax(probas, axis=1)
    for ci in range(probas.shape[1]):
        test_df[f"prob_{ci}"] = probas[:, ci]

    prob_cols = [f"prob_{ci}" for ci in range(probas.shape[1])]
    clip_results = []
    for fname, grp in test_df.sort_values("window_start_s").groupby("slice_file_name"):
        true_cls  = grp["class"].iloc[0]
        last_k    = grp.tail(window_k)
        avg_proba = last_k[prob_cols].values.mean(axis=0)
        pred_cls  = clf.classes_[np.argmax(avg_proba)]
        clip_results.append(true_cls == pred_cls)
    return float(np.mean(clip_results)), len(clip_results)


def measure_inference(clf, X_sample, n_reps=50):
    """Measure average single-window inference time (ms)."""
    x1 = X_sample[:1]
    times = []
    for _ in range(n_reps):
        t0 = time.perf_counter()
        clf.predict(x1)
        times.append(time.perf_counter() - t0)
    return np.median(times) * 1000.0   # ms


def process_config(C, H, all_results):
    tag      = f"C{C}_H{int(H*1000)}"
    csv_path = os.path.join(FEAT_DIR, f"windowed_{tag}.csv")
    if not os.path.exists(csv_path):
        print(f"  [SKIP] {csv_path} not found — run extract_window_features.py first")
        return

    print(f"\n{'='*70}")
    print(f"  Config: C={C}s  H={int(H*1000)}ms  →  {csv_path}")
    print(f"{'='*70}")

    df = pd.read_csv(csv_path)
    # Filter to 5 target classes (should already be, but guard)
    df = df[df["class"].isin(CLASSES)].copy()

    # Encode labels
    le = LabelEncoder()
    le.fit(CLASSES)
    df["label"] = le.transform(df["class"])

    train_df = df[df["fold"].isin(TRAIN_FOLDS)].copy()
    test_df  = df[df["fold"].isin(TEST_FOLDS)].copy()
    print(f"  Train windows: {len(train_df):,}  |  Test windows: {len(test_df):,}")

    X_train = train_df[FEAT_COLS].values
    y_train = train_df["label"].values
    groups  = train_df["fold"].values

    X_test  = test_df[FEAT_COLS].values
    y_test  = test_df["label"].values

    gkf = GroupKFold(n_splits=N_CV_SPLITS)

    models = make_models()

    for mname, clf in models.items():
        print(f"\n  ── {mname} ──")

        # GroupKFold CV
        t0 = time.time()
        cv_scores = cross_val_score(clf, X_train, y_train,
                                    cv=gkf, groups=groups,
                                    scoring="accuracy", n_jobs=1)
        t_cv = time.time() - t0
        cv_mean = cv_scores.mean()
        cv_std  = cv_scores.std()
        print(f"    CV  ({N_CV_SPLITS}-fold):  {cv_mean:.4f} ± {cv_std:.4f}  "
              f"({t_cv:.1f}s)")

        # Fit on full train
        t0 = time.time()
        clf.fit(X_train, y_train)
        t_fit = time.time() - t0

        # Test accuracy
        y_pred = clf.predict(X_test)
        test_acc = accuracy_score(y_test, y_pred)
        recalls  = recall_score(y_test, y_pred,
                                labels=list(range(len(CLASSES))),
                                average=None, zero_division=0)
        print(f"    Test acc: {test_acc:.4f}  (fit: {t_fit:.1f}s)")
        print(f"    Per-class recall: "
              + "  ".join(f"{c}={r:.3f}" for c, r in zip(le.classes_, recalls)))

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred, labels=list(range(len(CLASSES))))
        cm_df = pd.DataFrame(cm, index=le.classes_, columns=le.classes_)
        print(f"    Confusion matrix:\n{cm_df.to_string()}")

        # Model size
        model_path = os.path.join(MODEL_DIR, f"{mname}_{tag}.joblib")
        joblib.dump(clf, model_path)
        model_size_kb = os.path.getsize(model_path) / 1024.0
        print(f"    Model saved → {model_path}  ({model_size_kb:.1f} KB)")

        # Inference time (1 window)
        infer_ms = measure_inference(clf, X_test)
        print(f"    Single-window inference: {infer_ms:.3f} ms (median over 50 reps)")

        # Feature extraction time (1 window) — reference only
        # (computed in extract_window_features, not here)

        row = {
            "C": C, "H": H, "model": mname,
            "cv_mean": round(cv_mean, 6),
            "cv_std":  round(cv_std,  6),
            "test_acc": round(test_acc, 6),
            "model_size_kb": round(model_size_kb, 1),
            "infer_ms_median": round(infer_ms, 4),
        }
        for cls, r in zip(le.classes_, recalls):
            row[f"recall_{cls}"] = round(r, 6)

        all_results.append(row)

        # ── Extra analysis for RF at C=1.0 ──────────────────────────────────
        if mname == "RF" and C == 1.0:
            print(f"\n    ── Extra: RF C=1.0 clip-level analysis ──")

            # Attach class strings back for vote functions
            test_df_str = test_df.copy()
            test_df_str["class"] = le.inverse_transform(test_df["label"].values)

            # Need clf to have string classes for clip_majority_vote
            # Refit with string labels
            clf_str = make_models()["RF"]
            clf_str.fit(X_train, le.inverse_transform(y_train))

            mv_acc, n_clips = clip_majority_vote(clf_str, le, test_df_str, FEAT_COLS)
            print(f"    Clip majority-vote accuracy : {mv_acc:.4f} ({mv_acc*100:.2f}%)  "
                  f"[{n_clips} clips]")
            print(f"    (Phase 4 clip-level baseline: 80.22%)")

            for k in [3, 5]:
                sm_acc, _ = clip_smoothed_vote(clf_str, le, test_df_str, FEAT_COLS, k)
                print(f"    Smoothed ({k}-window avg proba): {sm_acc:.4f} ({sm_acc*100:.2f}%)")


def main():
    print("=" * 70)
    print("TASK 3: Window model comparison")
    print("=" * 70)

    all_results = []
    for cfg in WINDOW_CONFIGS:
        process_config(cfg["C"], cfg["H"], all_results)

    if all_results:
        results_df = pd.DataFrame(all_results)
        csv_out = os.path.join(RESULTS_DIR, "model_comparison.csv")
        results_df.to_csv(csv_out, index=False)
        print(f"\nSaved results → {csv_out}")

        txt_out = csv_out.replace(".csv", ".txt")
        with open(txt_out, "w") as f:
            f.write("WINDOW MODEL COMPARISON\n")
            f.write("=" * 70 + "\n\n")
            # Main table
            main_cols = ["C", "model", "cv_mean", "cv_std", "test_acc",
                         "model_size_kb", "infer_ms_median"]
            f.write(results_df[main_cols].to_string(index=False))
            f.write("\n\n")
            # Per-class recall
            recall_cols = (["C", "model"] +
                           [c for c in results_df.columns if c.startswith("recall_")])
            f.write(results_df[recall_cols].to_string(index=False))
        print(f"Saved report  → {txt_out}")

        print("\n" + "=" * 70)
        print("SUMMARY TABLE (CV mean acc × model × C):")
        print("=" * 70)
        pivot = results_df.pivot_table(
            index="model", columns="C", values="cv_mean", aggfunc="first")
        print(pivot.to_string())

    print("\n" + "=" * 70)
    print("TASK 3 COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
