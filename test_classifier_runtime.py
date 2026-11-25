"""
test_classifier_runtime.py
--------------------------
Verification, latency benchmarking, and inventory script for FrozenClassifier.

Tests:
  (a) End-to-end parity across 50 random test-fold windows (seed 42):
      raw audio slice -> FrozenClassifier.predict_proba vs cached feature row.
  (b) Wrong (interleaved) feature order: config rejection + accuracy/proba impact.
  (c) Invalid window inputs (wrong length, 2-D, NaN, int dtype) raise ValueError.
  (d) Determinism: identical input yields identical probabilities and label twice.
  (e) mu_for(class_name) returns valid optimal_mu matching optimal_params.json.

Also runs 200-repetition latency benchmark (default vs threadpool_limits(1)),
prints proposed .gitignore rules, and lists models/windowed/ sizes.
"""

import os
import json
import time
import tempfile
import librosa
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

try:
    import threadpoolctl
except ImportError:
    threadpoolctl = None

from classifier_runtime import FrozenClassifier

FEAT_CSV   = os.path.join("features", "windowed_C1.0_H100.csv")
AUDIO_DIR  = os.path.join("data", "UrbanSound8K", "audio")
MU_JSON    = os.path.join("results", "optuna", "optimal_params.json")
FC_JSON    = os.path.join("models", "windowed", "feature_columns.json")
CFG_JSON   = os.path.join("models", "final", "classifier_config.json")
WIN_DIR    = os.path.join("models", "windowed")


def main():
    print("=" * 85)
    print("FROZEN CLASSIFIER RUNTIME TESTS & INVENTORY")
    print("=" * 85)

    clf = FrozenClassifier()
    print(f"Loaded FrozenClassifier from {CFG_JSON}")
    print(f"Model type: {type(clf.model).__name__} | n_features_in_: {clf.model.n_features_in_} | classes_: {list(clf.model.classes_)}")

    df = pd.read_csv(FEAT_CSV)
    test_df = df[df["fold"].isin([9, 10])].reset_index(drop=True)
    sample_50 = test_df.sample(n=50, random_state=42).reset_index(drop=True)

    # ── Test (a): End-to-end parity on 50 random test windows ────────────────
    max_diffs = []
    pred_matches = 0
    cached_X = sample_50[clf.feature_columns].to_numpy()
    cached_probs_all = clf.model.predict_proba(cached_X)

    for i, row in sample_50.iterrows():
        fpath = os.path.join(AUDIO_DIR, f"fold{int(row['fold'])}", row["slice_file_name"])
        y, _ = librosa.load(fpath, sr=16000, duration=2.0)
        ws = int(round(float(row["window_start_s"]) * 16000))
        slc = y[ws : ws + 16000]

        prob_dict, pred_cls = clf.predict_proba(slc)
        live_probs = np.array([prob_dict[c] for c in clf.class_order], dtype=np.float64)
        diff = float(np.max(np.abs(live_probs - cached_probs_all[i])))
        max_diffs.append(diff)

        cached_cls = clf.class_order[int(np.argmax(cached_probs_all[i]))]
        if pred_cls == cached_cls:
            pred_matches += 1

    overall_max_diff = max(max_diffs)
    pass_a = overall_max_diff < 1e-4 and pred_matches == 50
    print(
        f"[{'PASS' if pass_a else 'FAIL'}] (a) End-to-end 50-window parity: "
        f"max abs prob diff = {overall_max_diff:.3e} (< 1e-4), "
        f"argmax matches = {pred_matches}/50"
    )

    # ── Test (b): Wrong (interleaved) feature order detection & impact ───────
    with open(FC_JSON, "r", encoding="utf-8") as f:
        fc_data = json.load(f)
    interleaved_cols = fc_data["old_clip_model"]["columns"]

    # b1: Verify FrozenClassifier rejects tampered config with interleaved order
    with open(CFG_JSON, "r", encoding="utf-8") as f:
        bad_cfg = json.load(f)
    bad_cfg["feature_columns"] = interleaved_cols
    bad_cfg["model_file"] = os.path.abspath(os.path.join("models", "final", bad_cfg["model_file"]))

    # Write temp config inside models/final so relative resolution is identical
    tmp_cfg_path = os.path.join("models", "final", "_tmp_bad_config.json")
    bad_cfg["model_file"] = "hgbc_C1.0_H100.joblib"
    rejected_wrong_order = False
    try:
        with open(tmp_cfg_path, "w", encoding="utf-8") as f:
            json.dump(bad_cfg, f)
        try:
            FrozenClassifier(config_path=tmp_cfg_path)
        except ValueError as e:
            rejected_wrong_order = True
            err_msg_b = str(e)
    finally:
        if os.path.exists(tmp_cfg_path):
            os.remove(tmp_cfg_path)

    # b2: Impact if raw model is fed interleaved columns directly on all test windows
    X_good = test_df[clf.feature_columns].to_numpy()
    X_bad  = test_df[interleaved_cols].to_numpy()
    y_true = np.array([clf.class_order.index(c) for c in test_df["class"]])
    acc_good = accuracy_score(y_true, clf.model.predict(X_good))
    acc_bad  = accuracy_score(y_true, clf.model.predict(X_bad))
    mean_prob_shift = float(np.mean(np.abs(clf.model.predict_proba(X_good) - clf.model.predict_proba(X_bad))))

    pass_b = rejected_wrong_order and (acc_good - acc_bad > 0.2)
    print(
        f"[{'PASS' if pass_b else 'FAIL'}] (b) Wrong feature order: "
        f"config mismatch rejected={rejected_wrong_order}; "
        f"raw model accuracy drops {acc_good:.4f} -> {acc_bad:.4f} "
        f"(mean |delta_p|={mean_prob_shift:.4f})"
    )

    # ── Test (c): Wrong window length / invalid input errors ─────────────────
    bad_inputs = [
        ("too_short_8000", np.zeros(8000, dtype=np.float32)),
        ("too_long_32000", np.zeros(32000, dtype=np.float32)),
        ("wrong_ndim_2d", np.zeros((1, 16000), dtype=np.float32)),
        ("contains_nan", np.concatenate([np.zeros(15999, dtype=np.float32), [np.nan]])),
        ("wrong_dtype_int16", np.zeros(16000, dtype=np.int16)),
    ]
    c_errors = []
    for label, arr in bad_inputs:
        try:
            clf.predict_proba(arr)
            c_errors.append((label, False, "no error raised"))
        except ValueError as e:
            c_errors.append((label, True, str(e)))
    pass_c = all(ok for _, ok, _ in c_errors)
    print(
        f"[{'PASS' if pass_c else 'FAIL'}] (c) Invalid window rejection: "
        + ", ".join(f"{lbl}={'OK' if ok else 'FAIL'}" for lbl, ok, _ in c_errors)
    )

    # ── Test (d): Determinism (same input twice) ─────────────────────────────
    fpath0 = os.path.join(AUDIO_DIR, f"fold{int(sample_50.iloc[0]['fold'])}", sample_50.iloc[0]["slice_file_name"])
    y0, _ = librosa.load(fpath0, sr=16000, duration=2.0)
    ws0 = int(round(float(sample_50.iloc[0]["window_start_s"]) * 16000))
    win0 = y0[ws0 : ws0 + 16000]

    p1, c1 = clf.predict_proba(win0)
    p2, c2 = clf.predict_proba(win0)
    pass_d = (c1 == c2) and (p1 == p2)
    print(
        f"[{'PASS' if pass_d else 'FAIL'}] (d) Determinism: "
        f"class1={c1}, class2={c2}, exact dict match={p1 == p2}"
    )

    # ── Test (e): mu_for matches optimal_params.json ─────────────────────────
    with open(MU_JSON, "r", encoding="utf-8") as f:
        mu_ref = json.load(f)
    mu_ok = True
    mu_vals = {}
    for cls in clf.class_order:
        val = clf.mu_for(cls)
        mu_vals[cls] = val
        if abs(val - float(mu_ref[cls]["optimal_mu"])) > 1e-12:
            mu_ok = False
    bad_cls_raised = False
    try:
        clf.mu_for("unknown_noise")
    except KeyError:
        bad_cls_raised = True
    pass_e = mu_ok and bad_cls_raised and (set(mu_vals.keys()) == set(mu_ref.keys()))
    print(
        f"[{'PASS' if pass_e else 'FAIL'}] (e) mu_for lookup: "
        + ", ".join(f"{k}={v:.6f}" for k, v in mu_vals.items())
        + f" (invalid_key_raised={bad_cls_raised})"
    )

    # ── 5. Full predict_proba Latency Benchmark (200 repetitions) ────────────
    print("\n" + "=" * 85)
    print("FULL PREDICT_PROBA LATENCY BENCHMARK (Feature Extraction + Inference, 200 reps)")
    print("=" * 85)

    for _ in range(10):
        clf.predict_proba(win0)
    t_def = []
    for _ in range(200):
        t0 = time.perf_counter()
        clf.predict_proba(win0)
        t_def.append((time.perf_counter() - t0) * 1000.0)
    med_def = float(np.median(t_def))
    print(f"(i)  Default settings      : {med_def:.3f} ms ({med_def:.2f}% of 100 ms hop)")

    if threadpoolctl is not None:
        with threadpoolctl.threadpool_limits(limits=1):
            for _ in range(10):
                clf.predict_proba(win0)
            t_1 = []
            for _ in range(200):
                t0 = time.perf_counter()
                clf.predict_proba(win0)
                t_1.append((time.perf_counter() - t0) * 1000.0)
        med_1 = float(np.median(t_1))
        print(f"(ii) threadpool_limits(1)  : {med_1:.3f} ms ({med_1:.2f}% of 100 ms hop)")
    else:
        print("(ii) threadpoolctl not installed; skipping single-thread limit benchmark.")

    # ── 6. Proposed .gitignore & models/windowed/ inventory ──────────────────
    print("\n" + "=" * 85)
    print("PROPOSED .gitignore LINES (to ignore large/experimental models, keep models/final/)")
    print("=" * 85)
    proposed_gitignore = [
        "# Exclude legacy/experimental models while tracking models/final/ and feature_columns.json",
        "models/classifier.pkl",
        "models/label_encoder.pkl",
        "models/windowed/*.joblib",
        "!models/final/",
    ]
    for line in proposed_gitignore:
        print(f"  {line}")

    print("\n" + "=" * 85)
    print("INVENTORY OF models/windowed/*.joblib (DO NOT DELETE)")
    print("=" * 85)
    total_bytes = 0
    j_files = sorted(f for f in os.listdir(WIN_DIR) if f.endswith(".joblib"))
    for jf in j_files:
        sz = os.path.getsize(os.path.join(WIN_DIR, jf))
        total_bytes += sz
        print(f"  {jf:<38} : {sz / (1024*1024):8.4f} MB ({sz:,} bytes)")
    print("-" * 85)
    print(f"  TOTAL ({len(j_files)} files)                         : {total_bytes / (1024*1024):8.4f} MB ({total_bytes:,} bytes)")


if __name__ == "__main__":
    main()
