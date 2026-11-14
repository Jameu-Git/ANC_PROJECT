"""
run_small_config_comparison.py
------------------------------
Small-config run: OLD vs NEW
Parameters:
  N_TRIALS = 5
  K_TRAIN_SAMPLES = 3
  TARGET_CATEGORIES = ["jackhammer", "siren"]
  SEED = 42
Outputs:
  OLD: results/optuna_test_old/
  NEW: results/optuna_test_new/
"""

import json
import os
import time
import pandas as pd
import numpy as np
import optuna
import optuna_tuner_old
import optuna_tuner

CSV_PATH = os.path.join("data", "UrbanSound8K", "metadata", "UrbanSound8K.csv")
TEST_CATEGORIES = ["jackhammer", "siren"]
N_TRIALS = 5
K_TRAIN_SAMPLES = 3
SEED = 42
FIXED_FILTER_LENGTH = 128
MAX_ACCEPTABLE_CONVERGENCE_MS = 200.0

def run_small(module_ref, out_dir, is_new=False):
    os.makedirs(out_dir, exist_ok=True)
    plots_dir = os.path.join(out_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    df = pd.read_csv(CSV_PATH)
    optimal_lookup = {}
    study_stats = {}
    all_trials_records = []

    start_total = time.time()

    for category in TEST_CATEGORIES:
        matching_rows = df[df["class"] == category]
        train_samples = matching_rows.sample(
            n=min(K_TRAIN_SAMPLES, len(matching_rows)), random_state=SEED
        )
        file_paths = [
            os.path.join(
                "data", "UrbanSound8K", "audio", f"fold{row['fold']}", row["slice_file_name"]
            )
            for _, row in train_samples.iterrows()
        ]

        start_time = time.time()
        sampler = optuna.samplers.TPESampler(seed=SEED)
        study = optuna.create_study(
            directions=["maximize", "minimize"],
            sampler=sampler,
        )
        study.optimize(
            lambda trial: module_ref.objective(trial, file_paths),
            n_trials=N_TRIALS,
        )
        runtime_sec = round(time.time() - start_time, 2)

        valid_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        constrained = [
            t for t in valid_trials
            if t.user_attrs.get("convergence_time_ms", 1000) <= MAX_ACCEPTABLE_CONVERGENCE_MS
        ]
        if constrained:
            best_trial = max(constrained, key=lambda t: t.values[0])
        else:
            best_trial = min(valid_trials, key=lambda t: t.values[1])

        best_mu = best_trial.params["mu"]

        if not is_new:
            # OLD re-evaluation loop
            best_atts, best_convs = [], []
            for path in file_paths:
                try:
                    res = optuna_tuner_old.run_fxlms(
                        filepath=path,
                        mu=best_mu,
                        filter_length=FIXED_FILTER_LENGTH,
                        show_plots=False,
                    )
                    att = float(res["attenuation_db_active"])
                    conv = float(res["convergence_time_ms"]) if res["convergence_time_ms"] else 1000.0
                    if att <= 0:
                        att = 0.0
                        conv = 1000.0
                    best_atts.append(att)
                    best_convs.append(conv)
                except Exception:
                    best_atts.append(0.0)
                    best_convs.append(1000.0)

            mean_att = float(np.mean(best_atts))
            mean_conv = float(np.mean(best_convs))
        else:
            # NEW read from best_trial.user_attrs
            mean_att = float(best_trial.user_attrs["post_hoc_attenuation_db"])
            mean_conv = float(best_trial.user_attrs["post_hoc_convergence_ms"])

        optimal_lookup[category] = {
            "optimal_mu": float(best_mu),
            "filter_length": FIXED_FILTER_LENGTH,
            "batch_avg_attenuation_db": mean_att,
            "batch_avg_convergence_ms": mean_conv,
            "train_sample_count": len(file_paths),
            "selection_criterion": f"max attenuation with convergence ≤ {MAX_ACCEPTABLE_CONVERGENCE_MS} ms"
                                  if constrained else "min convergence (no trial met threshold)",
        }

        study_stats[category] = {
            "train_files": list(train_samples["slice_file_name"]),
            "trials": N_TRIALS,
            "k_samples": len(file_paths),
            "sampler": study.sampler.__class__.__name__,
            "seed": SEED,
            "best_mu": float(best_mu),
            "best_attenuation": mean_att,
            "best_convergence": mean_conv,
            "pareto_front_size": len(study.best_trials),
            "runtime_seconds": runtime_sec,
            "timestamp": "STATIC_TIMESTAMP_FOR_DIFF",
        }

    total_duration = time.time() - start_total

    lookup_path = os.path.join(out_dir, "optimal_params.json")
    with open(lookup_path, "w", encoding="utf-8") as f:
        json.dump(optimal_lookup, f, indent=4)

    stats_path = os.path.join(out_dir, "study_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(study_stats, f, indent=4)

    return total_duration, optimal_lookup, study_stats

def main():
    print("=" * 70)
    print("STARTING SMALL-CONFIG COMPARISON RUN")
    print("=" * 70)

    old_dir = os.path.join("results", "optuna_test_old")
    new_dir = os.path.join("results", "optuna_test_new")

    print("\n--- Running OLD (with recomputation) ---")
    old_time, old_opt, old_stats = run_small(optuna_tuner_old, old_dir, is_new=False)
    print(f"OLD Completed in: {old_time:.2f} seconds")

    print("\n--- Running NEW (with user_attrs reads) ---")
    new_time, new_opt, new_stats = run_small(optuna_tuner, new_dir, is_new=True)
    print(f"NEW Completed in: {new_time:.2f} seconds")

    print("\n" + "=" * 70)
    print("DIFFING optimal_params.json")
    print("=" * 70)
    with open(os.path.join(old_dir, "optimal_params.json"), "r") as f:
        old_json_str = f.read()
    with open(os.path.join(new_dir, "optimal_params.json"), "r") as f:
        new_json_str = f.read()

    print("OLD JSON:")
    print(old_json_str)
    print("NEW JSON:")
    print(new_json_str)

    if old_json_str == new_json_str:
        print("[✓] optimal_params.json files are IDENTICAL!")
    else:
        print("[X] optimal_params.json files DIFFER!")

    print("\n" + "=" * 70)
    print(f"RUNTIME COMPARISON:")
    print(f"  OLD runtime: {old_time:.2f} s")
    print(f"  NEW runtime: {new_time:.2f} s")
    speedup = ((old_time - new_time) / old_time) * 100 if old_time > 0 else 0
    print(f"  Speedup: {speedup:.1f}% reduction in total runtime")
    print("=" * 70)

if __name__ == "__main__":
    main()
