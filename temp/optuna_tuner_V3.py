"""
optuna_tuner.py
----------------
Phase 3: Full Production Multi-File Step-Size (μ) Optimization.

Features:
- Full production scale: N_TRIALS=100, K_TRAIN_SAMPLES=10 per category
- Exception-driven divergence handling (catches RuntimeError from baseline_fxlms.py)
- Soft per-file penalties to identify 90–100% stable batch mu values
- Full artifact export: optimal_params.json, study_stats.json, trials_history.csv, 15 PNG plots
"""

import json
import os
import time
import warnings
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from baseline_fxlms import run_fxlms

# Suppress console clutter
warnings.filterwarnings("ignore", category=RuntimeWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

# Reproducibility & Design Constants
CSV_PATH = os.path.join("data", "UrbanSound8K", "metadata", "UrbanSound8K.csv")
TARGET_CATEGORIES = [
    "air_conditioner",
    "engine_idling",
    "jackhammer",
    "siren",
    "street_music",
]

# FULL PRODUCTION CONFIGURATION
N_TRIALS = 100              # 100 Optuna search trials per category
K_TRAIN_SAMPLES = 10        # Academic sweet spot: 10 audio files per category per trial
MAX_MU_CEILING = 0.50       # Operational search upper bound
FIXED_FILTER_LENGTH = 128   # Fixed FIR filter length (N)
CONVERGENCE_WEIGHT = 0.05   # Strictly penalizes adaptation times > 100 ms
SEED = 42                   # Deterministic seed for reproducible batch sampling & TPESampler


def objective(trial, file_paths):
    """
    Optuna objective function: Evaluates candidate mu across a BATCH of K files.
    Catches divergence exceptions directly from run_fxlms and applies soft penalties.
    """
    mu = trial.suggest_float("mu", 1e-5, MAX_MU_CEILING, log=True)

    batch_losses = []
    batch_atts = []
    batch_convs = []

    for path in file_paths:
        try:
            res = run_fxlms(
                filepath=path,
                mu=mu,
                filter_length=FIXED_FILTER_LENGTH,
                show_plots=False,
            )

            attenuation = float(res["attenuation_db_active"])
            conv_time = (
                float(res["convergence_time_ms"])
                if res["convergence_time_ms"] is not None
                else 1000.0
            )

            if attenuation <= 0 or res["convergence_time_ms"] is None:
                batch_losses.append(100.0)
                batch_atts.append(0.0)
                batch_convs.append(1000.0)
            else:
                file_loss = -attenuation + (CONVERGENCE_WEIGHT * conv_time)
                batch_losses.append(file_loss)
                batch_atts.append(attenuation)
                batch_convs.append(conv_time)

        except Exception:
            # Instantly catches RuntimeError (divergence) or arithmetic overflow
            batch_losses.append(100.0)
            batch_atts.append(0.0)
            batch_convs.append(1000.0)

    avg_loss = sum(batch_losses) / len(batch_losses)
    avg_att = sum(batch_atts) / len(batch_atts)
    avg_conv = sum(batch_convs) / len(batch_convs)

    trial.set_user_attr("active_attenuation_db", avg_att)
    trial.set_user_attr("convergence_time_ms", avg_conv)

    return avg_loss


def run_optimization():
    if not os.path.exists(CSV_PATH):
        print(f"Error: Could not find metadata CSV at {CSV_PATH}")
        return

    df = pd.read_csv(CSV_PATH)
    os.makedirs("results/optuna/plots", exist_ok=True)

    optimal_lookup = {}
    study_stats = {}
    all_trials_records = []

    print("=" * 75)
    print(f"PHASE 3: FULL PRODUCTION OPTUNA TUNING ({N_TRIALS} Trials, K={K_TRAIN_SAMPLES} Files/Category)")
    print("=" * 75)

    for category in TARGET_CATEGORIES:
        matching_rows = df[df["class"] == category]
        if matching_rows.empty:
            print(f"Warning: No files found for category '{category}'")
            continue

        train_samples = matching_rows.sample(
            n=min(K_TRAIN_SAMPLES, len(matching_rows)), random_state=SEED
        )
        file_paths = [
            os.path.join(
                "data", "UrbanSound8K", "audio", f"fold{row['fold']}", row["slice_file_name"]
            )
            for _, row in train_samples.iterrows()
        ]

        print(f"\n[+] Optimizing Category: [{category.upper()}]")
        print(f"    Evaluating across {len(file_paths)} training files per trial...")

        start_time = time.time()

        sampler = optuna.samplers.TPESampler(seed=SEED)
        study = optuna.create_study(direction="minimize", sampler=sampler)
        study.optimize(
            lambda trial: objective(trial, file_paths),
            n_trials=N_TRIALS,
        )
        runtime_sec = round(time.time() - start_time, 2)

        best_mu = study.best_params["mu"]

        # Run final evaluation across the training batch using best mu
        best_atts, best_convs = [], []
        for path in file_paths:
            try:
                res = run_fxlms(
                    filepath=path, mu=best_mu, filter_length=FIXED_FILTER_LENGTH, show_plots=False
                )
                best_atts.append(max(0.0, float(res["attenuation_db_active"])))
                best_convs.append(
                    float(res["convergence_time_ms"]) if res["convergence_time_ms"] else 1000.0
                )
            except Exception:
                best_atts.append(0.0)
                best_convs.append(1000.0)

        mean_att = float(sum(best_atts) / len(best_atts))
        mean_conv = float(sum(best_convs) / len(best_convs))

        # 1. Output Lookup Table (for Phase 5 Live Pipeline)
        optimal_lookup[category] = {
            "optimal_mu": float(best_mu),
            "filter_length": FIXED_FILTER_LENGTH,
            "best_loss": float(study.best_value),
            "batch_avg_attenuation_db": mean_att,
            "batch_avg_convergence_ms": mean_conv,
            "train_sample_count": len(file_paths),
        }

        # 2. Output Detailed Study Statistics (for Thesis Chapter 4)
        study_stats[category] = {
            "train_files": list(train_samples["slice_file_name"]),
            "trials": N_TRIALS,
            "k_samples": len(file_paths),
            "sampler": study.sampler.__class__.__name__,
            "seed": SEED,
            "best_mu": float(best_mu),
            "best_loss": float(study.best_value),
            "batch_avg_attenuation_db": mean_att,
            "batch_avg_convergence_ms": mean_conv,
            "runtime_seconds": runtime_sec,
            "timestamp": datetime.now().isoformat(),
        }

        # 3. Collect Every Trial into History
        for t in study.trials:
            all_trials_records.append(
                {
                    "category": category,
                    "trial_number": t.number,
                    "mu": t.params.get("mu", None),
                    "loss": t.value,
                    "avg_attenuation_db": t.user_attrs.get("active_attenuation_db", None),
                    "avg_convergence_ms": t.user_attrs.get("convergence_time_ms", None),
                    "state": t.state.name,
                }
            )

        # 4. Generate & Save Thesis Figures (Native Matplotlib)
        valid_trials = [t for t in study.trials if t.value is not None and t.value < 900]
        trial_numbers = [t.number for t in valid_trials]
        losses = [t.value for t in valid_trials]

        # Plot A: Optimization Convergence History
        plt.figure(figsize=(8, 4))
        best_so_far = []
        curr_best = float("inf")
        for loss in losses:
            if loss < curr_best:
                curr_best = loss
            best_so_far.append(curr_best)

        plt.plot(trial_numbers, losses, "o", color="gray", alpha=0.5, label="Batch Loss Score")
        plt.plot(trial_numbers, best_so_far, "-", color="crimson", linewidth=2, label="Best Loss Profile")
        plt.title(f"Batch Optuna Convergence — {category.replace('_', ' ').title()}")
        plt.xlabel("Trial Number")
        plt.ylabel("Batch Objective Loss Score")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"results/optuna/plots/opt_history_{category}.png", dpi=300)
        plt.close()

        # Plot B: Parameter Search Space Slice
        mus_valid = [t.params["mu"] for t in valid_trials]
        plt.figure(figsize=(8, 4))
        plt.scatter(mus_valid, losses, c=losses, cmap="magma_r", edgecolors="k", alpha=0.8)
        plt.xscale("log")
        plt.axvline(x=best_mu, color="red", linestyle="--", label=f"Optimal μ = {best_mu:.5f}")
        plt.title(f"Parameter Search Space — {category.replace('_', ' ').title()}")
        plt.xlabel("Step Size (μ) [Log Scale]")
        plt.ylabel("Loss Score (Lower is Better)")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"results/optuna/plots/slice_{category}.png", dpi=300)
        plt.close()

        # Plot C: μ vs Batch Attenuation Curve
        category_trials = [t for t in study.trials if t.value is not None]
        mus = [t.params["mu"] for t in category_trials]
        atts = [t.user_attrs.get("active_attenuation_db", 0) for t in category_trials]

        plt.figure(figsize=(8, 4))
        plt.scatter(mus, atts, c=atts, cmap="viridis", edgecolors="k", alpha=0.8)
        plt.xscale("log")
        plt.axvline(x=best_mu, color="red", linestyle="--", label=f"Optimal μ = {best_mu:.5f}")
        plt.title(f"Step Size (μ) vs Batch Attenuation — {category.replace('_', ' ').title()}")
        plt.xlabel("Step Size (μ) [Log Scale]")
        plt.ylabel("Batch Avg Attenuation (dB)")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"results/optuna/plots/mu_vs_attenuation_{category}.png", dpi=300)
        plt.close()

        print(f"    --> Class Optimal μ   : {best_mu:.6f}")
        print(f"    --> Batch Avg Atten   : {mean_att:.2f} dB")
        print(f"    --> Batch Avg Conv    : {mean_conv:.1f} ms")
        print(f"    --> Tuning Runtime    : {runtime_sec}s")

    # Save Output Artifacts
    lookup_path = "results/optuna/optimal_params.json"
    with open(lookup_path, "w", encoding="utf-8") as f:
        json.dump(optimal_lookup, f, indent=4)

    stats_path = "results/optuna/study_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(study_stats, f, indent=4)

    csv_out_path = "results/optuna/trials_history.csv"
    pd.DataFrame(all_trials_records).to_csv(csv_out_path, index=False)

    print("\n" + "=" * 75)
    print("PRODUCTION OPTUNA TUNING COMPLETE!")
    print(f"  [✓] Lookup Table : {lookup_path}")
    print(f"  [✓] Study Stats  : {stats_path}")
    print(f"  [✓] Trial CSV    : {csv_out_path}")
    print(f"  [✓] Thesis Plots : results/optuna/plots/ (15 PNG figures generated)")
    print("=" * 75)


if __name__ == "__main__":
    run_optimization()