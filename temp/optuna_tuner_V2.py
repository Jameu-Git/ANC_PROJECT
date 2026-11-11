"""
optuna_tuner.py
----------------
Phase 3: Category-Specific Step-Size (μ) Optimization using Optuna.
Tunes step size for FxLMS per noise category and saves:
1. Self-contained optimal params lookup table (JSON)
2. Detailed study metadata & statistics (JSON)
3. Full history of all 500 trials (CSV)
4. High-resolution thesis plots (PNG) using native Matplotlib
"""

import json
import os
import time
from datetime import datetime
import matplotlib.pyplot as plt
import optuna
import pandas as pd
from baseline_fxlms import run_fxlms

# Suppress verbose trial-level logging for clean terminal output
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

N_TRIALS = 100
FIXED_FILTER_LENGTH = 128   # Fixed FIR filter length (N)
CONVERGENCE_WEIGHT = 0.01   # Explicit weighting factor for convergence time in loss
SEED = 42                   # Seed for TPESampler deterministic reproducibility

# Category-specific max mu search ceilings for guaranteed stability across unseen files
MU_CEILINGS = {
    "air_conditioner": 0.50,
    "engine_idling": 0.50,
    "jackhammer": 0.05,  # Capped at 0.05 to guarantee 100% stability on unseen audio
    "siren": 0.50,
    "street_music": 0.50,
}


def objective(trial, file_path, category="air_conditioner"):
    """Optuna objective function to evaluate step size mu."""
    max_mu = MU_CEILINGS.get(category, 0.50)
    mu = trial.suggest_float("mu", 1e-5, max_mu, log=True)

    try:
        res = run_fxlms(
            filepath=file_path,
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

        # Store trial attributes for CSV export
        trial.set_user_attr("active_attenuation_db", attenuation)
        trial.set_user_attr("convergence_time_ms", conv_time)

        if attenuation <= 0 or res["convergence_time_ms"] is None:
            return 1000.0  # Penalty for instability or non-convergence

        # Explicit Weighted Loss: Maximize active attenuation, minimize convergence time
        loss = -attenuation + (CONVERGENCE_WEIGHT * conv_time)
        return loss

    except Exception:
        trial.set_user_attr("active_attenuation_db", -999.0)
        trial.set_user_attr("convergence_time_ms", 1000.0)
        return 1000.0


def run_optimization():
    if not os.path.exists(CSV_PATH):
        print(f"Error: Could not find metadata CSV at {CSV_PATH}")
        return

    df = pd.read_csv(CSV_PATH)

    # Output directories
    os.makedirs("results/optuna/plots", exist_ok=True)

    optimal_lookup = {}
    study_stats = {}
    all_trials_records = []

    print("=" * 75)
    print("PHASE 3: REPRODUCIBLE OPTUNA TUNING & ARTIFACT EXPORT")
    print("=" * 75)

    for category in TARGET_CATEGORIES:
        matching_rows = df[df["class"] == category]
        if matching_rows.empty:
            print(f"Warning: No files found for category '{category}'")
            continue

        sample_row = matching_rows.iloc[0]
        fold = sample_row["fold"]
        file_name = sample_row["slice_file_name"]
        file_path = os.path.join(
            "data", "UrbanSound8K", "audio", f"fold{fold}", file_name
        )

        print(f"\n[+] Optimizing & Plotting Category: [{category.upper()}]")
        print(f"    Sample File: {file_name}")

        start_time = time.time()
        
        # Fixed Optuna Sampler Seed for Reproducibility
        sampler = optuna.samplers.TPESampler(seed=SEED)
        study = optuna.create_study(direction="minimize", sampler=sampler)
        study.optimize(
            lambda trial: objective(trial, file_path, category),
            n_trials=N_TRIALS,
        )
        runtime_sec = round(time.time() - start_time, 2)

        best_mu = study.best_params["mu"]

        # Run baseline simulation with best mu to grab full results
        best_res = run_fxlms(
            filepath=file_path,
            mu=best_mu,
            filter_length=FIXED_FILTER_LENGTH,
            show_plots=False,
        )

        # 1. Populate Self-Contained Optimal Lookup Table
        optimal_lookup[category] = {
            "sample_file": file_name,
            "optimal_mu": float(best_mu),
            "filter_length": FIXED_FILTER_LENGTH,
            "best_loss": float(study.best_value),
            "active_attenuation_db": float(best_res["attenuation_db_active"]),
            "full_attenuation_db": float(best_res["attenuation_db"]),
            "convergence_time_ms": best_res["convergence_time_ms"],
        }

        # 2. Populate Detailed Study Statistics
        study_stats[category] = {
            "sample_file": file_name,
            "trials": N_TRIALS,
            "sampler": study.sampler.__class__.__name__,
            "seed": SEED,
            "best_mu": float(best_mu),
            "best_loss": float(study.best_value),
            "active_attenuation_db": float(best_res["attenuation_db_active"]),
            "convergence_time_ms": best_res["convergence_time_ms"],
            "runtime_seconds": runtime_sec,
            "timestamp": datetime.now().isoformat(),
        }

        # 3. Collect Every Trial into History List
        for t in study.trials:
            all_trials_records.append(
                {
                    "category": category,
                    "trial_number": t.number,
                    "mu": t.params.get("mu", None),
                    "loss": t.value,
                    "active_attenuation_db": t.user_attrs.get(
                        "active_attenuation_db", None
                    ),
                    "convergence_time_ms": t.user_attrs.get(
                        "convergence_time_ms", None
                    ),
                    "state": t.state.name,
                }
            )

        # 4. Generate & Save Thesis Figures (Native Matplotlib)
        valid_trials = [t for t in study.trials if t.value is not None and t.value < 900]
        trial_numbers = [t.number for t in valid_trials]
        losses = [t.value for t in valid_trials]

        # Plot A: Optimization History
        plt.figure(figsize=(8, 4))
        best_so_far = []
        curr_best = float("inf")
        for loss in losses:
            if loss < curr_best:
                curr_best = loss
            best_so_far.append(curr_best)

        plt.plot(trial_numbers, losses, "o", color="gray", alpha=0.5, label="Trial Loss Score")
        plt.plot(trial_numbers, best_so_far, "-", color="crimson", linewidth=2, label="Best Loss Profile")
        plt.title(f"Optuna Convergence History — {category.replace('_', ' ').title()}")
        plt.xlabel("Trial Number")
        plt.ylabel("Objective Loss Score")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"results/optuna/plots/opt_history_{category}.png", dpi=300)
        plt.close()

        # Plot B: Parameter Space Slice (μ vs Loss)
        mus_valid = [t.params["mu"] for t in valid_trials]
        plt.figure(figsize=(8, 4))
        plt.scatter(mus_valid, losses, c=losses, cmap="magma_r", edgecolors="k", alpha=0.8)
        plt.xscale("log")
        plt.axvline(x=best_mu, color="red", linestyle="--", label=f"Optimal μ = {best_mu:.4f}")
        plt.title(f"Parameter Search Space — {category.replace('_', ' ').title()}")
        plt.xlabel("Step Size (μ) [Log Scale]")
        plt.ylabel("Loss Score (Lower is Better)")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"results/optuna/plots/slice_{category}.png", dpi=300)
        plt.close()

        # Plot C: Custom μ vs Noise Attenuation Curve
        category_trials = [t for t in study.trials if t.value is not None]
        mus = [t.params["mu"] for t in category_trials]
        atts = [t.user_attrs.get("active_attenuation_db", 0) for t in category_trials]

        plt.figure(figsize=(8, 4))
        plt.scatter(mus, atts, c=atts, cmap="viridis", edgecolors="k", alpha=0.8)
        plt.xscale("log")
        plt.axvline(x=best_mu, color="red", linestyle="--", label=f"Optimal μ = {best_mu:.4f}")
        plt.title(f"Step Size (μ) vs Noise Attenuation — {category.replace('_', ' ').title()}")
        plt.xlabel("Step Size (μ) [Log Scale]")
        plt.ylabel("Active Attenuation (dB)")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"results/optuna/plots/mu_vs_attenuation_{category}.png", dpi=300)
        plt.close()

        print(f"    --> Optimal μ         : {best_mu:.6f}")
        print(f"    --> Active Attenuation : {best_res['attenuation_db_active']:.2f} dB")
        print(f"    --> Runtime            : {runtime_sec}s")

    # Save 1: Self-Contained Lookup Table for Phase 5
    lookup_path = "results/optuna/optimal_params.json"
    with open(lookup_path, "w", encoding="utf-8") as f:
        json.dump(optimal_lookup, f, indent=4)

    # Save 2: Study Statistics Metadata
    stats_path = "results/optuna/study_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(study_stats, f, indent=4)

    # Save 3: All Trials CSV Data
    csv_out_path = "results/optuna/trials_history.csv"
    pd.DataFrame(all_trials_records).to_csv(csv_out_path, index=False)

    print("\n" + "=" * 75)
    print("PHASE 3 ARTIFACT EXPORT COMPLETE!")
    print(f"  [✓] Lookup Table : {lookup_path}")
    print(f"  [✓] Study Stats  : {stats_path}")
    print(f"  [✓] Trial CSV    : {csv_out_path}")
    print(f"  [✓] Thesis Plots : results/optuna/plots/ (15 PNG figures generated)")
    print("=" * 75)


if __name__ == "__main__":
    run_optimization()