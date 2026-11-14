"""
optuna_tuner.py  --  Multi‑Objective (Attenuation ↑, Convergence ↓)
Phase 3: Full Production Multi‑File Step‑Size (μ) Optimization.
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

# Suppress clutter
warnings.filterwarnings("ignore", category=RuntimeWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

# Reproducibility & design constants
CSV_PATH = os.path.join("data", "UrbanSound8K", "metadata", "UrbanSound8K.csv")
TARGET_CATEGORIES = [
    "air_conditioner",
    "engine_idling",
    "jackhammer",
    "siren",
    "street_music",
]

# FULL PRODUCTION CONFIGURATION
N_TRIALS = 100               # 100 Optuna trials per category
K_TRAIN_SAMPLES = 10         # 10 audio files per trial
MAX_MU_CEILING = 0.50        # Upper search bound for μ
FIXED_FILTER_LENGTH = 128    # Fixed FIR filter length
MAX_ACCEPTABLE_CONVERGENCE_MS = 200.0   # Practical convergence limit for best-μ selection
SEED = 42                    # Deterministic seed


def objective(trial, file_paths):
    """
    Multi‑objective Optuna function:
        maximize batch‑average attenuation (dB),
        minimize batch‑average convergence time (ms).
    Divergent/error files are penalised with (0 dB, 1000 ms).
    """
    mu = trial.suggest_float("mu", 1e-5, MAX_MU_CEILING, log=True)

    batch_atts = []
    batch_convs = []
    post_atts = []
    post_convs = []
    per_file_raw_att = []
    per_file_raw_conv = []
    per_file_status = []

    for path in file_paths:
        try:
            res = run_fxlms(
                filepath=path,
                mu=mu,
                filter_length=FIXED_FILTER_LENGTH,
                show_plots=False,
            )

            att = float(res["attenuation_db_active"])
            conv = (
                float(res["convergence_time_ms"])
                if res["convergence_time_ms"] is not None
                else 1000.0
            )

            raw_conv = float(res["convergence_time_ms"]) if res["convergence_time_ms"] is not None else None
            per_file_raw_att.append(att)
            per_file_raw_conv.append(raw_conv)
            if raw_conv is not None and att > 0:
                per_file_status.append("converged")
            elif raw_conv is None:
                per_file_status.append("did not converge")
            else:
                per_file_status.append("negative attenuation")

            # If attenuation is zero or negative (or no convergence), mark as failure
            if att <= 0 or res["convergence_time_ms"] is None:
                batch_atts.append(0.0)
                batch_convs.append(1000.0)
            else:
                batch_atts.append(att)
                batch_convs.append(conv)

            # Post-hoc definition values
            post_conv = float(res["convergence_time_ms"]) if res["convergence_time_ms"] else 1000.0
            post_att = att
            if post_att <= 0:
                post_att = 0.0
                post_conv = 1000.0
            post_atts.append(post_att)
            post_convs.append(post_conv)

        except Exception:
            # RuntimeError (divergence) or any other exception
            per_file_raw_att.append(None)
            per_file_raw_conv.append(None)
            per_file_status.append("diverged")

            batch_atts.append(0.0)
            batch_convs.append(1000.0)

            post_atts.append(0.0)
            post_convs.append(1000.0)

    avg_att = sum(batch_atts) / len(batch_atts)
    avg_conv = sum(batch_convs) / len(batch_convs)

    mean_att_post = float(np.mean(post_atts))
    mean_conv_post = float(np.mean(post_convs))

    # Store for later inspection
    trial.set_user_attr("active_attenuation_db", avg_att)
    trial.set_user_attr("convergence_time_ms", avg_conv)
    trial.set_user_attr("per_file_raw_attenuation", per_file_raw_att)
    trial.set_user_attr("per_file_raw_convergence", per_file_raw_conv)
    trial.set_user_attr("per_file_status", per_file_status)
    trial.set_user_attr("post_hoc_attenuation_db", mean_att_post)
    trial.set_user_attr("post_hoc_convergence_ms", mean_conv_post)

    return avg_att, avg_conv   # maximize attenuation, minimize convergence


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
    print(f"PHASE 3: MULTI‑OBJECTIVE OPTUNA TUNING "
          f"({N_TRIALS} Trials, K={K_TRAIN_SAMPLES} Files/Category)")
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
        study = optuna.create_study(
            directions=["maximize", "minimize"],
            sampler=sampler,
        )
        study.optimize(
            lambda trial: objective(trial, file_paths),
            n_trials=N_TRIALS,
        )
        runtime_sec = round(time.time() - start_time, 2)

        # ---------- SELECT BEST μ WITH CONSTRAINT ----------
        valid_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        # Trials that meet the convergence threshold
        constrained = [
            t for t in valid_trials
            if t.user_attrs.get("convergence_time_ms", 1000) <= MAX_ACCEPTABLE_CONVERGENCE_MS
        ]
        if constrained:
            # Choose highest attenuation among those that converge quickly enough
            best_trial = max(constrained, key=lambda t: t.values[0])  # values[0] = attenuation
        else:
            # Fallback: minimal convergence time
            best_trial = min(valid_trials, key=lambda t: t.values[1])

        best_mu = best_trial.params["mu"]
        best_att = best_trial.values[0]
        best_conv = best_trial.values[1]

        # Read final numbers directly from best_trial.user_attrs (avoids recomputation)
        mean_att = float(best_trial.user_attrs["post_hoc_attenuation_db"])
        mean_conv = float(best_trial.user_attrs["post_hoc_convergence_ms"])

        # 1. Lookup table (for live pipeline)
        optimal_lookup[category] = {
            "optimal_mu": float(best_mu),
            "filter_length": FIXED_FILTER_LENGTH,
            "batch_avg_attenuation_db": mean_att,
            "batch_avg_convergence_ms": mean_conv,
            "train_sample_count": len(file_paths),
            "selection_criterion": f"max attenuation with convergence ≤ {MAX_ACCEPTABLE_CONVERGENCE_MS} ms"
                                  if constrained else "min convergence (no trial met threshold)",
        }

        # 2. Detailed study statistics
        study_stats[category] = {
            "train_files": list(train_samples["slice_file_name"]),
            "trials": N_TRIALS,
            "k_samples": len(file_paths),
            "sampler": study.sampler.__class__.__name__,
            "seed": SEED,
            "best_mu": float(best_mu),
            "best_attenuation": mean_att,
            "best_convergence": mean_conv,
            "pareto_front_size": len(study.best_trials),  # multi‑obj returns all Pareto‑optimal
            "runtime_seconds": runtime_sec,
            "timestamp": datetime.now().isoformat(),
        }

        # 3. Collect every trial
        for t in study.trials:
            all_trials_records.append(
                {
                    "category": category,
                    "trial_number": t.number,
                    "mu": t.params.get("mu", None),
                    "attenuation_db": t.values[0] if t.values else None,
                    "convergence_ms": t.values[1] if t.values else None,
                    "state": t.state.name,
                }
            )

        # ---------- PLOTS ----------
        # Extract data from all completed trials
        completed = [t for t in valid_trials]
        atts = [t.values[0] for t in completed]
        convs = [t.values[1] for t in completed]
        mus = [t.params["mu"] for t in completed]
        trial_nums = [t.number for t in completed]

        # Identify Pareto‑optimal trials
        pareto_trials = study.best_trials  # all non‑dominated
        pareto_att = [t.values[0] for t in pareto_trials]
        pareto_conv = [t.values[1] for t in pareto_trials]

        # A. Pareto front: attenuation vs convergence
        plt.figure(figsize=(8, 5))
        plt.scatter(convs, atts, c=trial_nums, cmap="viridis", alpha=0.7, edgecolors="k",
                    label="All trials")
        # Sort Pareto points for a clean line
        sorted_pareto = sorted(pareto_trials, key=lambda t: t.values[1])
        pareto_convs = [t.values[1] for t in sorted_pareto]
        pareto_atts = [t.values[0] for t in sorted_pareto]
        plt.plot(pareto_convs, pareto_atts, "r-o", lw=2, markersize=6, label="Pareto front")
        plt.scatter(best_conv, best_att, marker="D", s=100, c="gold", edgecolors="k",
                    label=f"Selected μ={best_mu:.5f}")
        plt.axvline(x=MAX_ACCEPTABLE_CONVERGENCE_MS, color="gray", linestyle="--",
                    label=f"Convergence limit ({MAX_ACCEPTABLE_CONVERGENCE_MS} ms)")
        plt.title(f"Pareto Front — {category.replace('_', ' ').title()}")
        plt.xlabel("Convergence Time (ms)   [lower is better]")
        plt.ylabel("Attenuation (dB)   [higher is better]")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.tight_layout()
        plt.savefig(f"results/optuna/plots/pareto_{category}.png", dpi=300)
        plt.close()

        # B. μ vs attenuation
        plt.figure(figsize=(8, 4))
        plt.scatter(mus, atts, c=atts, cmap="viridis", edgecolors="k", alpha=0.8)
        plt.xscale("log")
        plt.axvline(x=best_mu, color="red", linestyle="--", label=f"Optimal μ = {best_mu:.5f}")
        plt.title(f"Step Size (μ) vs Attenuation — {category.replace('_', ' ').title()}")
        plt.xlabel("Step Size (μ) [Log Scale]")
        plt.ylabel("Batch Avg Attenuation (dB)")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"results/optuna/plots/mu_vs_attenuation_{category}.png", dpi=300)
        plt.close()

        # C. μ vs convergence
        plt.figure(figsize=(8, 4))
        plt.scatter(mus, convs, c=convs, cmap="plasma_r", edgecolors="k", alpha=0.8)
        plt.xscale("log")
        plt.axvline(x=best_mu, color="red", linestyle="--", label=f"Optimal μ = {best_mu:.5f}")
        plt.title(f"Step Size (μ) vs Convergence — {category.replace('_', ' ').title()}")
        plt.xlabel("Step Size (μ) [Log Scale]")
        plt.ylabel("Batch Avg Convergence Time (ms)")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"results/optuna/plots/mu_vs_convergence_{category}.png", dpi=300)
        plt.close()

        print(f"    --> Optimal μ            : {best_mu:.6f}")
        print(f"    --> Batch Avg Attenuation: {mean_att:.2f} dB")
        print(f"    --> Batch Avg Convergence: {mean_conv:.1f} ms")
        print(f"    --> Tuning Runtime       : {runtime_sec}s")

    # ----- SAVE ARTEFACTS -----
    lookup_path = "results/optuna/optimal_params.json"
    with open(lookup_path, "w", encoding="utf-8") as f:
        json.dump(optimal_lookup, f, indent=4)

    stats_path = "results/optuna/study_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(study_stats, f, indent=4)

    csv_out_path = "results/optuna/trials_history.csv"
    pd.DataFrame(all_trials_records).to_csv(csv_out_path, index=False)

    print("\n" + "=" * 75)
    print("MULTI‑OBJECTIVE TUNING COMPLETE!")
    print(f"  [✓] Lookup Table : {lookup_path}")
    print(f"  [✓] Study Stats  : {stats_path}")
    print(f"  [✓] Trial CSV    : {csv_out_path}")
    print(f"  [✓] Thesis Plots : results/optuna/plots/ (Pareto front + per‑μ plots)")
    print("=" * 75)


if __name__ == "__main__":
    run_optimization()