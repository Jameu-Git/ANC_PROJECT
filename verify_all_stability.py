"""
verify_all_stability.py
-----------------------
Cross-validation script for all 5 target noise categories.
Loads optimal mu values from Phase 3 lookup table and evaluates filter 
stability & attenuation across 3 unseen audio clips per class.
"""

import json
import os
import pandas as pd
from baseline_fxlms import run_fxlms

CSV_PATH = os.path.join("data", "UrbanSound8K", "metadata", "UrbanSound8K.csv")
LOOKUP_PATH = os.path.join("results", "optuna", "optimal_params.json")

TARGET_CATEGORIES = [
    "air_conditioner",
    "engine_idling",
    "jackhammer",
    "siren",
    "street_music",
]

NUM_TEST_FILES = 3
SEED = 42


def run_all_checks():
    if not os.path.exists(CSV_PATH):
        print(f"Error: Metadata CSV not found at {CSV_PATH}")
        return

    if not os.path.exists(LOOKUP_PATH):
        print(f"Error: Lookup table not found at {LOOKUP_PATH}")
        return

    with open(LOOKUP_PATH, "r", encoding="utf-8") as f:
        optimal_params = json.load(f)

    df = pd.read_csv(CSV_PATH)

    print("=" * 80)
    print("CROSS-FILE STABILITY CHECK ACROSS ALL 5 NOISE CATEGORIES")
    print("=" * 80)

    summary_results = {}

    for category in TARGET_CATEGORIES:
        cat_data = optimal_params.get(category, {})
        optimal_mu = cat_data.get("optimal_mu")
        tuned_file = cat_data.get("sample_file")

        if optimal_mu is None:
            print(f"\n[!] Skipping {category}: missing optimal_mu in JSON.")
            continue

        print(f"\n[+] Category: [{category.upper()}] | Testing μ = {optimal_mu:.6f}")
        print(f"    Tuned File: {tuned_file}")

        # Get unseen files for this category (excluding the file used during tuning)
        matching_files = df[
            (df["class"] == category) & (df["slice_file_name"] != tuned_file)
        ]

        if len(matching_files) < NUM_TEST_FILES:
            test_samples = matching_files
        else:
            test_samples = matching_files.sample(
                n=NUM_TEST_FILES, random_state=SEED
            )

        stable_count = 0
        total_att = 0.0
        total_conv = 0.0

        for idx, row in test_samples.iterrows():
            file_name = row["slice_file_name"]
            fold = row["fold"]
            file_path = os.path.join(
                "data", "UrbanSound8K", "audio", f"fold{fold}", file_name
            )

            try:
                res = run_fxlms(
                    filepath=file_path,
                    mu=optimal_mu,
                    filter_length=128,
                    show_plots=False,
                )

                att = res["attenuation_db_active"]
                conv = res["convergence_time_ms"]

                if att > 0 and conv is not None:
                    stable_count += 1
                    total_att += att
                    total_conv += conv
                    print(
                        f"    --> {file_name} (Fold {fold}): STABLE "
                        f"| Atten: {att:.2f} dB | Conv: {conv:.1f} ms"
                    )
                else:
                    print(
                        f"    --> {file_name} (Fold {fold}): UNSTABLE / DIVERGED"
                    )

            except Exception as e:
                print(
                    f"    --> {file_name} (Fold {fold}): OVERFLOW / FAILED ({e})"
                )

        avg_att = (total_att / stable_count) if stable_count > 0 else 0.0
        avg_conv = (total_conv / stable_count) if stable_count > 0 else 0.0

        summary_results[category] = {
            "mu": optimal_mu,
            "stable_ratio": f"{stable_count}/{len(test_samples)}",
            "avg_attenuation_db": avg_att,
            "avg_convergence_ms": avg_conv,
        }

    # Print Final Consolidated Table
    print("\n" + "=" * 80)
    print("FINAL CROSS-VALIDATION SUMMARY")
    print("=" * 80)
    print(
        f"{'Category':<18} | {'Optimal μ':<10} | {'Stability':<10} | "
        f"{'Avg Attenuation':<16} | {'Avg Conv Time'}"
    )
    print("-" * 80)

    for cat, res in summary_results.items():
        print(
            f"{cat:<18} | {res['mu']:<10.5f} | {res['stable_ratio']:<10} | "
            f"{res['avg_attenuation_db']:<13.2f} dB | {res['avg_convergence_ms']:.1f} ms"
        )
    print("=" * 80)


if __name__ == "__main__":
    run_all_checks()