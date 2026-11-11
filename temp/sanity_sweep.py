"""
sanity_sweep.py
----------------
Phase 2 Sanity Sweep: Evaluates baseline_fxlms.py across target noise categories
using UrbanSound8K metadata to locate sample files automatically.
"""

import os
import pandas as pd
from baseline_fxlms import run_fxlms

# Path to UrbanSound8K metadata
CSV_PATH = os.path.join("data", "UrbanSound8K", "metadata", "UrbanSound8K.csv")

# Target noise categories for thesis evaluation
TARGET_CATEGORIES = [
    "jackhammer",
]


def execute_sweep():
    if not os.path.exists(CSV_PATH):
        print(f"Error: Could not find metadata CSV at {CSV_PATH}")
        return

    # Load dataset index
    df = pd.read_csv(CSV_PATH)

    print("=" * 75)
    print("RUNNING BASELINE SANITY SWEEP ACROSS TARGET NOISE CATEGORIES")
    print("=" * 75)

    summary_list = []

    for category in TARGET_CATEGORIES:
        # Get the first sample clip matching this class
        matching_rows = df[df["class"] == category]

        if matching_rows.empty:
            print(f"Warning: No files found for category '{category}'")
            continue

        sample_row = matching_rows.iloc[0]
        fold = sample_row["fold"]
        file_name = sample_row["slice_file_name"]

        # Construct path to audio file
        file_path = os.path.join(
            "data", "UrbanSound8K", "audio", f"fold{fold}", file_name
        )

        print(f"\nTesting Category: [{category.upper()}] -> {file_name}")

        # Run FxLMS engine (show_plots=False suppresses plot pop-ups during batch runs)
        res = run_fxlms(
            filepath=file_path,
            mu=0.0059,
            filter_length=128,
            show_plots=False,
        )

        # Record metrics
        summary_list.append(
            {
                "Category": category,
                "File": file_name,
                "Full Atten (dB)": f"{res['attenuation_db']:.2f}",
                "Active Atten (dB)": f"{res['attenuation_db_active']:.2f}",
                "Conv Time (ms)": (
                    f"{res['convergence_time_ms']:.1f}"
                    if res["convergence_time_ms"] is not None
                    else "Did Not Converge"
                ),
            }
        )

    # Print clean terminal report
    print("\n" + "=" * 75)
    print("SANITY SWEEP RESULTS SUMMARY")
    print("=" * 75)
    print(
        f"{'Category':<18} | {'File':<18} | {'Full dB':<8} | {'Active dB':<9} | {'Conv (ms)':<15}"
    )
    print("-" * 75)
    for r in summary_list:
        print(
            f"{r['Category']:<18} | {r['File']:<18} | {r['Full Atten (dB)']:<8} | "
            f"{r['Active Atten (dB)']:<9} | {r['Conv Time (ms)']:<15}"
        )
    print("=" * 75)


if __name__ == "__main__":
    execute_sweep()