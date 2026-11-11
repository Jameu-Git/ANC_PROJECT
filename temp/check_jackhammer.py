"""
check_jackhammer.py
-------------------
Sweeps conservative step sizes (0.05 to 0.30) across 3 unseen jackhammer files
to find the universal stability sweet spot.
"""

import os
import pandas as pd
from baseline_fxlms import run_fxlms

CSV_PATH = os.path.join("data", "UrbanSound8K", "metadata", "UrbanSound8K.csv")
TEST_MUS = [0.05, 0.10, 0.15, 0.20, 0.30]

df = pd.read_csv(CSV_PATH)
jh_files = df[df["class"] == "jackhammer"]
test_samples = jh_files.sample(n=3, random_state=42)

print("=" * 70)
print("JACKHAMMER UNIVERSAL STABILITY SWEEP")
print("=" * 70)

for mu in TEST_MUS:
    print(f"\n[?] Testing Step Size μ = {mu:.2f}:")
    stable_count = 0
    total_att = 0.0

    for idx, row in test_samples.iterrows():
        file_name = row["slice_file_name"]
        fold = row["fold"]
        file_path = os.path.join("data", "UrbanSound8K", "audio", f"fold{fold}", file_name)

        try:
            res = run_fxlms(filepath=file_path, mu=mu, filter_length=128, show_plots=False)
            att = res["attenuation_db_active"]
            conv = res["convergence_time_ms"]

            if att > 0 and conv is not None:
                stable_count += 1
                total_att += att
                print(f"    --> {file_name}: STABLE ({att:.2f} dB, {conv:.1f} ms)")
            else:
                print(f"    --> {file_name}: DIVERGED")
        except Exception:
            print(f"    --> {file_name}: OVERFLOW / CRASH")

    avg_att = (total_att / stable_count) if stable_count > 0 else 0
    print(f"    ==> RESULT for μ={mu:.2f}: {stable_count}/3 Files Stable | Avg Attenuation: {avg_att:.2f} dB")

print("\n" + "=" * 70)