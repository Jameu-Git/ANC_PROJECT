"""
verify_targeted.py
------------------
Targeted check, no Optuna:
For street_music (mu = 0.0032197691575725365) and siren (mu = 0.02751804496272084)
with K=10 and the tuner's usual file selection:
Compute 'final' numbers via:
(a) OLD post-hoc recomputation path
(b) NEW user_attrs path
"""

import os
import numpy as np
import pandas as pd
from baseline_fxlms import run_fxlms
import optuna_tuner
import optuna_tuner_old

CSV_PATH = os.path.join("data", "UrbanSound8K", "metadata", "UrbanSound8K.csv")
SEED = 42
K_TRAIN_SAMPLES = 10
FIXED_FILTER_LENGTH = 128

TEST_CASES = [
    ("street_music", 0.0032197691575725365),
    ("siren", 0.02751804496272084),
]

class MockTrial:
    def __init__(self, fixed_mu):
        self.fixed_mu = fixed_mu
        self.user_attrs = {}

    def suggest_float(self, name, low, high, log=False):
        return self.fixed_mu

    def set_user_attr(self, key, value):
        self.user_attrs[key] = value

def main():
    df = pd.read_csv(CSV_PATH)
    print("=" * 70)
    print("RUNNING TARGETED VERIFICATION (OLD vs NEW PATH)")
    print("=" * 70)

    for category, mu in TEST_CASES:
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

        # (a) OLD post-hoc recomputation path
        best_atts, best_convs = [], []
        for path in file_paths:
            try:
                res = run_fxlms(
                    filepath=path,
                    mu=mu,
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

        old_mean_att = float(np.mean(best_atts))
        old_mean_conv = float(np.mean(best_convs))

        # (b) NEW user_attrs path via optuna_tuner.objective
        mock_trial = MockTrial(mu)
        search_att, search_conv = optuna_tuner.objective(mock_trial, file_paths)

        new_mean_att = float(mock_trial.user_attrs["post_hoc_attenuation_db"])
        new_mean_conv = float(mock_trial.user_attrs["post_hoc_convergence_ms"])

        print(f"\n[Category: {category}] (μ = {mu:.6f})")
        print(f"  OLD Path: Att = {old_mean_att:.6f} dB, Conv = {old_mean_conv:.6f} ms")
        print(f"  NEW Path: Att = {new_mean_att:.6f} dB, Conv = {new_mean_conv:.6f} ms")
        print(f"  Difference: Att = {abs(old_mean_att - new_mean_att):.2e}, Conv = {abs(old_mean_conv - new_mean_conv):.2e}")
        
        match = (abs(old_mean_att - new_mean_att) < 1e-9) and (abs(old_mean_conv - new_mean_conv) < 1e-9)
        print(f"  Match: {'EXACT MATCH [✓]' if match else 'MISMATCH [X]'}")

if __name__ == "__main__":
    main()
