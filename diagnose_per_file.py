"""
diagnose_per_file.py
--------------------
Per-file diagnostic script to analyze convergence behavior across the exact 
K=10 training files per category from Phase 3 Optuna tuning.
Determines whether siren and street_music convergence times are an ARTIFACT
of batch averaging / penalty or a STRUCTURAL property of the noise categories.
"""

import json
import os
import sys
import numpy as np
import pandas as pd
from baseline_fxlms import run_fxlms

CSV_PATH = os.path.join("data", "UrbanSound8K", "metadata", "UrbanSound8K.csv")
OPTIMAL_PARAMS_PATH = os.path.join("results", "optuna", "optimal_params.json")
STUDY_STATS_PATH = os.path.join("results", "optuna", "study_stats.json")
OUTPUT_CSV = os.path.join("results", "optuna", "per_file_diagnostic.csv")
OUTPUT_TXT = os.path.join("results", "optuna", "per_file_diagnostic.txt")

TARGET_CATEGORIES = [
    "air_conditioner",
    "engine_idling",
    "jackhammer",
    "siren",
    "street_music",
]
SEED = 42
K_TRAIN_SAMPLES = 10
FIXED_FILTER_LENGTH = 128


def main():
    if not os.path.exists(CSV_PATH):
        print(f"Error: Metadata CSV not found at {CSV_PATH}")
        sys.exit(1)

    if not os.path.exists(OPTIMAL_PARAMS_PATH):
        print(f"Error: optimal_params.json not found at {OPTIMAL_PARAMS_PATH}")
        sys.exit(1)

    with open(OPTIMAL_PARAMS_PATH, "r", encoding="utf-8") as f:
        optimal_params = json.load(f)

    study_stats = {}
    if os.path.exists(STUDY_STATS_PATH):
        with open(STUDY_STATS_PATH, "r", encoding="utf-8") as f:
            study_stats = json.load(f)

    df = pd.read_csv(CSV_PATH)

    per_file_records = []
    category_summaries = {}
    mismatch_detected = False

    print("=" * 80)
    print("STARTING PER-FILE DIAGNOSTIC FOR PHASE 3 OPTUNA TUNING")
    print("=" * 80)

    for category in TARGET_CATEGORIES:
        cat_data = optimal_params.get(category, {})
        optimal_mu = cat_data.get("optimal_mu")
        json_att = cat_data.get("batch_avg_attenuation_db")
        json_conv = cat_data.get("batch_avg_convergence_ms")
        selection_crit = cat_data.get("selection_criterion", "")

        if optimal_mu is None:
            print(f"Error: Missing optimal_mu for {category}")
            sys.exit(1)

        # 1. Reconstruct exact training files as done in optuna_tuner.py
        matching_rows = df[df["class"] == category]
        train_samples = matching_rows.sample(
            n=min(K_TRAIN_SAMPLES, len(matching_rows)), random_state=SEED
        )

        sample_filenames = list(train_samples["slice_file_name"])

        # Cross-verify with study_stats.json if available
        if category in study_stats:
            stats_files = study_stats[category].get("train_files", [])
            if stats_files != sample_filenames:
                print(f"Warning: File list mismatch for category {category} with study_stats.json!")
                print(f"Sampled: {sample_filenames}")
                print(f"Stats:   {stats_files}")

        print(f"\nProcessing Category: [{category.upper()}] (μ = {optimal_mu:.6f})")

        tuner_atts = []
        tuner_convs = []

        cat_files_data = []

        for _, row in train_samples.iterrows():
            filename = row["slice_file_name"]
            fold = int(row["fold"])
            filepath = os.path.join("data", "UrbanSound8K", "audio", f"fold{fold}", filename)

            status = "unknown"
            raw_att = None
            raw_conv = None
            raw_peak_sample = None
            error_msg = None

            try:
                res = run_fxlms(
                    filepath=filepath,
                    mu=optimal_mu,
                    filter_length=FIXED_FILTER_LENGTH,
                    show_plots=False,
                )
                raw_att = float(res["attenuation_db_active"])
                raw_conv = float(res["convergence_time_ms"]) if res["convergence_time_ms"] is not None else None
                raw_peak_sample = res.get("peak_sample")

                if raw_conv is not None and raw_att > 0:
                    status = "converged"
                elif raw_conv is None:
                    status = "did not converge"
                else:
                    status = "negative attenuation"

            except Exception as e:
                status = "diverged"
                error_msg = str(e)

            # Exactly how tuner computed batch average in optuna_tuner.py:
            # Lines 168-177 in optuna_tuner.py:
            #   att = float(res["attenuation_db_active"])
            #   conv = float(res["convergence_time_ms"]) if res["convergence_time_ms"] else 1000.0
            #   if att <= 0:
            #       att = 0.0
            #       conv = 1000.0
            #   best_atts.append(att)
            #   best_convs.append(conv)
            # except:
            #   best_atts.append(0.0)
            #   best_convs.append(1000.0)
            if status == "diverged":
                tuner_att_val = 0.0
                tuner_conv_val = 1000.0
            else:
                att_val = raw_att
                conv_val = raw_conv if raw_conv is not None else 1000.0
                if att_val <= 0:
                    att_val = 0.0
                    conv_val = 1000.0
                tuner_att_val = att_val
                tuner_conv_val = conv_val

            tuner_atts.append(tuner_att_val)
            tuner_convs.append(tuner_conv_val)

            rec = {
                "category": category,
                "slice_file_name": filename,
                "fold": fold,
                "status": status,
                "raw_attenuation_db": round(raw_att, 4) if raw_att is not None else None,
                "raw_convergence_ms": round(raw_conv, 4) if raw_conv is not None else None,
                "tuner_attenuation_db": round(tuner_att_val, 4),
                "tuner_convergence_ms": round(tuner_conv_val, 4),
                "error_message": error_msg,
            }
            per_file_records.append(rec)
            cat_files_data.append(rec)

            conv_str = f"{raw_conv:.2f} ms" if raw_conv is not None else "N/A"
            att_str = f"{raw_att:.2f} dB" if raw_att is not None else "N/A"
            print(f"  [{status.upper():<16}] {filename} (Fold {fold}): Att = {att_str}, Conv = {conv_str}")

        # Compute category metrics
        repro_mean_att = float(np.mean(tuner_atts))
        repro_mean_conv = float(np.mean(tuner_convs))

        # Check reproduction against JSON
        att_diff = abs(repro_mean_att - json_att)
        conv_diff = abs(repro_mean_conv - json_conv)

        print(f"  --> Repro Batch Avg Attenuation: {repro_mean_att:.6f} dB (JSON: {json_att:.6f} dB, diff: {att_diff:.2e})")
        print(f"  --> Repro Batch Avg Convergence: {repro_mean_conv:.6f} ms (JSON: {json_conv:.6f} ms, diff: {conv_diff:.2e})")

        if att_diff > 1e-4 or conv_diff > 1e-4:
            print(f"  [!] MISMATCH DETECTED FOR {category}!")
            mismatch_detected = True
        else:
            print("  --> [✓] Exact match with optimal_params.json")

        # Converged-only statistics
        converged_files = [f for f in cat_files_data if f["status"] == "converged"]
        non_converged_files = [f for f in cat_files_data if f["status"] != "converged"]
        diverged_files = [f for f in cat_files_data if f["status"] == "diverged"]
        did_not_converge_files = [f for f in cat_files_data if f["status"] == "did not converge"]

        conv_times = [f["raw_convergence_ms"] for f in converged_files]
        conv_atts = [f["raw_attenuation_db"] for f in converged_files]

        if len(conv_times) > 0:
            conv_mean = float(np.mean(conv_times))
            conv_median = float(np.median(conv_times))
            conv_min = float(np.min(conv_times))
            conv_max = float(np.max(conv_times))
        else:
            conv_mean = conv_median = conv_min = conv_max = None

        category_summaries[category] = {
            "optimal_mu": optimal_mu,
            "json_batch_avg_attenuation_db": json_att,
            "repro_batch_avg_attenuation_db": repro_mean_att,
            "json_batch_avg_convergence_ms": json_conv,
            "repro_batch_avg_convergence_ms": repro_mean_conv,
            "repro_match": (att_diff <= 1e-4 and conv_diff <= 1e-4),
            "total_files": len(cat_files_data),
            "converged_count": len(converged_files),
            "non_converged_count": len(non_converged_files),
            "did_not_converge_count": len(did_not_converge_files),
            "diverged_count": len(diverged_files),
            "conv_mean_ms": conv_mean,
            "conv_median_ms": conv_median,
            "conv_min_ms": conv_min,
            "conv_max_ms": conv_max,
            "selection_criterion": selection_crit,
        }

    # Save to CSV
    df_results = pd.DataFrame(per_file_records)
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    df_results.to_csv(OUTPUT_CSV, index=False)
    print(f"\n[✓] Saved per-file detailed records to {OUTPUT_CSV}")

    # Build TXT report
    lines = []
    lines.append("=" * 80)
    lines.append("PER-FILE DIAGNOSTIC REPORT: PHASE 3 OPTUNA TUNING")
    lines.append("=" * 80)
    lines.append("")
    lines.append("1. VERIFICATION CHECK (REPRODUCTION vs JSON)")
    lines.append("-" * 80)
    lines.append(f"{'Category':<18} | {'Repro Att (dB)':<15} | {'JSON Att (dB)':<15} | {'Repro Conv (ms)':<16} | {'JSON Conv (ms)':<16} | {'Match'}")
    lines.append("-" * 80)
    for cat in TARGET_CATEGORIES:
        s = category_summaries[cat]
        match_str = "YES" if s["repro_match"] else "NO"
        lines.append(f"{cat:<18} | {s['repro_batch_avg_attenuation_db']:<15.4f} | {s['json_batch_avg_attenuation_db']:<15.4f} | {s['repro_batch_avg_convergence_ms']:<16.4f} | {s['json_batch_avg_convergence_ms']:<16.4f} | {match_str}")
    lines.append("-" * 80)
    lines.append("")

    lines.append("2. PER-CATEGORY CONVERGENCE STATISTICS")
    lines.append("-" * 80)
    lines.append(f"{'Category':<16} | {'Conv/Tot':<8} | {'Non-Conv':<8} | {'Median(ms)':<10} | {'Mean(ms)':<10} | {'Min(ms)':<8} | {'Max(ms)':<8} | {'Batch Avg'}")
    lines.append("-" * 80)
    for cat in TARGET_CATEGORIES:
        s = category_summaries[cat]
        c_tot = f"{s['converged_count']}/{s['total_files']}"
        non_c = str(s['non_converged_count'])
        med_s = f"{s['conv_median_ms']:.2f}" if s['conv_median_ms'] is not None else "N/A"
        mean_s = f"{s['conv_mean_ms']:.2f}" if s['conv_mean_ms'] is not None else "N/A"
        min_s = f"{s['conv_min_ms']:.2f}" if s['conv_min_ms'] is not None else "N/A"
        max_s = f"{s['conv_max_ms']:.2f}" if s['conv_max_ms'] is not None else "N/A"
        batch_s = f"{s['repro_batch_avg_convergence_ms']:.2f}"
        lines.append(f"{cat:<16} | {c_tot:<8} | {non_c:<8} | {med_s:<10} | {mean_s:<10} | {min_s:<8} | {max_s:<8} | {batch_s}")
    lines.append("-" * 80)
    lines.append("")

    lines.append("3. DETAILED PER-FILE BREAKDOWN FOR TARGET CATEGORIES")
    lines.append("-" * 80)
    for cat in ["siren", "street_music"]:
        lines.append(f"\n--- Category: {cat.upper()} (μ = {optimal_params[cat]['optimal_mu']:.6f}) ---")
        lines.append(f"{'Filename':<22} | {'Fold':<4} | {'Status':<16} | {'Raw Att(dB)':<12} | {'Raw Conv(ms)':<12} | {'Tuner Conv(ms)'}")
        lines.append("-" * 80)
        cat_recs = [r for r in per_file_records if r["category"] == cat]
        for r in cat_recs:
            r_att = f"{r['raw_attenuation_db']:.2f}" if r['raw_attenuation_db'] is not None else "N/A"
            r_conv = f"{r['raw_convergence_ms']:.2f}" if r['raw_convergence_ms'] is not None else "N/A"
            lines.append(f"{r['slice_file_name']:<22} | {r['fold']:<4} | {r['status']:<16} | {r_att:<12} | {r_conv:<12} | {r['tuner_convergence_ms']:.2f}")

    lines.append("\n" + "=" * 80)
    lines.append("4. CLASSIFICATION ANALYSIS (SIREN & STREET_MUSIC)")
    lines.append("-" * 80)

    # Classify siren
    siren_sum = category_summaries["siren"]
    siren_conv_files = [r for r in per_file_records if r["category"] == "siren" and r["status"] == "converged"]
    siren_above_200 = sum(1 for r in siren_conv_files if r["raw_convergence_ms"] > 200.0)
    siren_below_200 = sum(1 for r in siren_conv_files if r["raw_convergence_ms"] <= 200.0)

    # Classify street_music
    sm_sum = category_summaries["street_music"]
    sm_conv_files = [r for r in per_file_records if r["category"] == "street_music" and r["status"] == "converged"]
    sm_above_200 = sum(1 for r in sm_conv_files if r["raw_convergence_ms"] > 200.0)
    sm_below_200 = sum(1 for r in sm_conv_files if r["raw_convergence_ms"] <= 200.0)

    lines.append(f"SIREN Analysis:")
    lines.append(f"  Converged: {siren_sum['converged_count']}/10, Non-converged: {siren_sum['non_converged_count']}/10")
    lines.append(f"  Among converged files: Median = {siren_sum['conv_median_ms']:.2f} ms, Mean = {siren_sum['conv_mean_ms']:.2f} ms")
    lines.append(f"  Files <= 200ms: {siren_below_200}, Files > 200ms: {siren_above_200}")

    lines.append(f"\nSTREET_MUSIC Analysis:")
    lines.append(f"  Converged: {sm_sum['converged_count']}/10, Non-converged: {sm_sum['non_converged_count']}/10")
    lines.append(f"  Among converged files: Median = {sm_sum['conv_median_ms']:.2f} ms, Mean = {sm_sum['conv_mean_ms']:.2f} ms")
    lines.append(f"  Files <= 200ms: {sm_below_200}, Files > 200ms: {sm_above_200}")

    lines.append("\n" + "=" * 80)

    with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[✓] Saved readable text report to {OUTPUT_TXT}")

    if mismatch_detected:
        print("\n[!] WARNING: Numerical mismatch detected between reproduction and optimal_params.json!")
    else:
        print("\n[✓] All 5 categories perfectly reproduced and verified against optimal_params.json.")


if __name__ == "__main__":
    main()
