"""
baseline_fxlms.py
-----------------
Classical Fixed-Step Filtered-x Least Mean Squares (FxLMS) Baseline
Implementation for Active Noise Control (ANC).

Phase 2 Baseline Implementation incorporating:
- Peak-anchored convergence time detection (resolves 0.0ms false convergence).
- Sliced history buffer optimization (eliminates redundant x_filtered_history).
- Dual-metric attenuation calculation (Full clip vs. Active noise region).
- Exception-gated early divergence protection (prevents NaN/Inf array corruption).
"""

import json
import os
import librosa
import matplotlib.pyplot as plt
import numpy as np

# Operational safety threshold for normalized audio [-1, 1]
DIVERGENCE_ERROR_LIMIT = 10.0


def run_fxlms(
    filepath,
    mu=0.0059,
    filter_length=128,
    P=None,
    S=None,
    S_hat=None,
    mse_window=200,
    active_threshold_ratio=0.05,
    show_plots=True,
):
    """Executes the classical Fixed-Step FxLMS algorithm on an audio file.

    Parameters
    ----------
    filepath : str
        Path to the input WAV audio file.
    mu : float, optional
        Fixed step-size adaptation parameter (default: 0.0059).
    filter_length : int, optional
        Number of taps in the control adaptive filter W (default: 128).
    P : np.ndarray, optional
        Primary path impulse response. If None, default 64-tap response is used.
    S : np.ndarray, optional
        Secondary path impulse response. If None, default 32-tap response is used.
    S_hat : np.ndarray, optional
        Estimated secondary path impulse response. If None, defaults to S.copy().
    mse_window : int, optional
        Moving-average window length for MSE calculation (default: 200).
    active_threshold_ratio : float, optional
        Ratio of maximum peak amplitude to determine active signal region (default: 0.05).
    show_plots : bool, optional
        Whether to display interactive Matplotlib figure windows (default: True).

    Returns
    -------
    dict
        Dictionary containing metrics, convergence details, hyperparameters, signals, and weights.
    """

    # =========================================================================
    # 1. AUDIO LOADING & INITIALIZATION
    # =========================================================================
    x, sr = librosa.load(filepath, sr=16000, duration=2.0)
    N = len(x)

    if P is None:
        P = np.zeros(64)
        P[12] = 1.0
        P[13] = 0.5
        P[14] = 0.2

    if S is None:
        S = np.zeros(32)
        S[5] = 1.0
        S[6] = 0.3

    if S_hat is None:
        S_hat = S.copy()

    assert filter_length >= len(S_hat), (
        f"filter_length ({filter_length}) must be >= len(S_hat) ({len(S_hat)}) "
        f"to allow sliced x_history buffer access."
    )

    # Pre-calculate primary path disturbance d(n)
    d_all = np.convolve(x, P, mode="full")[:N]

    W = np.zeros(filter_length)

    # Buffers
    x_history = np.zeros(filter_length)
    x_prime_history = np.zeros(filter_length)
    y_history = np.zeros(len(S))
    e = np.zeros(N)

    len_S_hat = len(S_hat)

    # =========================================================================
    # 2. MAIN ADAPTATION LOOP (WITH EARLY DIVERGENCE GUARDS)
    # =========================================================================
    for n in range(N):
        # Update raw reference input history
        x_history[1:] = x_history[:-1]
        x_history[0] = x[n]

        # Compute adaptive anti-noise y(n)
        y_n = np.dot(W, x_history)

        # Secondary path acoustic propagation y'(n)
        y_history[1:] = y_history[:-1]
        y_history[0] = y_n
        y_prime_n = np.dot(S, y_history)

        # Residual error at ear e(n)
        e[n] = d_all[n] - y_prime_n

        # --- DIVERGENCE GUARD 1 & 2: Error Finite & Error Bound Check ---
        if not np.isfinite(e[n]) or abs(e[n]) > DIVERGENCE_ERROR_LIMIT:
            raise RuntimeError(
                f"FxLMS diverged at sample {n}: Error magnitude exploded (|e| = {e[n]:.2f})."
            )

        # Filter reference input through S_hat using sliced x_history (No extra buffer needed)
        x_prime_n = np.dot(S_hat, x_history[:len_S_hat])

        # Update Filtered-x history buffer
        x_prime_history[1:] = x_prime_history[:-1]
        x_prime_history[0] = x_prime_n

        # Weight adaptation step
        W += mu * e[n] * x_prime_history

        # --- DIVERGENCE GUARD 3: Filter Weight Overflow Check ---
        if not np.all(np.isfinite(W)):
            raise RuntimeError(
                f"FxLMS diverged at sample {n}: Filter weights exploded to Inf/NaN."
            )

    # =========================================================================
    # 3. PERFORMANCE METRICS & ACTIVE-REGION ATTENUATION
    # =========================================================================
    power_d_full = np.mean(d_all**2)
    power_e_full = np.mean(e**2)
    attenuation_db_full = (
        10 * np.log10(power_d_full / power_e_full) if power_e_full > 0 else 0.0
    )

    # Detect active noise region
    activity_threshold = active_threshold_ratio * np.max(np.abs(d_all))
    active_indices = np.where(np.abs(d_all) >= activity_threshold)[0]

    if len(active_indices) > 0:
        power_d_active = np.mean(d_all[active_indices] ** 2)
        power_e_active = np.mean(e[active_indices] ** 2)
        attenuation_db_active = (
            10 * np.log10(power_d_active / power_e_active)
            if power_e_active > 0
            else 0.0
        )
    else:
        attenuation_db_active = attenuation_db_full

    # Vectorized Moving-Average MSE calculation
    e_squared = e**2
    cumsum_e2 = np.pad(np.cumsum(e_squared), (1, 0))
    indices = np.arange(N)
    starts = np.maximum(0, indices - mse_window + 1)
    counts = (indices + 1) - starts
    mse = (cumsum_e2[indices + 1] - cumsum_e2[starts]) / counts

    # =========================================================================
    # 4. PEAK-ANCHORED CONVERGENCE TIME CALCULATION
    # =========================================================================
    convergence_sample = None
    convergence_time_ms = None
    peak_sample = None

    if len(active_indices) > 0:
        signal_start = active_indices[0]

        # Search for peak MSE in a window following signal onset (first 2000 active samples)
        peak_search_end = min(signal_start + 2000, N)
        relative_peak = np.argmax(mse[signal_start:peak_search_end])
        peak_sample = signal_start + relative_peak
        peak_mse = mse[peak_sample]

        # Target: 10% of PEAK MSE (-10 dB settling)
        target_mse = 0.10 * peak_mse

        # Search for convergence strictly AFTER the peak
        post_peak_indices = np.where(
            (np.arange(N) > peak_sample) & (mse <= target_mse)
        )[0]

        if len(post_peak_indices) > 0:
            convergence_sample = int(post_peak_indices[0])
            # Convergence time measured from PEAK disturbance to 10% MSE settling
            convergence_time_ms = float(
                ((convergence_sample - peak_sample) / sr) * 1000.0
            )

    # =========================================================================
    # 5. PLOTTING & SAVE GRAPHICS
    # =========================================================================
    if show_plots:
        os.makedirs("results/plots", exist_ok=True)
        time_axis = np.arange(N) / sr

        plt.figure(figsize=(10, 4))
        plt.plot(time_axis, d_all, label="Primary Signal d(n)", alpha=0.6)
        plt.plot(time_axis, e, label="Residual Error e(n)", alpha=0.8)
        plt.title(
            f"FxLMS Baseline Waveforms (μ = {mu}, N = {filter_length} | Active Attenuation = {attenuation_db_active:.2f} dB)"
        )
        plt.xlabel("Time (s)")
        plt.ylabel("Amplitude")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend(loc="upper right")
        plt.tight_layout()
        plt.savefig("results/plots/baseline_waveform.png", dpi=300)

        plt.figure(figsize=(10, 4))
        plt.plot(time_axis, mse, color="blue", label="Moving-Average MSE")
        if peak_sample is not None:
            plt.plot(
                time_axis[peak_sample],
                mse[peak_sample],
                "go",
                markersize=6,
                label="Peak Error Onset",
            )
        if convergence_sample is not None:
            plt.axvline(
                x=time_axis[convergence_sample],
                color="red",
                linestyle="--",
                linewidth=1.5,
                label=f"Convergence ({convergence_time_ms:.1f} ms post-peak)",
            )
        plt.title("FxLMS Moving-Average Mean Squared Error (MSE)")
        plt.xlabel("Time (s)")
        plt.ylabel("MSE")
        plt.yscale("log")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend(loc="upper right")
        plt.tight_layout()
        plt.savefig("results/plots/baseline_mse.png", dpi=300)

        plt.show()
    else:
        plt.close("all")

    return {
        "mu": float(mu),
        "filter_length": int(filter_length),
        "attenuation_db": float(attenuation_db_full),
        "attenuation_db_active": float(attenuation_db_active),
        "convergence_time_ms": convergence_time_ms,
        "convergence_sample": convergence_sample,
        "peak_sample": peak_sample,
        "mse": mse,
        "error": e,
        "primary": d_all,
        "weights": W,
        "sample_rate": sr,
    }


# =============================================================================
# MAIN EXECUTION ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    audio_path = "data/UrbanSound8K/audio/fold1/101415-3-0-2.wav"

    print(f"Loading file: {audio_path}")
    print("Running Classical FxLMS")
    print("Step size μ = 0.0059")
    print("Filter length = 128")

    try:
        results = run_fxlms(
            filepath=audio_path,
            mu=0.0059,
            filter_length=128,
            mse_window=200,
            active_threshold_ratio=0.05,
            show_plots=True,
        )

        print("\nSimulation complete.")
        print(f"Full Clip Attenuation   : {results['attenuation_db']:.2f} dB")
        print(f"Active Noise Attenuation: {results['attenuation_db_active']:.2f} dB")
        if results["convergence_time_ms"] is not None:
            print(f"Convergence time        : {results['convergence_time_ms']:.2f} ms (post-peak)")
        else:
            print("Convergence time        : Did not converge")

        os.makedirs("results/baseline", exist_ok=True)
        summary_path = "results/baseline/baseline_summary.json"

        summary_data = {
            "file": audio_path,
            "mu": results["mu"],
            "filter_length": results["filter_length"],
            "attenuation_db": results["attenuation_db"],
            "attenuation_db_active": results["attenuation_db_active"],
            "convergence_time_ms": results["convergence_time_ms"],
            "convergence_sample": results["convergence_sample"],
            "peak_sample": results["peak_sample"],
            "sample_rate": results["sample_rate"],
        }

        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary_data, f, indent=4)

        print(f"\nLocation of saved plots: results/plots/")
        print(f"Location of saved JSON : {summary_path}")

    except RuntimeError as err:
        print(f"\nSimulation Aborted: {err}")