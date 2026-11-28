"""
nfxlms.py
---------
P08: power-normalized FxLMS engine (the safeguard chosen after P07a).

The sample loop mirrors pipeline.simulate exactly (paths, buffers, order of
operations, divergence guards |e| > 10 and non-finite e or W). The only change
is the weight update:

    plain       W += mu_n * e[n] * xph
    normalized  E = np.dot(xph, xph)
                g = mu_n / (DELTA + E)          (Python float)
                W += g * e[n] * xph

xph is the filtered-reference history buffer x'(n), ..., x'(n - 127) after it
has been updated at sample n (the same buffer the plain update uses). E is
computed with np.dot at every sample (no running sum).

Zero-power case (only reachable with delta = 0): if delta + E == 0 the update
is skipped. E == 0 means xph is the zero vector, so no update is possible; with
delta = DELTA > 0 the branch is never taken and the formula above is applied
unchanged. (x'(n) = 0 for n = 0..4 always, since S_hat[0..4] = 0.)

Constants, fixed before any tuning of the normalized step size:
    DELTA         = 128 * 1e-3**2 = 1.28e-4  (regularizer: 128 taps at RMS 1e-3)
    MU_TILDE_LOW  = 1e-4   log-uniform search range for P09 (not used here)
    MU_TILDE_HIGH = 1.0

Reused from pipeline by import: FxLMSDiverged (raised unchanged; it subclasses
RuntimeError), P, S, S_hat, FILTER_LENGTH, SR, WINDOW, DELAY, load_mu_global,
the schedule builders (via pipeline._build_schedule) and the divergence record.

No work is done at import time.
"""

import math

import numpy as np

import pipeline
from baseline_fxlms import DIVERGENCE_ERROR_LIMIT
from pipeline import (DELAY, FILTER_LENGTH, P, S, S_hat, SR, WINDOW,  # noqa: F401
                      FxLMSDiverged, load_mu_global)

DELTA = 128 * 1e-3 ** 2          # 1.28e-4
MU_TILDE_LOW = 1e-4
MU_TILDE_HIGH = 1.0


def _check_delta(delta):
    delta = float(delta)
    if not math.isfinite(delta) or delta < 0.0:
        raise ValueError(f"delta must be finite and >= 0, got {delta!r}")
    return delta


# =============================================================================
# 1. ENGINE
# =============================================================================
def simulate_n(x, mu_arr, d_all=None, state=None, normalize=True, delta=DELTA):
    """pipeline.simulate with an optional power-normalized update.

    normalize=False reproduces pipeline.simulate bit for bit. normalize=True
    uses g = mu_arr[n] / (delta + ||xph||^2) in place of mu_arr[n].

    Returns dict with e (float64, len(x)), W, d_all, state.
    Raises pipeline.FxLMSDiverged (same conditions, order, message and
    attributes as pipeline.simulate), ValueError for malformed inputs.
    """
    if np.ndim(x) != 1:
        raise ValueError(f"x must be 1-D, got shape {np.shape(x)}")
    N = len(x)

    mu_arr = np.asarray(mu_arr)
    if mu_arr.ndim != 1 or len(mu_arr) != N:
        raise ValueError(f"mu_arr must be 1-D of length {N}, got shape {mu_arr.shape}")
    if mu_arr.dtype != np.float64:
        raise ValueError(f"mu_arr must be float64, got {mu_arr.dtype}")
    normalize = bool(normalize)
    delta = _check_delta(delta)

    filter_length = FILTER_LENGTH
    assert filter_length >= len(S_hat), (
        f"filter_length ({filter_length}) must be >= len(S_hat) ({len(S_hat)}) "
        f"to allow sliced x_history buffer access."
    )

    if d_all is None:
        d_all = np.convolve(x, P, mode="full")[:N]
    elif len(d_all) != N:
        raise ValueError(f"d_all must have length {N}, got {len(d_all)}")

    if state is None:
        W = np.zeros(filter_length)
        x_history = np.zeros(filter_length)
        x_prime_history = np.zeros(filter_length)
        y_history = np.zeros(len(S))
    else:
        W = np.array(state["W"], dtype=np.float64, copy=True)
        x_history = np.array(state["x_history"], dtype=np.float64, copy=True)
        x_prime_history = np.array(state["x_prime_history"], dtype=np.float64, copy=True)
        y_history = np.array(state["y_history"], dtype=np.float64, copy=True)

    e = np.zeros(N)
    len_S_hat = len(S_hat)

    # Python floats, the same type run_fxlms's scalar mu has.
    mu_list = mu_arr.tolist()

    for n in range(N):
        mu = mu_list[n]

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
            finite = bool(np.isfinite(e[n]))
            raise FxLMSDiverged(
                f"FxLMS diverged at sample {n}: Error magnitude exploded (|e| = {e[n]:.2f}).",
                sample=n,
                abs_e=abs(float(e[n])) if finite else float("nan"),
                reason="error_bound" if finite else "nonfinite_error",
                e_partial=e[: n + 1].copy(),
            )

        # Filter reference input through S_hat using sliced x_history (No extra buffer needed)
        x_prime_n = np.dot(S_hat, x_history[:len_S_hat])

        # Update Filtered-x history buffer
        x_prime_history[1:] = x_prime_history[:-1]
        x_prime_history[0] = x_prime_n

        # Weight adaptation step
        if normalize:
            E = float(np.dot(x_prime_history, x_prime_history))
            denom = delta + E
            if denom > 0.0:                 # denom == 0 only if delta == 0 and xph == 0
                g = mu / denom
                W += g * e[n] * x_prime_history
        else:
            W += mu * e[n] * x_prime_history

        # --- DIVERGENCE GUARD 3: Filter Weight Overflow Check ---
        if not np.all(np.isfinite(W)):
            raise FxLMSDiverged(
                f"FxLMS diverged at sample {n}: Filter weights exploded to Inf/NaN.",
                sample=n,
                abs_e=abs(float(e[n])),
                reason="nonfinite_weights",
                e_partial=e[: n + 1].copy(),
            )

    new_state = {
        "W": W.copy(),
        "x_history": x_history.copy(),
        "x_prime_history": x_prime_history.copy(),
        "y_history": y_history.copy(),
    }
    return {"e": e, "W": W, "d_all": d_all, "state": new_state}


# =============================================================================
# 2. FILE LEVEL (mirror of baseline_fxlms.run_fxlms, show_plots=False)
# =============================================================================
def run_file_n(filepath, mu, normalize=True, delta=DELTA, filter_length=128,
               mse_window=200, active_threshold_ratio=0.05):
    """run_fxlms(show_plots=False) with simulate_n as the loop.

    Loads with librosa.load(sr=16000, duration=2.0) and returns the same keys,
    computed with the same formulas. Raises pipeline.FxLMSDiverged (a
    RuntimeError subclass, same message) where run_fxlms raises RuntimeError.
    Only filter_length = 128 (the engine's fixed length) is accepted.
    """
    import librosa

    if int(filter_length) != FILTER_LENGTH:
        raise ValueError(f"filter_length must be {FILTER_LENGTH} (engine length), got {filter_length}")

    # 1. AUDIO LOADING & INITIALIZATION
    x, sr = librosa.load(filepath, sr=16000, duration=2.0)
    N = len(x)
    d_all = np.convolve(x, P, mode="full")[:N]

    # 2. MAIN ADAPTATION LOOP
    out = simulate_n(x, np.full(N, float(mu), dtype=np.float64), d_all=d_all,
                     normalize=normalize, delta=delta)
    e = out["e"]
    W = out["W"]

    # 3. PERFORMANCE METRICS & ACTIVE-REGION ATTENUATION
    power_d_full = np.mean(d_all**2)
    power_e_full = np.mean(e**2)
    attenuation_db_full = (
        10 * np.log10(power_d_full / power_e_full) if power_e_full > 0 else 0.0
    )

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

    e_squared = e**2
    cumsum_e2 = np.pad(np.cumsum(e_squared), (1, 0))
    indices = np.arange(N)
    starts = np.maximum(0, indices - mse_window + 1)
    counts = (indices + 1) - starts
    mse = (cumsum_e2[indices + 1] - cumsum_e2[starts]) / counts

    # 4. PEAK-ANCHORED CONVERGENCE TIME CALCULATION
    convergence_sample = None
    convergence_time_ms = None
    peak_sample = None

    if len(active_indices) > 0:
        signal_start = active_indices[0]
        peak_search_end = min(signal_start + 2000, N)
        relative_peak = np.argmax(mse[signal_start:peak_search_end])
        peak_sample = signal_start + relative_peak
        peak_mse = mse[peak_sample]
        target_mse = 0.10 * peak_mse
        post_peak_indices = np.where(
            (np.arange(N) > peak_sample) & (mse <= target_mse)
        )[0]
        if len(post_peak_indices) > 0:
            convergence_sample = int(post_peak_indices[0])
            convergence_time_ms = float(
                ((convergence_sample - peak_sample) / sr) * 1000.0
            )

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
# 3. RUN ALL (mirror of pipeline.run_all with simulate_n as the engine)
# =============================================================================
def run_all_n(x, runs, preds, mu_table, mu_global, boundaries=None, seg_classes=None,
              delay=DELAY, normalize=True, delta=DELTA):
    """pipeline.run_all semantics and return structure, engine simulate_n.

    Schedules come from pipeline's schedule functions; with normalize=True the
    mu values in runs / mu_table / mu_global are normalized step sizes. Only
    FxLMSDiverged is caught; any other exception propagates.
    """
    if np.ndim(x) != 1:
        raise ValueError(f"x must be 1-D, got shape {np.shape(x)}")
    delta = _check_delta(delta)
    n = len(x)
    d_all = np.convolve(x, P, mode="full")[:n]

    names = [r[0] for r in runs]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate run names: {names}")

    results = {}
    for name, kind, params in runs:
        mu_arr, swap_log = pipeline._build_schedule(kind, params, n, preds, mu_table, mu_global,
                                                    boundaries, seg_classes, delay)
        res = {"kind": kind, "params": dict(params), "mu_arr": mu_arr,
               "swap_log": swap_log, "d_all": d_all}
        try:
            out = simulate_n(x, mu_arr, d_all=d_all, normalize=normalize, delta=delta)
        except FxLMSDiverged as exc:
            res.update(status="diverged", e=exc.e_partial, W=None,
                       divergence=pipeline._divergence_record(exc, mu_arr, swap_log,
                                                              boundaries, seg_classes))
        else:
            res.update(status="completed", e=out["e"], W=out["W"], divergence=None)
        results[name] = res
    return results


if __name__ == "__main__":
    print(
        "nfxlms.py: library module (P08). Import simulate_n, run_file_n, run_all_n.\n"
        f"DELTA={DELTA!r}  MU_TILDE range=[{MU_TILDE_LOW}, {MU_TILDE_HIGH}]. "
        "Tests: test_nfxlms.py. Nothing is run here."
    )
