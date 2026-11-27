"""
pipeline.py
-----------
Phase 5 two-timescale pipeline (P04): per-sample FxLMS (fast loop) with a
per-sample step-size array mu_arr, plus the slow-loop mu schedules built from
classifier predictions on the reference signal x(n).

Spec: FYDP_Thesis_Reference_Document_V10.md Section 15.11.

- simulate():  array-based FxLMS loop, a copy of run_fxlms's loop body with
               per-sample mu, FxLMSDiverged instead of RuntimeError and an
               optional state for continuing a previous call. Filter weights
               are never reset: a mu change only changes mu_arr.
- compute_predictions(): windows [t - WINDOW, t) of x, t = WINDOW, WINDOW+hop, ...
- schedule_*(): build mu_arr (float64) and a swap log. A decision from the
               window ending at t applies from sample t + delay.
- run_all():   runs several schedules on one input with a shared d_all.
               Only FxLMSDiverged is caught and recorded; any other exception
               propagates.

No work is done at import time.
"""

import json
import os
import time

import numpy as np
from threadpoolctl import threadpool_limits

from baseline_fxlms import DIVERGENCE_ERROR_LIMIT

# =============================================================================
# CONSTANTS (V10 Section 15.11)
# =============================================================================
SR = 16000
WINDOW = 16000          # 1.0 s classifier context
HOP = 1600              # 100 ms hop
DELAY = 240             # 15 ms decision delay
K_SMOOTH = 3            # identical consecutive predictions needed for a swap
FILTER_LENGTH = 128

GLOBAL_MU_PATH = os.path.join("results", "optuna_global", "global_mu.json")


def _default_paths():
    """P, S, S_hat exactly as run_fxlms's defaults."""
    P = np.zeros(64)
    P[12] = 1.0
    P[13] = 0.5
    P[14] = 0.2

    S = np.zeros(32)
    S[5] = 1.0
    S[6] = 0.3

    S_hat = S.copy()
    return P, S, S_hat


P, S, S_hat = _default_paths()


# =============================================================================
# 1. DIVERGENCE EXCEPTION
# =============================================================================
class FxLMSDiverged(RuntimeError):
    """Raised by simulate() under the same conditions as run_fxlms's RuntimeError.

    Attributes
    ----------
    sample : int      index of the failing sample (within this call)
    abs_e : float     |e[sample]|, or nan if e[sample] is not finite
    reason : str      "error_bound", "nonfinite_error" or "nonfinite_weights"
    e_partial : np.ndarray   error signal up to and including the failing sample
    """

    def __init__(self, message, sample, abs_e, reason, e_partial=None):
        super().__init__(message)
        self.sample = int(sample)
        self.abs_e = float(abs_e)
        self.reason = str(reason)
        self.e_partial = e_partial


# =============================================================================
# 2. FAST LOOP: FxLMS WITH PER-SAMPLE MU
# =============================================================================
def simulate(x, mu_arr, d_all=None, state=None):
    """Run FxLMS on x with step size mu_arr[n] at sample n.

    Parameters
    ----------
    x : 1-D float array as loaded (not cast).
    mu_arr : float64 array, len(x); mu_arr[n] is used in the update at sample n.
    d_all : optional primary-path disturbance; default np.convolve(x, P)[:len(x)].
    state : optional dict (W, x_history, x_prime_history, y_history) from a
            previous call, to continue it. Not modified (copied).

    Returns
    -------
    dict with e (float64, len(x)), W, d_all, state.

    Raises
    ------
    FxLMSDiverged (same conditions and order as run_fxlms), with e_partial.
    ValueError for malformed inputs.
    """
    if np.ndim(x) != 1:
        raise ValueError(f"x must be 1-D, got shape {np.shape(x)}")
    N = len(x)

    mu_arr = np.asarray(mu_arr)
    if mu_arr.ndim != 1 or len(mu_arr) != N:
        raise ValueError(f"mu_arr must be 1-D of length {N}, got shape {mu_arr.shape}")
    if mu_arr.dtype != np.float64:
        raise ValueError(f"mu_arr must be float64, got {mu_arr.dtype}")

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
# 3. MU SOURCES
# =============================================================================
def load_mu_global(path=GLOBAL_MU_PATH):
    """Tuned global mu from results/optuna_global/global_mu.json (never hard-coded)."""
    with open(path, "r", encoding="utf-8") as f:
        return float(json.load(f)["optimal_mu"])


def load_mu_table(clf):
    """Per-class mu table through FrozenClassifier."""
    return {c: clf.mu_for(c) for c in clf.class_order}


# =============================================================================
# 4. SLOW LOOP: PREDICTIONS ON x(n)
# =============================================================================
def compute_predictions(x, clf, hop=HOP):
    """Classify windows x[t - WINDOW : t] for t = WINDOW, WINDOW + hop, ... <= len(x).

    Returns (preds, timings). preds: list of {"t", "pred", "probs"}.
    timings: per-call seconds of clf.predict_proba (perf_counter); kept
    separate and never used for scheduling.
    """
    if np.ndim(x) != 1:
        raise ValueError(f"x must be 1-D, got shape {np.shape(x)}")
    hop = int(hop)
    if hop <= 0:
        raise ValueError(f"hop must be positive, got {hop}")

    preds, timings = [], []
    with threadpool_limits(1):
        t = WINDOW
        while t <= len(x):
            window = x[t - WINDOW:t]
            t0 = time.perf_counter()
            probs, pred = clf.predict_proba(window)
            timings.append(time.perf_counter() - t0)
            preds.append({"t": int(t), "pred": pred, "probs": probs})
            t += hop
    return preds, timings


# =============================================================================
# 5. SCHEDULES -> (mu_arr, swap_log)
# =============================================================================
def _apply_swaps(n, mu_start, swap_log):
    """Build mu_arr from the in-signal swaps (in order of application)."""
    mu_arr = np.full(n, float(mu_start), dtype=np.float64)
    for s in swap_log:
        if s["applied_in_signal"]:
            mu_arr[s["applied"]:] = s["new_mu"]
    return mu_arr


def _swap(t, applied, n, old_mu, new_mu, old_class, new_class):
    return {
        "t": None if t is None else int(t),
        "applied": int(applied),
        "old_mu": float(old_mu),
        "new_mu": float(new_mu),
        "old_class": old_class,
        "new_class": new_class,
        "applied_in_signal": bool(applied < n),
    }


def _check_preds(preds):
    ts = [p["t"] for p in preds]
    if any(b <= a for a, b in zip(ts, ts[1:])):
        raise ValueError("prediction times must be strictly increasing")


def schedule_fixed(n, mu):
    return np.full(int(n), float(mu), dtype=np.float64), []


def schedule_one_shot(n, preds, mu_table, mu_start, delay=DELAY):
    """mu_start until the first prediction (t = WINDOW) takes effect at t + delay,
    then that class's mu to the end."""
    n = int(n)
    swap_log = []
    if preds:
        p0 = preds[0]
        if p0["t"] != WINDOW:
            raise ValueError(f"first prediction must end at t = {WINDOW}, got {p0['t']}")
        cls = p0["pred"]
        swap_log.append(_swap(p0["t"], p0["t"] + delay, n,
                              mu_start, mu_table[cls], None, cls))
    return _apply_swaps(n, mu_start, swap_log), swap_log


def schedule_periodic(n, preds, mu_table, mu_start, k, delay=DELAY):
    """Smoothed periodic schedule.

    The current class starts as None (mu = mu_start). A switch happens when the
    streak of identical consecutive predictions has a class different from the
    current class and its length reaches k; the new mu applies from t + delay of
    the window that completed the streak. k = 1 is the unsmoothed run. A swap
    whose applied index >= n is logged (applied_in_signal False) but not applied;
    the current class still changes, so it is logged once.
    """
    n = int(n)
    k = int(k)
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    _check_preds(preds)

    swap_log = []
    current_class, current_mu = None, float(mu_start)
    streak_class, streak_len = None, 0
    for p in preds:
        cls = p["pred"]
        if cls == streak_class:
            streak_len += 1
        else:
            streak_class, streak_len = cls, 1
        if streak_class != current_class and streak_len >= k:
            new_mu = float(mu_table[streak_class])
            swap_log.append(_swap(p["t"], p["t"] + delay, n,
                                  current_mu, new_mu, current_class, streak_class))
            current_class, current_mu = streak_class, new_mu
    return _apply_swaps(n, mu_start, swap_log), swap_log


def schedule_true_class(n, boundaries, seg_classes, mu_table, mu_start, start=WINDOW + DELAY):
    """Diagnostic run: mu_start for indices < start; afterwards the mu of the true
    class of each sample. A sample index >= boundary belongs to the next segment.
    Switches exactly at boundaries, no delay. Swaps are logged only where the
    class (and so mu) actually changes; "t" is None (no prediction involved)."""
    n = int(n)
    boundaries = [int(b) for b in boundaries]
    if len(seg_classes) != len(boundaries) + 1:
        raise ValueError("seg_classes must have len(boundaries) + 1 entries")
    if any(b2 <= b1 for b1, b2 in zip(boundaries, boundaries[1:])):
        raise ValueError("boundaries must be strictly increasing")

    def seg_of(idx):
        return int(np.searchsorted(boundaries, idx, side="right"))

    swap_log = []
    cur_class, cur_mu = None, float(mu_start)
    events = [start] + [b for b in boundaries if b > start]
    for idx in events:
        cls = seg_classes[seg_of(idx)]
        if cls != cur_class:
            new_mu = float(mu_table[cls])
            swap_log.append(_swap(None, idx, n, cur_mu, new_mu, cur_class, cls))
            cur_class, cur_mu = cls, new_mu
    return _apply_swaps(n, mu_start, swap_log), swap_log


# =============================================================================
# 6. RUN ALL
# =============================================================================
def default_runs(mu_global=None):
    """The six runs of V10 15.11. mu_global defaults to load_mu_global()."""
    if mu_global is None:
        mu_global = load_mu_global()
    return [
        ("fixed_0.0059", "fixed", {"mu": 0.0059}),
        ("tuned_fixed", "fixed", {"mu": mu_global}),
        ("one_shot", "one_shot", {}),
        ("periodic", "periodic", {"k": K_SMOOTH}),
        ("true_class", "true_class", {}),
        ("periodic_unsmoothed", "periodic", {"k": 1}),
    ]


def _build_schedule(kind, params, n, preds, mu_table, mu_global,
                    boundaries, seg_classes, delay):
    if kind == "fixed":
        return schedule_fixed(n, params["mu"])
    if kind == "one_shot":
        return schedule_one_shot(n, preds, mu_table, mu_global, delay=delay)
    if kind == "periodic":
        return schedule_periodic(n, preds, mu_table, mu_global, params["k"], delay=delay)
    if kind == "true_class":
        if boundaries is None or seg_classes is None:
            raise ValueError("true_class run needs boundaries and seg_classes")
        return schedule_true_class(n, boundaries, seg_classes, mu_table, mu_global,
                                   start=params.get("start", WINDOW + DELAY))
    raise ValueError(f"unknown run kind: {kind!r}")


def _divergence_record(exc, mu_arr, swap_log, boundaries, seg_classes):
    s = exc.sample
    applied = [w for w in swap_log if w["applied_in_signal"] and w["applied"] <= s]
    last = applied[-1] if applied else None
    rec = {
        "sample": s,
        "time_s": s / SR,
        "abs_e": exc.abs_e,
        "reason": exc.reason,
        "message": str(exc),
        "mu_in_use": float(mu_arr[s]),
        "last_swap_applied": None if last is None else last["applied"],
        "time_since_last_swap_s": None if last is None else (s - last["applied"]) / SR,
        "active_class": None if last is None else last["new_class"],
    }
    if boundaries is not None:
        seg = int(np.searchsorted([int(b) for b in boundaries], s, side="right"))
        rec["segment_index"] = seg
        rec["true_class"] = seg_classes[seg] if seg_classes is not None else None
    return rec


def run_all(x, runs, preds, mu_table, mu_global, boundaries=None, seg_classes=None,
            delay=DELAY):
    """Run each (name, kind, params) on x with a shared d_all.

    Returns {name: {"kind", "params", "status", "e", "mu_arr", "swap_log",
    "divergence", "W", "d_all"}}. Only FxLMSDiverged is caught (status
    "diverged", e = error up to and including the failing sample).
    """
    if np.ndim(x) != 1:
        raise ValueError(f"x must be 1-D, got shape {np.shape(x)}")
    n = len(x)
    d_all = np.convolve(x, P, mode="full")[:n]

    names = [r[0] for r in runs]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate run names: {names}")

    results = {}
    for name, kind, params in runs:
        mu_arr, swap_log = _build_schedule(kind, params, n, preds, mu_table, mu_global,
                                           boundaries, seg_classes, delay)
        res = {"kind": kind, "params": dict(params), "mu_arr": mu_arr,
               "swap_log": swap_log, "d_all": d_all}
        try:
            out = simulate(x, mu_arr, d_all=d_all)
        except FxLMSDiverged as exc:
            res.update(status="diverged", e=exc.e_partial, W=None,
                       divergence=_divergence_record(exc, mu_arr, swap_log,
                                                     boundaries, seg_classes))
        else:
            res.update(status="completed", e=out["e"], W=out["W"], divergence=None)
        results[name] = res
    return results


if __name__ == "__main__":
    print(
        "pipeline.py: library module (P04). Import simulate, compute_predictions,\n"
        "schedule_fixed / schedule_one_shot / schedule_periodic / schedule_true_class,\n"
        "run_all and default_runs. Tests: test_pipeline.py. Nothing is run here."
    )
