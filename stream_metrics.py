"""
stream_metrics.py
-----------------
P05: measurement code for the stream results (V10 Section 15.11, decisions 6-8).

Pure functions on numpy arrays. Nothing is loaded, no FxLMS or classifier runs.

Conventions
- d: primary (ANC off) signal, length n. e: error (ANC on). A diverged run's e
  ends at the failing sample (inclusive), so e may be shorter than d;
  n_done = len(e).
- NR(a, b) over [a, b) = 10*log10(sum d^2 / sum e^2), float64 sums.
  sum e^2 = 0 -> +inf; sum d^2 = 0 -> nan. A span is usable only if b <= n_done.
- A sample index >= a boundary belongs to the next segment.
- Invalid input (bad span, short segment, unknown outcome, ...) raises
  ValueError: callers are expected to stop, not to substitute a value.
"""

import math
from typing import NamedTuple, Optional

import numpy as np

from pipeline import SR, WINDOW, DELAY

# =============================================================================
# CONSTANTS (fixed before any result; never change them)
# =============================================================================
START = 16240               # WINDOW + DELAY: first sample a decision can affect
TRANSITION = 16000          # 1.0 s transition part after a boundary
DIFF_MARGIN_DB = 0.5        # segment-difference margin
BLOCK = 1600                # 100 ms blocks for "worse than ANC off"
RMS_MIN = 0.001             # near-silent cut-off on RMS(d)
NR_WIN = 1600               # 100 ms speed window
NR_STEP = 160               # 10 ms between speed checks
NEED = 10                   # consecutive passing checks for "reached"
TIE_SAMPLES = 800           # 50 ms tie margin for time comparisons
EARLY = 8000                # 500 ms early-NR span
EARLY_MARGIN_DB = 0.5       # early-NR tie margin
CANDIDATES_DB = (3, 5, 8, 10, 12, 15)
REACH_RATE = 0.80

assert START == WINDOW + DELAY, (START, WINDOW, DELAY)

OUTCOMES = ("a", "b", "tie", "neither")


# =============================================================================
# HELPERS
# =============================================================================
def _int(x, name):
    try:
        return int(x.__index__())
    except AttributeError:
        raise ValueError(f"{name} must be an integer, got {x!r}") from None


def _sumsq(x, a, b):
    seg = np.asarray(x[a:b], dtype=np.float64)
    return float(np.sum(seg * seg))


def _rms(x, a, b):
    return math.sqrt(_sumsq(x, a, b) / (b - a))


def _check_de(d, e, n=None):
    if d.ndim != 1 or e.ndim != 1:
        raise ValueError("d and e must be 1-D")
    if len(e) > len(d):
        raise ValueError(f"len(e)={len(e)} > len(d)={len(d)}")
    if n is not None and len(d) != n:
        raise ValueError(f"len(d)={len(d)} != n={n}")


# =============================================================================
# 1. NOISE REDUCTION OVER A SPAN
# =============================================================================
def nr_db(d, e, a, b):
    """NR over [a, b) in dB. Raises ValueError if the span is empty, outside d,
    or not completed (b > n_done)."""
    d = np.asarray(d)
    e = np.asarray(e)
    _check_de(d, e)
    a = _int(a, "a")
    b = _int(b, "b")
    if not (0 <= a < b <= len(d)):
        raise ValueError(f"bad span [{a}, {b}) for len(d)={len(d)}")
    if b > len(e):
        raise ValueError(f"span [{a}, {b}) beyond n_done={len(e)}")
    sd = _sumsq(d, a, b)
    se = _sumsq(e, a, b)
    if sd == 0.0:
        return float("nan")
    if se == 0.0:
        return float("inf")
    return float(10.0 * math.log10(sd / se))


def _nr_or_none(d, e, a, b):
    return nr_db(d, e, a, b) if b <= len(e) else None


# =============================================================================
# 2-4. SEGMENTS
# =============================================================================
def startup_span():
    """The start-up period [0, START), reported separately."""
    return (0, START)


def segment_spans(boundaries, n):
    """[(START, b0), (b0, b1), ..., (b_last, n)]."""
    n = _int(n, "n")
    bs = [_int(b, "boundary") for b in boundaries]
    edges = [START] + bs + [n]
    for lo, hi in zip(edges[:-1], edges[1:]):
        if not lo < hi:
            raise ValueError(f"boundaries must satisfy START < b0 < ... < n: {edges}")
    return list(zip(edges[:-1], edges[1:]))


def segment_nr(d, e, boundaries, n):
    """NR per segment; None for a segment not fully completed (b > n_done)."""
    d = np.asarray(d)
    e = np.asarray(e)
    _check_de(d, e, n)
    return [_nr_or_none(d, e, a, b) for a, b in segment_spans(boundaries, n)]


def transition_settled(d, e, boundaries, n):
    """For each segment that begins at a boundary: (NR of [b, b+TRANSITION),
    NR of [b+TRANSITION, seg_end)); each part None if not completed.
    A segment with length <= TRANSITION (empty settled part) raises ValueError."""
    d = np.asarray(d)
    e = np.asarray(e)
    _check_de(d, e, n)
    out = []
    for a, b in segment_spans(boundaries, n)[1:]:
        if b - a <= TRANSITION:
            raise ValueError(f"segment [{a}, {b}) not longer than TRANSITION={TRANSITION}")
        m = a + TRANSITION
        out.append((_nr_or_none(d, e, a, m), _nr_or_none(d, e, m, b)))
    return out


# =============================================================================
# 5. WORSE THAN ANC OFF
# =============================================================================
def worse_than_off(d, e, n):
    """Full BLOCK-sample blocks from START while block end <= n_done.
    Blocks with RMS(d) < RMS_MIN are skipped (counted). share_negative and the
    worst block are None if no block is used; the first of equal worst blocks
    is reported."""
    d = np.asarray(d)
    e = np.asarray(e)
    _check_de(d, e, n)
    n_done = len(e)
    used = skipped = negative = 0
    worst = None
    worst_start = None
    a = START
    while a + BLOCK <= n_done:
        b = a + BLOCK
        if _rms(d, a, b) < RMS_MIN:
            skipped += 1
        else:
            v = nr_db(d, e, a, b)
            used += 1
            if v < 0:
                negative += 1
            if worst is None or v < worst:
                worst, worst_start = v, a
        a = b
    return {
        "n_blocks_used": used,
        "n_skipped": skipped,
        "n_negative": negative,
        "share_negative": (negative / used) if used else None,
        "worst_block_nr": worst,
        "worst_block_start": worst_start,
    }


# =============================================================================
# 6-7. SPEED
# =============================================================================
class TimeToThreshold(NamedTuple):
    time_samples: Optional[int]     # from the boundary; None = not reached
    n_checks: int                   # checks evaluated (stops once reached)
    stopped_by_divergence: bool     # not reached and checks cut off by n_done


def time_to_threshold(d, e, boundary, seg_end, thr_db):
    """Checks windows [t-NR_WIN, t), t = boundary+NR_WIN, +NR_STEP, ... while
    t <= seg_end and t <= n_done. A check passes if RMS(d) >= RMS_MIN and
    NR >= thr_db; otherwise the run of passes resets. Reached at the NEED-th
    consecutive pass; time = t_first - boundary with t_first the end of the
    first of those NEED windows. Evaluation stops once reached."""
    d = np.asarray(d)
    e = np.asarray(e)
    _check_de(d, e)
    boundary = _int(boundary, "boundary")
    seg_end = _int(seg_end, "seg_end")
    if not (0 <= boundary < seg_end <= len(d)):
        raise ValueError(f"bad segment [{boundary}, {seg_end}) for len(d)={len(d)}")
    n_done = len(e)
    run = 0
    t_first = None
    n_checks = 0
    t = boundary + NR_WIN
    while t <= seg_end and t <= n_done:
        n_checks += 1
        a = t - NR_WIN
        ok = _rms(d, a, t) >= RMS_MIN and nr_db(d, e, a, t) >= thr_db
        if ok:
            if run == 0:
                t_first = t
            run += 1
            if run == NEED:
                return TimeToThreshold(t_first - boundary, n_checks, False)
        else:
            run = 0
            t_first = None
        t += NR_STEP
    stopped = t <= seg_end  # loop ended on t > n_done before the segment end
    return TimeToThreshold(None, n_checks, bool(stopped))


def early_nr(d, e, boundary, seg_end):
    """NR of [boundary, boundary+EARLY); None if not completed or if
    boundary+EARLY > seg_end."""
    d = np.asarray(d)
    e = np.asarray(e)
    _check_de(d, e)
    boundary = _int(boundary, "boundary")
    seg_end = _int(seg_end, "seg_end")
    b = boundary + EARLY
    if b > seg_end or b > len(e):
        return None
    return nr_db(d, e, boundary, b)


# =============================================================================
# 8-9. PAIRWISE COMPARISONS
# =============================================================================
def compare_times(ta, tb):
    """'a', 'b', 'tie' or 'neither' (sample counts; smaller wins)."""
    if ta is None and tb is None:
        return "neither"
    if ta is None:
        return "b"
    if tb is None:
        return "a"
    ta = _int(ta, "ta")
    tb = _int(tb, "tb")
    if abs(ta - tb) <= TIE_SAMPLES:
        return "tie"
    return "a" if ta < tb else "b"


def compare_early(nra, nrb):
    """'a', 'b', 'tie' or 'neither' (dB; larger wins). nan raises ValueError;
    equal values (including inf == inf) are a tie."""
    if nra is None and nrb is None:
        return "neither"
    if nra is None:
        return "b"
    if nrb is None:
        return "a"
    nra = float(nra)
    nrb = float(nrb)
    if math.isnan(nra) or math.isnan(nrb):
        raise ValueError(f"nan early NR: {nra}, {nrb}")
    if nra == nrb or abs(nra - nrb) <= EARLY_MARGIN_DB:
        return "tie"
    return "a" if nra > nrb else "b"


# =============================================================================
# 10. PER-CLASS VERDICTS
# =============================================================================
def class_verdicts(rows):
    """rows: [(new_class, outcome)], outcome from compare_*; 'a' is the run
    being judged (win), 'b' its comparison (loss). A class is won if
    wins > losses. Classes appear in order of first occurrence."""
    per = {}
    for cls, outcome in rows:
        if outcome not in OUTCOMES:
            raise ValueError(f"unknown outcome {outcome!r}")
        c = per.setdefault(cls, {"wins": 0, "losses": 0, "ties": 0, "neither": 0})
        key = {"a": "wins", "b": "losses", "tie": "ties", "neither": "neither"}[outcome]
        c[key] += 1
    for c in per.values():
        c["n"] = c["wins"] + c["losses"] + c["ties"] + c["neither"]
        c["won"] = c["wins"] > c["losses"]
    n_won = sum(c["won"] for c in per.values())
    return {"per_class": per, "n_classes_won": n_won, "target_met": n_won >= 3}


# =============================================================================
# 11. THRESHOLD CHOICE (calibration only)
# =============================================================================
def choose_threshold(reach_rates):
    """reach_rates: {thr_db: fraction} for every candidate in CANDIDATES_DB.
    Returns ('threshold', highest candidate with fraction >= REACH_RATE), or
    ('early_nr', None) if the 3 dB fraction < REACH_RATE."""
    keys = sorted(reach_rates)
    if keys != sorted(CANDIDATES_DB):
        raise ValueError(f"reach_rates keys {keys} != CANDIDATES_DB {CANDIDATES_DB}")
    for k, v in reach_rates.items():
        if not (0.0 <= float(v) <= 1.0):
            raise ValueError(f"reach rate for {k} dB out of [0, 1]: {v}")
    if reach_rates[min(CANDIDATES_DB)] < REACH_RATE:
        return ("early_nr", None)
    best = max(c for c in CANDIDATES_DB if reach_rates[c] >= REACH_RATE)
    return ("threshold", best)


# =============================================================================
# 12. SEGMENT DIFFERENCES
# =============================================================================
def segment_differences(nr_a, nr_b):
    """Pairs where both are numbers; diff = a - b. Non-finite values raise
    ValueError. mean/median are None if there are no pairs."""
    if len(nr_a) != len(nr_b):
        raise ValueError(f"length mismatch {len(nr_a)} vs {len(nr_b)}")
    diffs = []
    for x, y in zip(nr_a, nr_b):
        if x is None or y is None:
            continue
        x = float(x)
        y = float(y)
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"non-finite segment NR: {x}, {y}")
        diffs.append(x - y)
    arr = np.asarray(diffs, dtype=np.float64)
    n = len(diffs)
    return {
        "n_pairs": n,
        "n_skipped": len(nr_a) - n,
        "mean_diff": float(np.mean(arr)) if n else None,
        "median_diff": float(np.median(arr)) if n else None,
        "n_better": int(np.sum(arr > DIFF_MARGIN_DB)),
        "n_within": int(np.sum(np.abs(arr) <= DIFF_MARGIN_DB)),
        "n_worse": int(np.sum(arr < -DIFF_MARGIN_DB)),
    }


# =============================================================================
# 13. ONE RUN ON ONE STREAM
# =============================================================================
def evaluate_run(d, e, boundaries, n, seg_classes):
    """All per-run metrics as a JSON-serializable dict. seg_classes has one
    entry per segment (len(boundaries) + 1); the new class at boundary i is
    seg_classes[i + 1]."""
    d = np.asarray(d)
    e = np.asarray(e)
    n = _int(n, "n")
    _check_de(d, e, n)
    spans = segment_spans(boundaries, n)
    if len(seg_classes) != len(spans):
        raise ValueError(f"{len(seg_classes)} classes for {len(spans)} segments")
    n_done = len(e)
    a0, b0 = startup_span()

    per_boundary = []
    for i, (bnd, seg_end) in enumerate(spans[1:]):
        speed = []
        for thr in CANDIDATES_DB:
            r = time_to_threshold(d, e, bnd, seg_end, thr)
            speed.append({
                "thr_db": thr,
                "time_samples": r.time_samples,
                "time_ms": None if r.time_samples is None else r.time_samples * 1000.0 / SR,
                "n_checks": r.n_checks,
                "stopped_by_divergence": r.stopped_by_divergence,
            })
        per_boundary.append({
            "boundary": int(bnd),
            "seg_end": int(seg_end),
            "new_class": seg_classes[i + 1],
            "early_nr": early_nr(d, e, bnd, seg_end),
            "time_to_threshold": speed,
        })

    return {
        "n": n,
        "n_done": n_done,
        "completed": n_done == n,
        "startup_nr": _nr_or_none(d, e, a0, b0),
        "segments": [[int(a), int(b)] for a, b in spans],
        "segment_classes": list(seg_classes),
        "segment_nr": segment_nr(d, e, boundaries, n),
        "transition_settled": [list(p) for p in transition_settled(d, e, boundaries, n)],
        "worse_than_off": worse_than_off(d, e, n),
        "boundaries": per_boundary,
    }
