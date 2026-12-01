"""
evaluate.py
-----------
P12: tables, figures, captions and one numbers file for the FYDP report.
Runs NO experiments. Reads the saved P11 results (and, for F7 only, the P10a
paths check) and writes results/report_assets/. It imports no engine code
(no nfxlms, pipeline, stream_metrics, classifier) and loads no model or stream
file; the few constants of stream_metrics that matter here are copied below
(START, DIFF_MARGIN_DB, TIE_SAMPLES, EARLY_MARGIN_DB) and checked against the
saved comparisons.json by the value gates.

Run: D:\\Anaconda3\\envs\\anc_env\\python.exe evaluate.py
Optional: evaluate.py <out_dir>  (development only; default results/report_assets,
which the script refuses to overwrite).

Order: STEP 0 inputs + hashes -> STEP 1 value gates (stop on any failure, only
the log is written) -> STEP 2 tables -> STEP 3 figures -> STEP 4 numbers.json
and captions.md -> input hashes re-checked.
"""

import datetime
import hashlib
import json
import math
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # pragma: no cover
    pass

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)

# =============================================================================
# CONSTANTS
# =============================================================================
P11 = os.path.join("results", "pipeline", "p11_main")
P10 = os.path.join("results", "pipeline", "p10_calibration_n")
P10A = os.path.join("results", "pipeline", "p10a_paths_check")
OUT_DEFAULT = os.path.join("results", "report_assets")

IN_CSV = {k: os.path.join(P11, f"{k}.csv")
          for k in ["runs", "segments", "boundaries", "divergences", "predictions"]}
IN_JSON = {"comparisons": os.path.join(P11, "comparisons.json"),
           "metrics": os.path.join(P11, "metrics.json"),
           "timing": os.path.join(P11, "timing.json"),
           "frozen_threshold": os.path.join(P10, "frozen_threshold.json")}
IN_P10A = {"current": os.path.join(P10A, "matrix_current.csv"),
           "bandpass": os.path.join(P10A, "matrix_bandpass.csv"),
           "causal_limited": os.path.join(P10A, "matrix_causal_limited.csv"),
           "summary": os.path.join(P10A, "summary.csv")}   # summary.csv: pooled values (see report)
ALL_INPUTS = list(IN_CSV.values()) + list(IN_JSON.values()) + list(IN_P10A.values())

CLASSES = ["air_conditioner", "engine_idling", "jackhammer", "siren", "street_music"]
MAIN_N = ["tuned_fixed", "one_shot", "periodic", "true_class", "periodic_unsmoothed"]
SUPPORT_N = ["periodic_delay0", "periodic_delay100", "periodic_hop50", "periodic_hop200"]
PLAIN = ["fixed_0.0059", "plain_tuned_fixed", "plain_periodic"]
RUN_ORDER = MAIN_N + SUPPORT_N + PLAIN

SR = 16000
START = 16240                 # stream_metrics.START (WINDOW + DELAY)
DELAY = 240
K_SMOOTH = 3
DIFF_MARGIN = 0.5             # stream_metrics.DIFF_MARGIN_DB
TIE_SAMPLES = 800             # stream_metrics.TIE_SAMPLES (50 ms)
EARLY_MARGIN = 0.5            # stream_metrics.EARLY_MARGIN_DB
FLOOR_MS = 100.0              # 1600 samples = NR_WIN
THRESHOLDS = [3, 5, 8, 10, 12, 15]
THR = 15
B_RESAMPLES = 10000
SEED = 12345
TOL = 1e-9

CM = 1 / 2.54
FULL, HALF = 16 * CM, 8 * CM
# Okabe-Ito
BLACK, ORANGE, SKY, GREEN, YELLOW, BLUE, VERM, PURPLE = (
    "#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7")

_LOG = []
OUT = [OUT_DEFAULT]


def log(*args):
    s = " ".join(str(a) for a in args)
    print(s, flush=True)
    _LOG.append(s)


def write_log():
    with open(os.path.join(OUT[0], "evaluate_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(_LOG) + "\n")


class Stop(Exception):
    pass


def stop(msg):
    log(f"STOP: {msg}")
    raise Stop(msg)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fnum(v, nd=2, sign=False):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out) + "\n"


NUMS = {}


def add_num(key, value, unit, source):
    if isinstance(value, (np.integer,)):
        value = int(value)
    elif isinstance(value, (np.floating,)):
        value = float(value)
    NUMS[key] = {"value": value, "unit": unit, "source": source}


# =============================================================================
# PAIRING HELPERS (P11 ids: (stream, segment_index) and (stream, boundary_index))
# =============================================================================
class Data:
    pass


def load_all():
    D = Data()
    D.runs = pd.read_csv(IN_CSV["runs"])
    D.seg = pd.read_csv(IN_CSV["segments"])
    D.bnd = pd.read_csv(IN_CSV["boundaries"])
    D.div = pd.read_csv(IN_CSV["divergences"])
    D.pred = pd.read_csv(IN_CSV["predictions"])
    D.cj = json.load(open(IN_JSON["comparisons"], encoding="utf-8"))
    D.metrics = json.load(open(IN_JSON["metrics"], encoding="utf-8"))
    D.timing = json.load(open(IN_JSON["timing"], encoding="utf-8"))
    D.frozen = json.load(open(IN_JSON["frozen_threshold"], encoding="utf-8"))
    D.streams = sorted(D.runs["stream"].unique())
    D.status = D.runs.pivot(index="stream", columns="run", values="status")
    D.runs_i = D.runs.set_index(["stream", "run"])
    return D


def both_completed(D, a, b):
    return [s for s in D.streams
            if D.status.loc[s, a] == "completed" and D.status.loc[s, b] == "completed"]


def seg_pair(D, a, b):
    """Paired per-segment table on streams where both runs completed."""
    streams = both_completed(D, a, b)
    A = D.seg[(D.seg["run"] == a) & D.seg["stream"].isin(streams)].set_index(["stream", "segment_index"])
    B = D.seg[(D.seg["run"] == b) & D.seg["stream"].isin(streams)].set_index(["stream", "segment_index"])
    if not A.index.equals(B.index):
        stop(f"segment ids differ between {a} and {b}")
    J = A[["class", "nr_db"]].join(B[["class", "nr_db"]], lsuffix="_a", rsuffix="_b", how="inner")
    if not (len(J) == len(A) == len(B)):
        stop(f"segment join size mismatch {a} vs {b}")
    if not (J["class_a"] == J["class_b"]).all():
        stop(f"segment classes differ between {a} and {b}")
    J["diff"] = J["nr_db_a"] - J["nr_db_b"]
    if not np.isfinite(J["diff"].to_numpy()).all():
        stop(f"non-finite segment NR in {a} vs {b}")
    return streams, J.reset_index()


def seg_stats(J):
    d = J["diff"].to_numpy()
    return {"n_pairs": int(len(d)), "mean": float(np.mean(d)), "median": float(np.median(d)),
            "better": int(np.sum(d > DIFF_MARGIN)),
            "within": int(np.sum(np.abs(d) <= DIFF_MARGIN)),
            "worse": int(np.sum(d < -DIFF_MARGIN))}


def bnd_pair(D, a, b):
    streams = both_completed(D, a, b)
    A = D.bnd[(D.bnd["run"] == a) & D.bnd["stream"].isin(streams)].set_index(["stream", "boundary_index"])
    B = D.bnd[(D.bnd["run"] == b) & D.bnd["stream"].isin(streams)].set_index(["stream", "boundary_index"])
    if not A.index.equals(B.index):
        stop(f"boundary ids differ between {a} and {b}")
    cols = ["new_class", "early_nr_db"] + [f"time_ms_{t}dB" for t in THRESHOLDS]
    J = A[cols].join(B[cols], lsuffix="_a", rsuffix="_b", how="inner")
    if not (len(J) == len(A) == len(B)):
        stop(f"boundary join size mismatch {a} vs {b}")
    if not (J["new_class_a"] == J["new_class_b"]).all():
        stop(f"boundary classes differ between {a} and {b}")
    return streams, J.reset_index()


def _samples(ms):
    return None if pd.isna(ms) else int(round(float(ms) * SR / 1000.0))


def cmp_times(ta, tb):
    ta, tb = _samples(ta), _samples(tb)
    if ta is None and tb is None:
        return "neither"
    if ta is None:
        return "b"
    if tb is None:
        return "a"
    if abs(ta - tb) <= TIE_SAMPLES:
        return "tie"
    return "a" if ta < tb else "b"


def cmp_early(x, y):
    xn, yn = pd.isna(x), pd.isna(y)
    if xn and yn:
        return "neither"
    if xn:
        return "b"
    if yn:
        return "a"
    x, y = float(x), float(y)
    if x == y or abs(x - y) <= EARLY_MARGIN:
        return "tie"
    return "a" if x > y else "b"


def speed_stats(JB, thr):
    col_a, col_b = f"time_ms_{thr}dB_a", f"time_ms_{thr}dB_b"
    outc = [cmp_times(x, y) for x, y in zip(JB[col_a], JB[col_b])]
    counts = {o: outc.count(o) for o in ["a", "b", "tie", "neither"]}
    floor = int(np.sum((JB[col_a] == FLOOR_MS) & (JB[col_b] == FLOOR_MS)))
    per = {}
    for c, o in zip(JB["new_class_a"], outc):
        d = per.setdefault(c, {"a": 0, "b": 0, "tie": 0, "neither": 0})
        d[o] += 1
    won = sorted(c for c, d in per.items() if d["a"] > d["b"])
    return {"thr": thr, "n": len(outc), "counts": counts, "both_at_floor": floor,
            "per_class": per, "n_classes_won": len(won), "classes_won": won,
            "reach_a": int(JB[col_a].notna().sum()), "reach_b": int(JB[col_b].notna().sum())}


def early_stats(JB):
    outc = [cmp_early(x, y) for x, y in zip(JB["early_nr_db_a"], JB["early_nr_db_b"])]
    return {o: outc.count(o) for o in ["a", "b", "tie", "neither"]}


def boot_ci(J, rng):
    """Cluster bootstrap over streams: resample the paired streams with replacement,
    pool their segment diffs, mean. Percentile 2.5 / 97.5."""
    g = J.groupby("stream")["diff"].agg(["sum", "count"])
    S, C = g["sum"].to_numpy(), g["count"].to_numpy().astype(float)
    idx = rng.integers(0, len(S), size=(B_RESAMPLES, len(S)))
    means = S[idx].sum(axis=1) / C[idx].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def reconstruct_swaps(pred_stream_hop100, n):
    """Periodic schedule (k = 3, delay 240) rebuilt from the saved predictions, the same rule as
    pipeline.schedule_periodic: switch when the streak of identical predictions reaches K_SMOOTH
    and differs from the current class; applied at t + DELAY; in-signal if < n."""
    cur, scls, slen, swaps = None, None, 0, []
    for t, cls in zip(pred_stream_hop100["window_end_sample"], pred_stream_hop100["predicted_class"]):
        if cls == scls:
            slen += 1
        else:
            scls, slen = cls, 1
        if scls != cur and slen >= K_SMOOTH:
            swaps.append((int(t) + DELAY, scls))
            cur = scls
    return [(a, c) for a, c in swaps if a < n]


def true_mu_counts(D, stream, swaps):
    """Samples in [START, n) per true class with active class == true class; also totals per class."""
    seg = D.seg[(D.seg["run"] == "tuned_fixed") & (D.seg["stream"] == stream)].sort_values("segment_index")
    n = int(D.runs_i.loc[(stream, "tuned_fixed"), "n"])
    edges = [(0, None)] + [(a, c) for a, c in swaps]
    intervals = []
    for i, (a, c) in enumerate(edges):
        b = edges[i + 1][0] if i + 1 < len(edges) else n
        intervals.append((a, b, c))
    hit, tot = {c: 0 for c in CLASSES}, {c: 0 for c in CLASSES}
    for _, r in seg.iterrows():
        sa, sb, sc = int(r["start"]), int(r["end"]), r["class"]
        tot[sc] += sb - sa
        for a, b, c in intervals:
            if c == sc:
                lo, hi = max(a, sa), min(b, sb)
                if hi > lo:
                    hit[sc] += hi - lo
    return hit, tot


# =============================================================================
# GATES
# =============================================================================
GATE_ROWS = []


def _eq(x, y):
    if isinstance(x, (str, list, tuple)) or isinstance(y, (str, list, tuple)):
        return x == y
    if isinstance(x, (bool, int, np.integer)) and isinstance(y, (bool, int, np.integer)):
        return int(x) == int(y)
    return abs(float(x) - float(y)) <= TOL


def gate(gid, name, expected, got, cj=None, round_to=None):
    """expected vs recomputed (and vs comparisons.json when given). Floats: abs tol 1e-9,
    counts exact. round_to: compare round(got, round_to) with expected (G8, T6)."""
    g = round(got, round_to) if round_to is not None else got
    ok = _eq(expected, g)
    ok_cj = True
    if cj is not None:
        ok_cj = _eq(got, cj)
    GATE_ROWS.append({"id": gid, "name": name, "expected": expected, "recomputed": got,
                      "cj": cj, "pass": bool(ok and ok_cj)})
    return ok and ok_cj


def run_gates(D):
    cj = D.cj

    def sd(name):
        return cj["main"]["segment_differences"] if name == "periodic - tuned_fixed" \
            else cj["supporting"][name]["segment_differences"]

    # G1
    st, J = seg_pair(D, "periodic", "tuned_fixed")
    s = seg_stats(J)
    c = sd("periodic - tuned_fixed")
    gate("G1", "periodic-tuned_fixed n_pairs", 73, s["n_pairs"], c["n_pairs"])
    gate("G1", "periodic-tuned_fixed mean diff (dB)", 0.14179529191811358, s["mean"], c["mean_diff"])
    gate("G1", "periodic-tuned_fixed median diff (dB)", 0.1617523666333156, s["median"], c["median_diff"])
    gate("G1", "periodic-tuned_fixed better", 11, s["better"], c["n_better"])
    gate("G1", "periodic-tuned_fixed within (|d|<=0.5)", 59, s["within"], c["n_within"])
    gate("G1", "periodic-tuned_fixed worse", 3, s["worse"], c["n_worse"])
    # G2
    st, J = seg_pair(D, "true_class", "tuned_fixed")
    s = seg_stats(J)
    c = sd("true_class - tuned_fixed")
    gate("G2", "true_class-tuned_fixed mean diff (dB)", 0.25683030434989296, s["mean"], c["mean_diff"])
    gate("G2", "true_class-tuned_fixed better/within/worse", [19, 54, 0],
         [s["better"], s["within"], s["worse"]], [c["n_better"], c["n_within"], c["n_worse"]])
    # G3
    st, J = seg_pair(D, "periodic", "one_shot")
    s = seg_stats(J)
    c = sd("periodic - one_shot")
    gate("G3", "periodic-one_shot mean diff (dB)", 0.04648141410794092, s["mean"], c["mean_diff"])
    gate("G3", "periodic-one_shot better/within/worse", [5, 66, 2],
         [s["better"], s["within"], s["worse"]], [c["n_better"], c["n_within"], c["n_worse"]])
    # G4
    for r, exp in [("periodic_unsmoothed", 0.18249232914035599), ("periodic_delay0", 0.14397661193349864),
                   ("periodic_delay100", 0.13074465604301186), ("periodic_hop50", 0.1678957714537301),
                   ("periodic_hop200", 0.10626104760357055)]:
        st, J = seg_pair(D, r, "tuned_fixed")
        gate("G4", f"{r}-tuned_fixed mean diff (dB)", exp, seg_stats(J)["mean"],
             sd(f"{r} - tuned_fixed")["mean_diff"])
    # G5
    st, J = seg_pair(D, "periodic", "fixed_0.0059")
    s = seg_stats(J)
    c = cj["supporting"]["periodic - fixed_0.0059"]
    gate("G5", "periodic-fixed_0.0059 streams", 16, len(st), c["n_streams"])
    gate("G5", "periodic-fixed_0.0059 pairs", 62, s["n_pairs"], c["segment_differences"]["n_pairs"])
    gate("G5", "periodic-fixed_0.0059 mean diff (dB)", 30.387885886411603, s["mean"],
         c["segment_differences"]["mean_diff"])
    # G6
    st, J = seg_pair(D, "plain_periodic", "plain_tuned_fixed")
    s = seg_stats(J)
    c = cj["supporting"]["plain_periodic - plain_tuned_fixed"]
    gate("G6", "plain_periodic-plain_tuned_fixed streams", 7, len(st), c["n_streams"])
    gate("G6", "plain_periodic-plain_tuned_fixed pairs", 21, s["n_pairs"], c["segment_differences"]["n_pairs"])
    gate("G6", "plain_periodic-plain_tuned_fixed mean diff (dB)", 4.328210113797642, s["mean"],
         c["segment_differences"]["mean_diff"])
    gate("G6", "plain pair better/within/worse", [14, 3, 4], [s["better"], s["within"], s["worse"]],
         [c["segment_differences"]["n_better"], c["segment_differences"]["n_within"],
          c["segment_differences"]["n_worse"]])
    # G7
    exp7 = {r: 0 for r in RUN_ORDER}
    exp7.update({"fixed_0.0059": 3, "plain_tuned_fixed": 6, "plain_periodic": 12})
    for r in RUN_ORDER:
        n_runs = int((D.runs[D.runs["run"] == r]["status"] != "completed").sum())
        n_div = int((D.div["run"] == r).sum())
        ok = gate("G7", f"divergences {r} (runs.csv status | divergences.csv rows | comparisons.json)",
                  exp7[r], n_runs, cj["divergence_counts"][r]["n"])
        if n_div != n_runs:
            GATE_ROWS[-1]["pass"] = False
            GATE_ROWS[-1]["name"] += f" [divergences.csv rows = {n_div}]"
    # G8
    for r, exp in [("tuned_fixed", 39.87), ("one_shot", 40.00), ("periodic", 39.97), ("true_class", 40.01)]:
        v = D.runs[D.runs["run"] == r]["whole_stream_nr_db"]
        assert v.notna().sum() == 19
        gate("G8", f"whole-stream NR mean {r} (dB, 2 dp)", exp, float(v.mean()),
             cj["main_table"][r]["whole_stream_nr_mean"], round_to=2)
    # G9
    pr = D.runs[D.runs["run"] == "periodic"]
    n_after = (pr["n"] - START).to_numpy()
    n_true = np.rint(pr["share_true_mu_after_start"].to_numpy() * n_after).astype(int)
    if not np.allclose(n_true, pr["share_true_mu_after_start"].to_numpy() * n_after, atol=1e-6):
        stop("share_true_mu_after_start * (n - 16240) is not an integer")
    pooled = float(n_true.sum() / n_after.sum())
    gate("G9", "pooled true-mu share periodic", 0.6884987871044201, pooled,
         cj["classifier"]["share_true_mu_pooled"])
    # G10
    stb, JB = bnd_pair(D, "periodic", "tuned_fixed")
    sp = speed_stats(JB, THR)
    ea = early_stats(JB)
    mc = cj["main"]["speed"]
    gate("G10", "threshold (frozen_threshold.json choose_threshold_return)", ["threshold", 15],
         list(D.frozen["choose_threshold_return"]), None)
    gate("G10", "threshold in comparisons.json", 15, cj["threshold_db"], None)
    gate("G10", "speed@15 boundaries", 54, sp["n"], mc["n_boundaries"])
    gate("G10", "speed@15 ties", 54, sp["counts"]["tie"], mc["outcome_counts"]["tie"])
    gate("G10", "speed@15 both at 100 ms floor", 51, sp["both_at_floor"], mc["n_both_at_floor"])
    gate("G10", "early NR wins a/b/tie", [10, 3, 41], [ea["a"], ea["b"], ea["tie"]],
         [cj["main"]["early"]["outcome_counts"][k] for k in ("a", "b", "tie")])
    # T5 breakdown
    pp = D.div[D.div["run"] == "plain_periodic"]
    inuse = pp["predicted_class_in_use"]
    n_jh = int((inuse == "jackhammer").sum())
    n_jh_off = int(((inuse == "jackhammer") & (pp["true_class"] != "jackhammer")).sum())
    n_before = int(pp["last_mu_change_sample"].isna().sum())
    gate("T5", "plain_periodic divergences", 12, int(len(pp)), cj["divergence_counts"]["plain_periodic"]["n"])
    gate("T5", "plain_periodic: jackhammer mu in use", 5, n_jh)
    gate("T5", "plain_periodic: of those, in a non-jackhammer segment", 4, n_jh_off)
    gate("T5", "plain_periodic: before any mu change", 2, n_before)
    # T6
    ta = D.timing["all"]
    gate("T6", "timing calls (all hops)", 9510, ta["n_calls"])
    gate("T6", "timing median (ms, 2 dp)", 10.29, ta["median_ms"], round_to=2)
    gate("T6", "timing p95 (ms, 2 dp)", 12.74, ta["p95_ms"], round_to=2)
    gate("T6", "timing p99 (ms, 2 dp)", 14.72, ta["p99_ms"], round_to=2)
    gate("T6", "timing max (ms, 2 dp)", 71.58, ta["max_ms"], round_to=2)
    gate("T6", "share of calls > 15 ms (%, 1 dp)", 0.9, 100 * ta["share_over_15ms"], round_to=1)


# =============================================================================
# F7 (paths check): shared by the full run and by `--only F7`
# =============================================================================
def set_style():
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.fontsize": 9, "axes.titlesize": 9, "font.family": "DejaVu Sans",
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.linewidth": 0.8, "lines.linewidth": 1.2,
    })


def f7_compute():
    """Own-class NR − pooled NR per setup and class from the P10a files, plus the reproduction check
    of the P10a summary values (mean −0.90 band-pass, −1.40 causality-limited, max +1.85 street_music)."""
    summ = pd.read_csv(IN_P10A["summary"])
    mats = {k: pd.read_csv(IN_P10A[k]).set_index("fitted_on\\eval") for k in ["current", "bandpass", "causal_limited"]}
    ok7, diag_dev = True, 0.0
    for k, M in mats.items():
        if list(M.index) != CLASSES or list(M.columns) != CLASSES:
            ok7 = False
        for c in CLASSES:
            own_s = float(summ[(summ["setup"] == k) & (summ["class"] == c)]["own"].iloc[0])
            diag_dev = max(diag_dev, abs(own_s - float(M.loc[c, c])))
    loss = {k: {c: float(summ[(summ["setup"] == k) & (summ["class"] == c)]["own"].iloc[0]
                         - summ[(summ["setup"] == k) & (summ["class"] == c)]["pooled"].iloc[0]) for c in CLASSES}
            for k in mats}
    stored = {k: {c: float(summ[(summ["setup"] == k) & (summ["class"] == c)]["loss_global"].iloc[0]) for c in CLASSES}
              for k in mats}
    dev_loss = max(abs(loss[k][c] - stored[k][c]) for k in mats for c in CLASSES)
    mean_bp = float(np.mean(list(loss["bandpass"].values())))
    mean_cl = float(np.mean(list(loss["causal_limited"].values())))
    mx = max((loss[k][c], k, c) for k in ("bandpass", "causal_limited") for c in CLASSES)
    repro = bool(ok7 and diag_dev <= 2e-6 and dev_loss <= 2e-6 and round(mean_bp, 2) == -0.90
                 and round(mean_cl, 2) == -1.40 and round(mx[0], 2) == 1.85 and mx[2] == "street_music")
    return {"loss": loss, "diag_dev": diag_dev, "dev_loss": dev_loss, "mean_bp": mean_bp, "mean_cl": mean_cl,
            "mx": mx, "repro": repro}


def f7_plot(r, figdir):
    """Band-pass and causality-limited setups only (the 'current' setup, NR ~ 280-293 dB, is not plotted)."""
    loss = r["loss"]
    fig, ax = plt.subplots(figsize=(FULL, 6.6 * CM), constrained_layout=True)
    setups = [("bandpass", "band-pass paths", SKY, ""), ("causal_limited", "causality-limited paths", VERM, "///")]
    w = 0.34
    x = np.arange(5)
    ax.axhline(0, color=BLACK, lw=0.9)
    for j, (k, lbl, col, hat) in enumerate(setups):
        ax.bar(x + (j - 0.5) * w, [loss[k][c] for c in CLASSES], w, color=col, edgecolor=BLACK, lw=0.6, hatch=hat,
               label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES)
    ax.set_ylabel("Own-class NR − pooled NR (dB)")
    ax.legend(frameon=False, loc="lower left", ncol=1)
    ylo, yhi = ax.get_ylim()
    ax.set_ylim(ylo, yhi * 1.15)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(figdir, f"F7_paths_check.{ext}"), dpi=300)
    plt.close(fig)


def f7_caption(r):
    loss, mx = r["loss"], r["mx"]
    cl = loss["causal_limited"]
    return (f"**Figure F7 (paths_check).** Own-class NR minus pooled-filter NR (dB; positive = pooled filter worse) "
            f"for each class, from the P10a least-squares filters, for the band-pass and causality-limited path "
            f"setups. Mean over classes: {r['mean_bp']:+.2f} dB band-pass, {r['mean_cl']:+.2f} dB causality-limited; "
            f"largest positive {mx[0]:+.2f} dB ({mx[2]}, {mx[1].replace('_', '-')}); negative values mean the pooled "
            f"filter had the higher NR (lowest {min(cl.values()):+.2f} dB, {min(cl, key=cl.get)}, "
            f"causality-limited). The current-paths setup is not plotted: its NR values are about 280–293 dB, so its "
            f"differences are not meaningful as noise reduction.\n")


def only_f7(out):
    """Regenerate F7 (png + pdf) and its caption in an existing output folder. Nothing else is written:
    no gates, no log, no other figure, table or number."""
    set_style()
    figdir = os.path.join(out, "figures")
    cap_path = os.path.join(out, "captions.md")
    if not (os.path.isdir(figdir) and os.path.isfile(cap_path)):
        print(f"STOP: {out} is not an existing report_assets folder")
        sys.exit(1)
    r = f7_compute()
    print(f"F7 reproduction: diag dev {r['diag_dev']:.2e}; loss dev {r['dev_loss']:.2e}; mean band-pass "
          f"{r['mean_bp']:.4f}; mean causality-limited {r['mean_cl']:.4f}; max {r['mx'][0]:+.4f} "
          f"({r['mx'][1]}, {r['mx'][2]}); reproduces P10a values: {r['repro']}")
    if not r["repro"]:
        print("STOP: F7 values did not reproduce; nothing written")
        sys.exit(1)
    text = open(cap_path, encoding="utf-8").read()
    marker = "**Figure F7 (paths_check).**"
    if text.count(marker) != 1:
        print("STOP: F7 caption not found exactly once; nothing written")
        sys.exit(1)
    i = text.index(marker)
    j = text.find("\n**", i + 1)          # end of the paragraph (next caption), or end of file
    j = len(text) if j == -1 else j + 1
    new = text[:i] + f7_caption(r) + text[j:]
    f7_plot(r, figdir)
    with open(cap_path, "w", encoding="utf-8") as f:
        f.write(new)
    print("F7_paths_check.png / .pdf and the F7 caption in captions.md rewritten; nothing else touched")


# =============================================================================
# MAIN
# =============================================================================
def main():
    out = OUT[0]
    t_start = time.perf_counter()
    if os.path.exists(out):
        print(f"REFUSE: output folder {out} already exists; nothing done.")
        sys.exit(1)
    os.makedirs(out)
    try:
        _main(out, t_start)
    except BaseException as exc:
        log(f"SCRIPT STOPPED: {type(exc).__name__}: {exc}")
        if not isinstance(exc, Stop):
            log(traceback.format_exc())
        write_log()
        raise


def _main(out, t_start):
    log(f"P12 evaluate.py started {datetime.datetime.now().isoformat(timespec='seconds')}")
    log(f"python {sys.version.split()[0]}  numpy {np.__version__}  pandas {pd.__version__}  "
        f"matplotlib {matplotlib.__version__}")
    log(f"output folder: {out}")

    # ---------------------------------------------------------------- STEP 0
    log("=" * 78)
    log("STEP 0 - inputs (read only)")
    log("=" * 78)
    for p in ALL_INPUTS:
        if not os.path.isfile(p):
            stop(f"missing input {p}")
    for name, p in {**IN_CSV, **{"matrix_" + k: v for k, v in IN_P10A.items()}}.items():
        df = pd.read_csv(p)
        log(f"{p}: {len(df)} rows, columns: {list(df.columns)}")
        for _, r in df.head(2).iterrows():
            log("    " + "; ".join(f"{c}={r[c]}" for c in df.columns)[:330])
    for name, p in IN_JSON.items():
        j = json.load(open(p, encoding="utf-8"))
        log(f"{p}: top-level keys {list(j)}")
    hb = {p.replace("\\", "/"): sha256(p) for p in ALL_INPUTS}
    log(f"input hashes (SHA-256) recorded: {len(hb)} files")

    D = load_all()
    if len(D.streams) != 19:
        stop(f"expected 19 streams, got {len(D.streams)}")
    if sorted(D.runs["run"].unique()) != sorted(RUN_ORDER):
        stop(f"unexpected run names {sorted(D.runs['run'].unique())}")
    log(f"streams: {len(D.streams)}; runs: {len(RUN_ORDER)}; runs.csv rows {len(D.runs)} "
        f"(expected {19 * 12})")
    if len(D.runs) != 19 * 12:
        stop("runs.csv row count")

    # ---------------------------------------------------------------- STEP 1
    log("=" * 78)
    log("STEP 1 - value gates (recomputed from raw CSVs; compared with the expected values and comparisons.json)")
    log("=" * 78)
    run_gates(D)
    log(f"{'id':4s} {'check':78s} {'expected':>22s} {'recomputed':>22s} {'comparisons.json':>22s}  result")
    for g in GATE_ROWS:
        def f(v):
            if v is None:
                return "-"
            if isinstance(v, float):
                return f"{v:.12g}"
            return str(v)
        log(f"{g['id']:4s} {g['name'][:78]:78s} {f(g['expected']):>22s} {f(g['recomputed']):>22s} "
            f"{f(g['cj']):>22s}  {'PASS' if g['pass'] else 'FAIL'}")
    n_pass = sum(g["pass"] for g in GATE_ROWS)
    log(f"gates passed: {n_pass} of {len(GATE_ROWS)}")
    if n_pass != len(GATE_ROWS):
        stop("at least one gate failed; nothing else is written")
    os.makedirs(os.path.join(out, "tables"))
    os.makedirs(os.path.join(out, "figures"))

    # ---------------------------------------------------------------- STEP 2
    log("=" * 78)
    log("STEP 2 - tables")
    log("=" * 78)
    spec = {}
    for g in D.metrics["run_specs"]:
        for name, kind, params in g["runs"]:
            spec[name] = {"engine": g["engine"], "kind": kind, "params": params,
                          "hop_ms": g["hop_ms"], "delay_samples": g["delay_samples"]}
    assert sorted(spec) == sorted(RUN_ORDER)

    def save_table(stem, df, headers, md_rows):
        df.to_csv(os.path.join(out, "tables", stem + ".csv"), index=False)
        with open(os.path.join(out, "tables", stem + ".md"), "w", encoding="utf-8") as f:
            f.write(md_table(headers, md_rows))
        return md_table(headers, md_rows)

    MD = {}

    # ---- T1 run_summary
    rows, md_rows = [], []
    for r in RUN_ORDER:
        sp_ = spec[r]
        rr = D.runs[D.runs["run"] == r]
        n_div = int((rr["status"] != "completed").sum())
        done = rr[rr["status"] == "completed"]
        whole = done["whole_stream_nr_db"].to_numpy()
        sg = D.seg[D.seg["run"] == r]["nr_db"].to_numpy()
        k = sp_["params"].get("k")
        kind = sp_["kind"]
        if kind == "fixed":
            hop, dly = None, None
            kind_lbl = "fixed μ"
        elif kind == "true_class":
            hop, dly = None, None
            kind_lbl = "true class (diagnostic)"
        elif kind == "one_shot":
            hop, dly = None, sp_["delay_samples"] / 16
            kind_lbl = "one-shot"
        else:
            hop, dly = sp_["hop_ms"], sp_["delay_samples"] / 16
            kind_lbl = "periodic, smoothed k=3" if k == 3 else "periodic, unsmoothed k=1"
        row = {"run": r, "engine": "nfxlms" if sp_["engine"] == "nfxlms" else "plain", "kind": kind_lbl,
               "k": k, "hop_ms": hop, "delay_ms": dly, "n_diverged": n_div, "n_streams": 19,
               "whole_nr_mean_db": float(np.mean(whole)) if len(whole) else None,
               "whole_nr_sd_db": float(np.std(whole, ddof=1)) if len(whole) > 1 else None,
               "whole_nr_n_streams": int(len(whole)),
               "mean_segment_nr_db": float(np.mean(sg)) if len(sg) else None, "n_segments": int(len(sg)),
               "mean_mu_changes_per_stream": float(rr["n_mu_changes"].mean())}
        rows.append(row)
        md_rows.append([r, row["engine"], kind_lbl, "–" if hop is None else hop,
                        "–" if dly is None else f"{dly:g}", f"{n_div}/19",
                        f"{fnum(row['whole_nr_mean_db'])} ± {fnum(row['whole_nr_sd_db'])} (n={len(whole)})",
                        f"{fnum(row['mean_segment_nr_db'])} (n={len(sg)})",
                        fnum(row["mean_mu_changes_per_stream"])])
        add_num(f"run_{r}_n_diverged", n_div, "streams of 19", "runs.csv")
        add_num(f"run_{r}_whole_nr_mean", row["whole_nr_mean_db"], "dB", "runs.csv")
        add_num(f"run_{r}_whole_nr_sd", row["whole_nr_sd_db"], "dB", "runs.csv")
        add_num(f"run_{r}_mean_segment_nr", row["mean_segment_nr_db"], "dB", "segments.csv")
        add_num(f"run_{r}_mean_mu_changes", row["mean_mu_changes_per_stream"], "changes per stream", "runs.csv")
    hdr = ["run", "engine", "kind", "hop (ms)", "delay (ms)", "diverged (streams)",
           "whole-stream NR mean ± SD (dB), completed streams", "mean per-segment NR (dB), segments",
           "mean μ changes per stream"]
    MD["T1"] = save_table("T1_run_summary", pd.DataFrame(rows), hdr, md_rows)
    log("T1 run_summary written")

    # ---- T2 comparisons (bootstrap in this fixed order, one rng)
    rng = np.random.default_rng(SEED)
    T2_ROWS = [
        ("periodic", "tuned_fixed", "MAIN: the method vs the main baseline (normalized engine)"),
        ("true_class", "tuned_fixed", "oracle ceiling (diagnostic, not guaranteed best possible)"),
        ("periodic", "one_shot", "original design vs the method"),
        ("periodic_unsmoothed", "tuned_fixed", "supporting: no smoothing (k=1)"),
        ("periodic_delay0", "tuned_fixed", "supporting: decision delay 0 ms"),
        ("periodic_delay100", "tuned_fixed", "supporting: decision delay 100 ms"),
        ("periodic_hop50", "tuned_fixed", "supporting: hop 50 ms"),
        ("periodic_hop200", "tuned_fixed", "supporting: hop 200 ms"),
        ("periodic", "fixed_0.0059", "engine effect (normalization), not ML"),
        ("plain_periodic", "plain_tuned_fixed",
         "7 streams only; plain_periodic diverged 12/19 vs 6/19; not claimed better"),
    ]
    CMP = {}
    rows, md_rows = [], []
    log("bootstrap: cluster bootstrap over streams, 10,000 resamples, numpy.random.default_rng(12345), "
        "percentile 2.5/97.5, drawn in the T2 row order; descriptive only (no significance claim)")
    for a, b, note in T2_ROWS:
        st, J = seg_pair(D, a, b)
        s = seg_stats(J)
        lo, hi = boot_ci(J, rng)
        stb, JB = bnd_pair(D, a, b)
        sp = speed_stats(JB, THR)
        ea = early_stats(JB)
        key = f"{a}-{b}"
        CMP[key] = {"a": a, "b": b, "streams": st, "stats": s, "ci": (lo, hi), "speed": sp, "early": ea,
                    "J": J, "note": note}
        rows.append({"comparison": f"{a} − {b}", "a": a, "b": b, "n_streams": len(st), "n_pairs": s["n_pairs"],
                     "mean_diff_db": s["mean"], "median_diff_db": s["median"], "ci95_lo_db": lo,
                     "ci95_hi_db": hi, "better": s["better"], "within": s["within"], "worse": s["worse"],
                     "classes_won_at_15db_of_5": sp["n_classes_won"], "early_nr_a_wins": ea["a"],
                     "early_nr_b_wins": ea["b"], "early_nr_ties": ea["tie"], "early_nr_neither": ea["neither"],
                     "speed15_ties": sp["counts"]["tie"], "note": note})
        md_rows.append([f"{a} − {b}", len(st), s["n_pairs"], fnum(s["mean"], 3, True), fnum(s["median"], 3, True),
                        f"[{fnum(lo, 3, True)}, {fnum(hi, 3, True)}]", f"{s['better']}/{s['within']}/{s['worse']}",
                        sp["n_classes_won"], f"{ea['a']}/{ea['b']}/{ea['tie']}", note])
        add_num(f"cmp_{key}_mean_diff", s["mean"], "dB", "segments.csv")
        add_num(f"cmp_{key}_median_diff", s["median"], "dB", "segments.csv")
        add_num(f"cmp_{key}_ci95_lo", lo, "dB", "segments.csv (cluster bootstrap over streams)")
        add_num(f"cmp_{key}_ci95_hi", hi, "dB", "segments.csv (cluster bootstrap over streams)")
        add_num(f"cmp_{key}_n_streams", len(st), "streams", "runs.csv")
        add_num(f"cmp_{key}_n_pairs", s["n_pairs"], "segments", "segments.csv")
        add_num(f"cmp_{key}_better", s["better"], "segments (> +0.5 dB)", "segments.csv")
        add_num(f"cmp_{key}_within", s["within"], "segments (|diff| <= 0.5 dB)", "segments.csv")
        add_num(f"cmp_{key}_worse", s["worse"], "segments (< -0.5 dB)", "segments.csv")
        add_num(f"cmp_{key}_classes_won_15db", sp["n_classes_won"], "classes of 5", "boundaries.csv")
        add_num(f"cmp_{key}_early_wins_a", ea["a"], "boundaries", "boundaries.csv")
        add_num(f"cmp_{key}_early_wins_b", ea["b"], "boundaries", "boundaries.csv")
        add_num(f"cmp_{key}_early_ties", ea["tie"], "boundaries", "boundaries.csv")
        log(f"  {a} - {b}: streams {len(st)}, pairs {s['n_pairs']}, mean {s['mean']:+.4f} dB, "
            f"95% CI [{lo:+.4f}, {hi:+.4f}], classes won@15dB {sp['n_classes_won']}, early a/b/tie "
            f"{ea['a']}/{ea['b']}/{ea['tie']}")
    hdr = ["comparison (a − b)", "streams", "segment pairs", "mean diff (dB)", "median diff (dB)",
           "95% CI of mean (dB), cluster bootstrap", "better / within / worse (±0.5 dB)",
           "classes won at 15 dB (of 5)", "early-NR wins a / b / tie (boundaries)", "note"]
    MD["T2"] = save_table("T2_comparisons", pd.DataFrame(rows), hdr, md_rows)
    log("T2 comparisons written")

    # ---- T3 per_class (+ true-mu share reconstructed from predictions.csv)
    log("T3: reconstructing the periodic true-μ share from predictions.csv (hop 100 ms, k=3, delay 240)")
    hit_c = {c: 0 for c in CLASSES}
    tot_c = {c: 0 for c in CLASSES}
    max_dev = 0.0
    exact_counts = True
    for s in D.streams:
        n = int(D.runs_i.loc[(s, "periodic"), "n"])
        pr = D.pred[(D.pred["stream"] == s) & (D.pred["hop_ms"] == 100)].sort_values("window_end_sample")
        swaps = reconstruct_swaps(pr, n)
        hit, tot = true_mu_counts(D, s, swaps)
        sh = sum(hit.values()) / (n - START)
        dev = abs(sh - float(D.runs_i.loc[(s, "periodic"), "share_true_mu_after_start"]))
        max_dev = max(max_dev, dev)
        sw_log = int(D.runs_i.loc[(s, "periodic"), "n_swaps_in_signal"])
        if len(swaps) != sw_log or sum(tot.values()) != n - START:
            exact_counts = False
        for c in CLASSES:
            hit_c[c] += hit[c]
            tot_c[c] += tot[c]
    pooled_rec = sum(hit_c.values()) / sum(tot_c.values())
    share_ok = (exact_counts and max_dev <= 1e-12 and abs(pooled_rec - 0.6884987871044201) <= TOL)
    log(f"  reconstructed pooled share {pooled_rec!r}; max per-stream deviation from runs.csv {max_dev:.3e}; "
        f"swap counts and sample totals consistent: {exact_counts}; reproduces G9: {share_ok}")
    add_num("true_mu_share_reconstruction_reproduces_G9", bool(share_ok), "bool", "predictions.csv")

    st, Jm = seg_pair(D, "periodic", "tuned_fixed")
    _, Jt = seg_pair(D, "true_class", "tuned_fixed")
    allc = [s for s in D.streams if all(D.status.loc[s, r] == "completed" for r in
                                        ["tuned_fixed", "periodic", "true_class"])]
    sg = D.seg[D.seg["run"].isin(["tuned_fixed", "periodic", "true_class"]) & D.seg["stream"].isin(allc)]
    piv = sg.pivot_table(index=["stream", "segment_index", "class"], columns="run", values="nr_db").reset_index()
    rows, md_rows = [], []
    for c in CLASSES + ["all"]:
        sub = piv if c == "all" else piv[piv["class"] == c]
        tf, pe, tc = sub["tuned_fixed"].mean(), sub["periodic"].mean(), sub["true_class"].mean()
        dp = (sub["periodic"] - sub["tuned_fixed"]).mean()
        dt = (sub["true_class"] - sub["tuned_fixed"]).mean()
        share = None
        if share_ok:
            share = (sum(hit_c.values()) / sum(tot_c.values())) if c == "all" else hit_c[c] / tot_c[c]
        rows.append({"class": c, "n_segments": int(len(sub)), "tuned_fixed_nr_db": tf, "periodic_nr_db": pe,
                     "true_class_nr_db": tc, "diff_periodic_minus_tuned_db": dp,
                     "diff_true_class_minus_tuned_db": dt, "periodic_true_mu_share": share})
        md_rows.append([c if c != "all" else "all classes", len(sub), fnum(tf), fnum(pe), fnum(tc),
                        fnum(dp, 3, True), fnum(dt, 3, True), "–" if share is None else fnum(share, 3)])
        k_ = "all" if c == "all" else c
        add_num(f"class_{k_}_n_segments", len(sub), "segments", "segments.csv")
        add_num(f"class_{k_}_diff_periodic_minus_tuned", dp, "dB", "segments.csv")
        add_num(f"class_{k_}_diff_true_class_minus_tuned", dt, "dB", "segments.csv")
        if share is not None:
            add_num(f"class_{k_}_periodic_true_mu_share", share, "fraction of samples from 1.015 s",
                    "predictions.csv + segments.csv")
    df3 = pd.DataFrame(rows)
    hdr = ["true class of segment", "segments", "tuned_fixed NR (dB)", "periodic NR (dB)", "true_class NR (dB)",
           "periodic − tuned_fixed (dB)", "true_class − tuned_fixed (dB)",
           "periodic true-μ share (fraction of samples from 1.015 s)"]
    if not share_ok:
        df3 = df3.drop(columns=["periodic_true_mu_share"])
        hdr, md_rows = hdr[:-1], [r[:-1] for r in md_rows]
        log("  true-μ share column LEFT OUT: reconstruction does not reproduce G9 exactly")
    MD["T3"] = save_table("T3_per_class", df3, hdr, md_rows)
    log("T3 per_class written")

    # ---- T4 threshold sweep (main comparison)
    stb, JBm = bnd_pair(D, "periodic", "tuned_fixed")
    rows, md_rows = [], []
    for t in THRESHOLDS:
        sp = speed_stats(JBm, t)
        rows.append({"threshold_db": t, "n_boundaries": sp["n"], "ties": sp["counts"]["tie"],
                     "periodic_wins": sp["counts"]["a"], "tuned_fixed_wins": sp["counts"]["b"],
                     "neither_reached": sp["counts"]["neither"], "both_at_floor": sp["both_at_floor"],
                     "reach_periodic": sp["reach_a"], "reach_tuned_fixed": sp["reach_b"],
                     "classes_won_by_periodic": sp["n_classes_won"]})
        md_rows.append([t, sp["n"], sp["counts"]["tie"], sp["counts"]["a"], sp["counts"]["b"],
                        sp["counts"]["neither"], sp["both_at_floor"], f"{sp['reach_a']}/{sp['reach_b']}",
                        sp["n_classes_won"]])
        for k_, v_, u_ in [("ties", sp["counts"]["tie"], "boundaries"), ("a_wins", sp["counts"]["a"], "boundaries"),
                           ("b_wins", sp["counts"]["b"], "boundaries"),
                           ("both_at_floor", sp["both_at_floor"], "boundaries (both times = 100 ms)"),
                           ("n_boundaries", sp["n"], "boundaries")]:
            add_num(f"speed_{t}db_{k_}", v_, u_, "boundaries.csv")
    hdr = ["threshold (dB)", "boundaries", "ties (time difference ≤ 50 ms)", "periodic faster", "tuned_fixed faster",
           "neither reached", "both at 100 ms floor", "reached: periodic / tuned_fixed",
           "classes won by periodic (of 5)"]
    MD["T4"] = save_table("T4_threshold_sweep", pd.DataFrame(rows), hdr, md_rows)
    log("T4 threshold_sweep written")

    # ---- T5 divergences
    rows, md_rows = [], []
    for r in RUN_ORDER:
        bad = [s for s in D.streams if D.status.loc[s, r] != "completed"]
        rows.append({"run": r, "engine": spec[r]["engine"], "n_diverged": len(bad), "n_streams": 19,
                     "streams": " ".join(bad)})
        md_rows.append([r, spec[r]["engine"] if spec[r]["engine"] == "nfxlms" else "plain", f"{len(bad)}/19",
                        ", ".join(bad) if bad else "–"])
    MD["T5"] = save_table("T5_divergences", pd.DataFrame(rows),
                          ["run", "engine", "diverged (streams of 19)", "diverged streams"], md_rows)
    pp = D.div[D.div["run"] == "plain_periodic"].sort_values("stream")
    rows, md_rows = [], []
    for _, r in pp.iterrows():
        inuse = r["predicted_class_in_use"] if isinstance(r["predicted_class_in_use"], str) else None
        before = not pd.isna(r["last_mu_change_sample"])
        rows.append({"stream": r["stream"], "time_s": r["time_s"], "true_segment_class": r["true_class"],
                     "mu_class_in_use": inuse if inuse else "global (start-up)",
                     "match": (inuse == r["true_class"]) if inuse else False,
                     "mu_change_before": before, "mu_in_use": r["mu_in_use"],
                     "ms_since_last_mu_change": r["ms_since_last_mu_change"] if before else None})
        md_rows.append([r["stream"], fnum(r["time_s"], 3), r["true_class"], inuse if inuse else "global (start-up)",
                        ("yes" if inuse == r["true_class"] else "no") if inuse else "n/a",
                        "yes" if before else "no", fnum(float(r["ms_since_last_mu_change"]), 1) if before else "–"])
    MD["T5b"] = save_table("T5_plain_periodic_breakdown", pd.DataFrame(rows),
                           ["stream", "diverged at (s)", "true segment class", "μ class in use (plain table)",
                            "in-use class = true class", "μ change before divergence",
                            "ms since last μ change"], md_rows)
    inuse = pp["predicted_class_in_use"]
    n_jh = int((inuse == "jackhammer").sum())
    n_jh_off = int(((inuse == "jackhammer") & (pp["true_class"] != "jackhammer")).sum())
    n_before = int(pp["last_mu_change_sample"].isna().sum())
    n_match = int((inuse == pp["true_class"]).sum())
    for k_, v_, u_ in [("plain_periodic_div_total", len(pp), "runs"), ("plain_periodic_div_jackhammer_mu", n_jh, "runs"),
                       ("plain_periodic_div_jackhammer_mu_nonjack_segment", n_jh_off, "runs"),
                       ("plain_periodic_div_before_any_mu_change", n_before, "runs"),
                       ("plain_periodic_div_inuse_equals_true", n_match, "runs")]:
        add_num(k_, v_, u_, "divergences.csv")
    log(f"T5 written: plain_periodic 12 divergences: jackhammer μ in use {n_jh} ({n_jh_off} in a non-jackhammer "
        f"segment), before any μ change {n_before}, μ class = true class {n_match}")

    # ---- T6 classifier timing
    rows, md_rows = [], []
    for lbl, d in [("all hops", D.timing["all"])] + [(f"hop {h} ms", D.timing["per_hop"][h]) for h in ("50", "100", "200")]:
        rows.append({"scope": lbl, "n_calls": d["n_calls"], "median_ms": d["median_ms"], "p95_ms": d["p95_ms"],
                     "p99_ms": d["p99_ms"], "max_ms": d["max_ms"], "share_over_15ms": d["share_over_15ms"]})
        md_rows.append([lbl, d["n_calls"], fnum(d["median_ms"]), fnum(d["p95_ms"]), fnum(d["p99_ms"]),
                        fnum(d["max_ms"]), f"{100 * d['share_over_15ms']:.1f}%"])
    ta = D.timing["all"]
    for k_ in ["n_calls", "median_ms", "p95_ms", "p99_ms", "max_ms", "share_over_15ms"]:
        add_num(f"timing_{k_}", ta[k_], {"n_calls": "calls", "share_over_15ms": "fraction of calls"}.get(k_, "ms"),
                "timing.json")
    MD["T6"] = save_table("T6_classifier_timing", pd.DataFrame(rows),
                          ["scope", "calls", "median (ms)", "p95 (ms)", "p99 (ms)", "max (ms)",
                           "calls > 15 ms"], md_rows)
    log("T6 classifier_timing written")

    # ---------------------------------------------------------------- STEP 3
    log("=" * 78)
    log("STEP 3 - figures")
    log("=" * 78)
    set_style()

    def save_fig(fig, stem):
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(out, "figures", f"{stem}.{ext}"), dpi=300)
        plt.close(fig)
        log(f"  {stem} (png 300 dpi + pdf) written")

    # F1 segment_diffs
    fig, ax = plt.subplots(figsize=(HALF, 7.2 * CM), constrained_layout=True)
    jr = np.random.default_rng(7)
    groups = [("periodic-tuned_fixed", BLUE, "periodic −\ntuned_fixed"),
              ("true_class-tuned_fixed", ORANGE, "true_class −\ntuned_fixed")]
    ax.axhspan(-DIFF_MARGIN, DIFF_MARGIN, color="#DDDDDD", zorder=0)
    ax.axhline(0, color=BLACK, lw=0.9, zorder=1)
    for i, (key, col, _) in enumerate(groups, start=1):
        d = CMP[key]["J"]["diff"].to_numpy()
        ax.boxplot([d], positions=[i], widths=0.5, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor="white", edgecolor=BLACK, lw=1.0),
                   medianprops=dict(color=BLACK, lw=1.6), whiskerprops=dict(lw=1.0, color=BLACK),
                   capprops=dict(lw=1.0, color=BLACK), zorder=2)
        ax.scatter(i + jr.uniform(-0.17, 0.17, len(d)), d, s=9, color=col, alpha=0.75, edgecolor="none", zorder=3)
        ax.scatter([i], [d.mean()], marker="D", s=34, color="white", edgecolor=BLACK, lw=1.2, zorder=4)
    ax.set_xticks([1, 2])
    ax.set_xticklabels([g[2] for g in groups])
    ax.set_xlim(0.45, 2.55)
    ax.set_ylabel("Per-segment NR difference (dB)")
    save_fig(fig, "F1_segment_diffs")

    # F2 per_class
    fig, ax = plt.subplots(figsize=(FULL, 6.6 * CM), constrained_layout=True)
    x = np.arange(5)
    w = 0.36
    t3 = pd.read_csv(os.path.join(out, "tables", "T3_per_class.csv")).set_index("class")
    ax.axhline(0, color=BLACK, lw=0.9)
    b1 = ax.bar(x - w / 2, [t3.loc[c, "diff_periodic_minus_tuned_db"] for c in CLASSES], w, color=BLUE,
                edgecolor=BLACK, lw=0.6, label="periodic − tuned_fixed")
    b2 = ax.bar(x + w / 2, [t3.loc[c, "diff_true_class_minus_tuned_db"] for c in CLASSES], w, color=ORANGE,
                edgecolor=BLACK, lw=0.6, hatch="///", label="true_class − tuned_fixed")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n(n={int(t3.loc[c, 'n_segments'])})" for c in CLASSES])
    ax.set_ylabel("Mean segment NR diff (dB)")
    ax.legend(frameon=False, loc="upper left", ncol=2)
    ax.set_ylim(min(0, ax.get_ylim()[0]), ax.get_ylim()[1] * 1.25)
    save_fig(fig, "F2_per_class")

    # F3 sensitivity
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(FULL, 6.4 * CM), sharey=True, constrained_layout=True)

    def panel(ax, keys, labels, mains, xlabel):
        ax.axhline(0, color=BLACK, lw=0.9)
        for i, (k_, lbl, is_main) in enumerate(zip(keys, labels, mains)):
            c_ = CMP[k_]
            m = c_["stats"]["mean"]
            lo, hi = c_["ci"]
            ax.errorbar([i], [m], yerr=[[m - lo], [hi - m]], fmt="s" if is_main else "o", color=BLUE if is_main else BLACK,
                        mfc=BLUE if is_main else "white", mec=BLUE if is_main else BLACK, ms=6.5, capsize=3, lw=1.2)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels(labels)
        ax.set_xlim(-0.5, len(keys) - 0.5)
        ax.set_xlabel(xlabel)

    mu_ch = {r: float(D.runs[D.runs["run"] == r]["n_mu_changes"].mean()) for r in
             ["periodic_hop50", "periodic", "periodic_hop200"]}
    panel(axa, ["periodic_hop50-tuned_fixed", "periodic-tuned_fixed", "periodic_hop200-tuned_fixed"],
          [f"50\n({mu_ch['periodic_hop50']:.1f} μ changes)", f"100\n({mu_ch['periodic']:.1f})",
           f"200\n({mu_ch['periodic_hop200']:.1f})"], [False, True, False],
          "Classifier hop (ms); mean μ changes per stream")
    panel(axb, ["periodic_delay0-tuned_fixed", "periodic-tuned_fixed", "periodic_delay100-tuned_fixed"],
          ["0\n ", "15\n ", "100\n "], [False, True, False], "Decision delay (ms)")
    axa.set_ylabel("Mean segment NR diff\nvs tuned_fixed (dB)")
    axa.text(0.02, 0.97, "(a)", transform=axa.transAxes, va="top", fontweight="bold")
    axb.text(0.02, 0.97, "(b)", transform=axb.transAxes, va="top", fontweight="bold")
    axb.spines["left"].set_visible(False)
    axb.tick_params(left=False)
    save_fig(fig, "F3_sensitivity")

    # F4 classifier timeline
    shares = D.runs[D.runs["run"] == "periodic"].set_index("stream")["share_true_mu_after_start"]
    med = float(np.median(shares.to_numpy()))
    cand = sorted(shares.index[np.isclose(shares.to_numpy(), med, rtol=0, atol=0)].tolist())
    if not cand:
        stop("median share not attained by any stream")
    f4 = cand[0]
    log(f"F4 stream choice: median of the 19 periodic true-μ shares = {med!r}; streams equal to it: {cand}; "
        f"chosen (alphabetically first): {f4}; its share {shares[f4]:.4f}")
    add_num("f4_stream", f4, "stream id", "runs.csv (median true-mu share rule)")
    add_num("f4_stream_true_mu_share", float(shares[f4]), "fraction of samples from 1.015 s", "runs.csv")
    add_num("true_mu_share_median_of_19", med, "fraction of samples from 1.015 s", "runs.csv")
    n4 = int(D.runs_i.loc[(f4, "periodic"), "n"])
    bb = D.bnd[(D.bnd["run"] == "tuned_fixed") & (D.bnd["stream"] == f4)].sort_values("boundary_index")
    b_samples = [int(v) for v in bb["sample"]]
    seg_cls = [bb["previous_class"].iloc[0]] + list(bb["new_class"])
    pr4 = D.pred[(D.pred["stream"] == f4) & (D.pred["hop_ms"] == 100)].sort_values("window_end_sample")
    swaps4 = reconstruct_swaps(pr4, n4)
    lvl = {"global μ\n(start-up)": 0, **{c: i + 1 for i, c in enumerate(CLASSES)}}
    glob_lbl = "global μ\n(start-up)"
    fig, ax = plt.subplots(figsize=(FULL, 7.4 * CM), constrained_layout=True)
    edges = [0] + b_samples + [n4]
    xs, ys = [], []
    for i, c in enumerate(seg_cls):
        xs += [edges[i], edges[i + 1]]
        ys += [lvl[c]] * 2
    ax.plot(np.array(xs) / SR, ys, color="#9A9A9A", lw=6, solid_capstyle="butt", label="True class", zorder=1)
    ux = [0] + [a for a, _ in swaps4] + [n4]
    uy = [lvl[glob_lbl]] + [lvl[c] for _, c in swaps4]
    ax.step(np.array(ux) / SR, uy + [uy[-1]], where="post", color=BLUE, lw=2.0,
            label="Class in use (periodic: 3 identical predictions, 15 ms delay)", zorder=3)
    ax.scatter(pr4["window_end_sample"] / SR, [lvl[c] for c in pr4["predicted_class"]], s=11, marker="x",
               color=BLACK, lw=0.8, label="Raw prediction (every 100 ms)", zorder=4)
    for bsmp in b_samples:
        ax.axvline(bsmp / SR, color=BLACK, ls="--", lw=0.7, zorder=0)
    ax.set_yticks(list(lvl.values()))
    ax.set_yticklabels(list(lvl.keys()))
    ax.set_ylim(-0.5, 5.5)
    ax.set_xlim(0, n4 / SR)
    ax.set_xlabel("Time (s)")
    fig.legend(loc="outside lower center", ncol=1, frameon=False)
    save_fig(fig, "F4_classifier_timeline")

    # F5 engine_stability
    fig, ax = plt.subplots(figsize=(FULL, 5.4 * CM), constrained_layout=True)
    items = [("fixed_0.0059 (plain)", "fixed_0.0059", VERM, "///"),
             ("plain_tuned_fixed (plain)", "plain_tuned_fixed", VERM, "///"),
             ("plain_periodic (plain)", "plain_periodic", VERM, "///"),
             ("tuned_fixed (normalized)", "tuned_fixed", BLUE, ""),
             ("periodic (normalized)", "periodic", BLUE, "")]
    vals = [int((D.runs[D.runs["run"] == r]["status"] != "completed").sum()) for _, r, _, _ in items]
    ypos = np.arange(len(items))[::-1]
    for (lbl, r, col, hat), y, v in zip(items, ypos, vals):
        ax.barh(y, v, color=col, edgecolor=BLACK, lw=0.6, hatch=hat, height=0.62)
        ax.text(v + 0.25, y, str(v), va="center")
    ax.set_yticks(ypos)
    ax.set_yticklabels([i[0] for i in items])
    ax.set_xlim(0, 19)
    ax.set_xticks([0, 3, 6, 9, 12, 15, 19])
    ax.set_xlabel("Streams diverged (of 19)")
    save_fig(fig, "F5_engine_stability")

    # F6 timing (percentiles only: individual call times are not saved)
    fig, ax = plt.subplots(figsize=(FULL, 6.0 * CM), constrained_layout=True)
    scopes = [("hop 50 ms", D.timing["per_hop"]["50"]), ("hop 100 ms", D.timing["per_hop"]["100"]),
              ("hop 200 ms", D.timing["per_hop"]["200"]), ("all hops", D.timing["all"])]
    marks = [("median_ms", "o", "median"), ("p95_ms", "s", "95th percentile"), ("p99_ms", "^", "99th percentile"),
             ("max_ms", "D", "max")]
    ypos = np.arange(len(scopes))[::-1]
    ax.axvline(15, color=VERM, lw=1.4, ls="--", label="15 ms budget")
    cols = [BLACK, BLUE, ORANGE, PURPLE]
    for (k_, mk, nm), col in zip(marks, cols):
        ax.scatter([d[k_] for _, d in scopes], ypos, marker=mk, s=38, color=col, edgecolor=BLACK, lw=0.5, label=nm,
                   zorder=3)
    ax.set_yticks(ypos)
    ax.set_yticklabels([f"{n_}\n(n={d['n_calls']})" for n_, d in scopes])
    ax.set_xscale("log")
    ax.set_xticks([8, 10, 15, 20, 30, 50, 70])
    ax.set_xticklabels(["8", "10", "15", "20", "30", "50", "70"])
    ax.minorticks_off()
    ax.set_xlim(8, 85)
    ax.set_xlabel("Classifier call time (ms, log scale)")
    fig.legend(loc="outside right center", frameon=False)
    save_fig(fig, "F6_timing_hist")

    # F7 paths check
    f7_done, f7_note = False, ""
    f7r = f7_compute()
    loss, diag_dev, dev_loss = f7r["loss"], f7r["diag_dev"], f7r["dev_loss"]
    mean_bp, mean_cl, mx, repro = f7r["mean_bp"], f7r["mean_cl"], f7r["mx"], f7r["repro"]
    log(f"F7 reproduction: diag(matrix) vs summary own max dev {diag_dev:.2e}; own−pooled vs stored loss_global max "
        f"dev {dev_loss:.2e}; mean band-pass {mean_bp:.4f}; mean causality-limited {mean_cl:.4f}; max over "
        f"band-pass + causality-limited {mx[0]:+.4f} ({mx[1]}, {mx[2]}); reproduces P10a values: {repro}")
    add_num("f7_mean_loss_bandpass", mean_bp, "dB (own-class NR − pooled NR)", "p10a summary.csv")
    add_num("f7_mean_loss_causal_limited", mean_cl, "dB (own-class NR − pooled NR)", "p10a summary.csv")
    add_num("f7_max_loss_bandpass_causal", mx[0], "dB (own-class NR − pooled NR)", "p10a summary.csv")
    add_num("f7_max_loss_class", mx[2], "class", "p10a summary.csv")
    add_num("f7_max_loss_setup", mx[1], "setup", "p10a summary.csv")
    add_num("f7_current_max_loss", max(loss["current"].values()), "dB (own-class NR − pooled NR; NR values ~280-293 dB)",
            "p10a summary.csv")
    if repro:
        f7_plot(f7r, os.path.join(out, "figures"))
        log("  F7_paths_check (png 300 dpi + pdf) written")
        f7_done = True
    else:
        f7_note = "values did not reproduce"
        log("  F7 SKIPPED: " + f7_note)
    add_num("f7_produced", f7_done, "bool", "p10a summary.csv")

    # ---------------------------------------------------------------- STEP 4
    log("=" * 78)
    log("STEP 4 - numbers.json and captions.md")
    log("=" * 78)
    def gate_unit(name):
        n = name.lower()
        if n.startswith("threshold"):
            return "dB"
        if "(%" in n:
            return "%"
        if "db" in n:
            return "dB"
        if "(ms" in n:
            return "ms"
        if "share" in n:
            return "fraction"
        return "count"

    for g in GATE_ROWS:
        key = "gate_" + g["id"] + "_" + "".join(ch if ch.isalnum() else "_" for ch in g["name"])[:70]
        add_num(key, g["recomputed"], gate_unit(g["name"]), "recomputed from CSVs (gate table in evaluate_log.txt)")
    # plain-named headline aliases
    cm = CMP["periodic-tuned_fixed"]
    for k_, v_, u_ in [("main_mean_diff", cm["stats"]["mean"], "dB"), ("main_median_diff", cm["stats"]["median"], "dB"),
                       ("main_ci95_lo", cm["ci"][0], "dB"), ("main_ci95_hi", cm["ci"][1], "dB"),
                       ("main_n_segments", cm["stats"]["n_pairs"], "segments"),
                       ("main_better", cm["stats"]["better"], "segments (> +0.5 dB)"),
                       ("main_within", cm["stats"]["within"], "segments (|diff| <= 0.5 dB)"),
                       ("main_worse", cm["stats"]["worse"], "segments (< -0.5 dB)"),
                       ("oracle_mean_diff", CMP["true_class-tuned_fixed"]["stats"]["mean"], "dB"),
                       ("hop50_minus_hop100_mean_diff", CMP["periodic_hop50-tuned_fixed"]["stats"]["mean"]
                        - cm["stats"]["mean"], "dB")]:
        add_num(k_, v_, u_, "segments.csv")
    for h in ("50", "100", "200"):
        for k_ in ["n_calls", "median_ms", "p95_ms", "p99_ms", "max_ms", "share_over_15ms"]:
            add_num(f"timing_hop{h}_{k_}", D.timing["per_hop"][h][k_],
                    {"n_calls": "calls", "share_over_15ms": "fraction of calls"}.get(k_, "ms"), "timing.json")
    add_num("bootstrap_resamples", B_RESAMPLES, "resamples", "settings")
    add_num("bootstrap_seed", SEED, "numpy default_rng seed", "settings")
    sp15 = CMP["periodic-tuned_fixed"]["speed"]
    add_num("main_boundaries_total", sp15["n"], "boundaries", "boundaries.csv")
    add_num("main_boundaries_tied_15db", sp15["counts"]["tie"], "boundaries", "boundaries.csv")
    add_num("main_boundaries_both_at_floor_15db", sp15["both_at_floor"], "boundaries", "boundaries.csv")
    add_num("main_classes_won_15db", sp15["n_classes_won"], "classes of 5", "boundaries.csv")
    add_num("pooled_true_mu_share_periodic", pooled_rec if share_ok else 0.6884987871044201,
            "fraction of samples from 1.015 s", "runs.csv")
    with open(os.path.join(out, "numbers.json"), "w", encoding="utf-8") as f:
        json.dump(NUMS, f, indent=1, ensure_ascii=False)
    log(f"numbers.json written: {len(NUMS)} entries")

    c_main = CMP["periodic-tuned_fixed"]
    s_main = c_main["stats"]
    c_or = CMP["true_class-tuned_fixed"]
    c_h50, c_h100, c_h200 = CMP["periodic_hop50-tuned_fixed"], c_main, CMP["periodic_hop200-tuned_fixed"]
    c_d0, c_d100 = CMP["periodic_delay0-tuned_fixed"], CMP["periodic_delay100-tuned_fixed"]
    c_fx, c_pl = CMP["periodic-fixed_0.0059"], CMP["plain_periodic-plain_tuned_fixed"]
    c_os, c_un = CMP["periodic-one_shot"], CMP["periodic_unsmoothed-tuned_fixed"]
    hop_overlap = (max(c["ci"][0] for c in (c_h50, c_h100, c_h200)) <=
                   min(c["ci"][1] for c in (c_h50, c_h100, c_h200)))
    hop_gap = c_h50["stats"]["mean"] - c_h100["stats"]["mean"]
    ci_txt = lambda c: f"[{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}]"  # noqa: E731
    v_t1 = D.runs[(D.runs["run"] == "periodic")]["n_mu_changes"].mean()

    cap = []
    cap.append("# Captions\n")
    cap.append(f"**Table T1 (run_summary).** The 12 runs on the 19 test streams: 5 main and 4 supporting runs of the "
               f"normalized engine and 3 plain-engine references. Whole-stream NR is the mean ± SD (n−1) over the streams "
               f"each run completed, measured from 1.015 s; plain-engine runs diverged on 3, 6 and 12 streams, so their "
               f"averages cover fewer streams. μ changes are counted in the planned schedule over the whole stream "
               f"(mean {v_t1:.2f} per stream for periodic).\n")
    cap.append(f"**Table T2 (comparisons).** Main result: periodic − tuned_fixed is {s_main['mean']:+.2f} dB mean "
               f"per-segment NR (median {s_main['median']:+.2f} dB; {s_main['better']} segments better by more than "
               f"0.5 dB, {s_main['within']} within ±0.5 dB, {s_main['worse']} worse; {s_main['n_pairs']} segments, "
               f"{len(c_main['streams'])} streams). The 95% intervals are cluster bootstrap over streams "
               f"({B_RESAMPLES:,} resamples) and are descriptive only; the true-class (oracle) run gives "
               f"{c_or['stats']['mean']:+.2f} dB, the ceiling observed for this schedule family (a diagnostic, not "
               f"guaranteed to be the best possible). periodic − fixed_0.0059 ({c_fx['stats']['mean']:+.1f} dB, "
               f"{len(c_fx['streams'])} streams) is an engine (normalization) effect, not ML; the plain-engine pair "
               f"covers {len(c_pl['streams'])} streams only, plain_periodic diverged on 12 of 19 against 6 of 19, and it "
               f"is not claimed better.\n")
    t3 = pd.read_csv(os.path.join(out, "tables", "T3_per_class.csv")).set_index("class")
    best_c = max(CLASSES, key=lambda c: t3.loc[c, "diff_periodic_minus_tuned_db"])
    cap.append(f"**Table T3 (per_class).** Mean segment NR by true class for tuned_fixed, periodic and true_class, "
               f"and the differences against tuned_fixed ({int(t3.loc['all', 'n_segments'])} segments, 19 streams); "
               f"the per-class periodic − tuned_fixed means range from "
               f"{t3.loc[CLASSES, 'diff_periodic_minus_tuned_db'].min():+.2f} to "
               f"{t3.loc[CLASSES, 'diff_periodic_minus_tuned_db'].max():+.2f} dB ({best_c} highest). "
               + ("The true-μ share is the fraction of samples from 1.015 s on which the periodic schedule uses the true "
                  "class's μ̃, rebuilt from predictions.csv and matching the saved pooled value "
                  f"({0.6884987871044201:.3f})." if share_ok else "The true-μ share column is left out because it could "
                                                                      "not be reproduced exactly.") + "\n")
    cap.append(f"**Table T4 (threshold_sweep).** Time to reach each NR threshold after a boundary, periodic vs tuned_fixed, "
               f"54 boundaries. At 15 dB all 54 boundaries tied, 51 of them with both runs at the 100 ms measurement "
               f"floor, so periodic won {sp15['n_classes_won']} of 5 classes and the Phase 6 target (at least 3 of 5 "
               f"classes faster to 15 dB) was not met; at 3–12 dB all 54 boundaries sit at the floor for both runs.\n")
    cap.append(f"**Table T5 (divergences).** Streams on which each run diverged (|e| > 10); the 9 normalized runs diverged "
               f"on none. Of the 12 plain_periodic divergences, {n_jh} occurred with the jackhammer μ in use "
               f"({n_jh_off} of them in a non-jackhammer segment) and {n_before} before any μ change; "
               f"{n_match} occurred with the in-use class equal to the true class.\n")
    cap.append(f"**Table T6 (classifier_timing).** Per-call time of FrozenClassifier.predict_proba (features + inference): "
               f"median {ta['median_ms']:.2f} ms, p95 {ta['p95_ms']:.2f} ms, p99 {ta['p99_ms']:.2f} ms, max "
               f"{ta['max_ms']:.2f} ms over {ta['n_calls']:,} calls ({100 * ta['share_over_15ms']:.1f}% above 15 ms). "
               f"Desktop CPU, one thread; not an embedded figure.\n")
    cap.append(f"**Figure F1 (segment_diffs).** Per-segment NR difference against tuned_fixed for periodic "
               f"({s_main['n_pairs']} segments, mean {s_main['mean']:+.2f} dB) and the true-class oracle "
               f"({c_or['stats']['n_pairs']} segments, mean {c_or['stats']['mean']:+.2f} dB). Dots are segments, boxes "
               f"show quartiles and median, diamonds the mean, and the grey band is ±0.5 dB.\n")
    cap.append(f"**Figure F2 (per_class).** Mean per-segment NR difference against tuned_fixed by true class for "
               f"periodic and for the true-class run; n is the number of segments in the class.\n")
    cap.append(f"**Figure F3 (sensitivity).** Mean per-segment NR difference against tuned_fixed with 95% cluster-bootstrap "
               f"intervals. (a) Hop 50 / 100 / 200 ms: {c_h50['stats']['mean']:+.3f} / {c_h100['stats']['mean']:+.3f} / "
               f"{c_h200['stats']['mean']:+.3f} dB; hop 50 ms had the highest mean, {hop_gap:.3f} dB above 100 ms, on "
               f"the test streams, and was not chosen in advance (the three intervals "
               f"{'overlap' if hop_overlap else 'do not all overlap'}; no test was made). (b) Decision delay 0 / 15 / 100 "
               f"ms: {c_d0['stats']['mean']:+.3f} / {c_h100['stats']['mean']:+.3f} / {c_d100['stats']['mean']:+.3f} dB. "
               f"The square marks the pre-specified setting (hop 100 ms, delay 15 ms).\n")
    cap.append(f"**Figure F4 (classifier_timeline).** Stream {f4}, chosen by a fixed rule (the stream whose periodic true-μ "
               f"share, {shares[f4]:.3f}, is the median of the 19): true class of each segment, the class whose μ̃ the "
               f"periodic run uses, and the raw prediction for each 100 ms window; dashed lines are the true boundaries.\n")
    cap.append(f"**Figure F5 (engine_stability).** Streams diverged out of 19: fixed_0.0059 {vals[0]}, plain_tuned_fixed "
               f"{vals[1]}, plain_periodic {vals[2]} (plain engine, references) and 0 for tuned_fixed and periodic "
               f"(normalized engine, the main engine).\n")
    cap.append(f"**Figure F6 (timing_hist).** Classifier call time at each hop and over all {ta['n_calls']:,} calls: "
               f"median, 95th and 99th percentile and maximum against the 15 ms budget. Individual call times were not "
               f"saved, so percentiles are shown instead of a histogram; nothing was re-timed.\n")
    if f7_done:
        cap.append(f7_caption(f7r))
    else:
        cap.append("**Figure F7 (paths_check).** Not produced: the P10a values did not reproduce.\n")
    with open(os.path.join(out, "captions.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(cap))
    log("captions.md written")

    # ---------------------------------------------------------------- hash check
    log("=" * 78)
    log("protection check - inputs re-hashed")
    log("=" * 78)
    ha = {p.replace("\\", "/"): sha256(p) for p in ALL_INPUTS}
    same = [p for p in hb if ha.get(p) == hb[p]]
    ok = len(same) == len(hb) == len(ha) and len(hb) > 0
    lines = [f"input files hashed before: {len(hb)}; after: {len(ha)}; matching: {len(same)}",
             f"hash check: {'PASS' if ok else 'FAIL'}"] + [f"changed: {p}" for p in hb if ha.get(p) != hb[p]]
    with open(os.path.join(out, "evaluate_hash_check.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    for s in lines:
        log(s)
    log(f"run time: {time.perf_counter() - t_start:.1f} s")
    write_log()


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:2] == ["--only", "F7"]:
        only_f7(args[2] if len(args) > 2 else OUT_DEFAULT)
    else:
        if args:
            OUT[0] = args[0]
        main()
