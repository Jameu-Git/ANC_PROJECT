"""
test_nfxlms.py
--------------
P08 tests of nfxlms.py (power-normalized FxLMS engine). N1-N6 pass/fail, N7
descriptive, timing, SHA-256 protection check.

Loads only the 50 mu-tuning files (results/optuna/study_stats.json train_files,
2 s capped load) and streams_calib/ (CAL_00..CAL_09). streams/ is hashed only,
never loaded. classifier_runtime is not imported; compute_predictions is not
called. Only pipeline.FxLMSDiverged is caught; any other exception stops the run.

Run: D:\\Anaconda3\\envs\\anc_env\\python.exe test_nfxlms.py
Outputs: results/pipeline/p08_nfxlms_tests/
"""

import csv
import datetime
import hashlib
import inspect
import json
import math
import os
import re
import sys
import time

import numpy as np

import nfxlms as nf
import pipeline as pl
import stream_metrics as sm
from baseline_fxlms import run_fxlms
from build_streams import CSV_PATH, STATS_PATH, clip_path
from stream_utils import load_stream

OUT_DIR = os.path.join("results", "pipeline", "p08_nfxlms_tests")
CALIB_DIR = "streams_calib"
MU_PARAMS_PATH = os.path.join("results", "optuna", "optimal_params.json")
P07A_RUNS = os.path.join("results", "pipeline", "p07a_stability", "stream_runs.csv")
CLASSES = ["air_conditioner", "engine_idling", "jackhammer", "siren", "street_music"]
STREAM_NAMES = [f"CAL_{i:02d}" for i in range(10)]
RUN_NAMES = ["tuned_fixed", "true_class"] + [f"fixed_{c}" for c in CLASSES]

HASH_DIRS = ["streams", "streams_calib", os.path.join("models", "final"),
             os.path.join("results", "optuna"), os.path.join("results", "optuna_global")]
HASH_FILES = ["pipeline.py", "baseline_fxlms.py", "stream_metrics.py", "stream_utils.py"]

ANCHOR_FILE = "36263-9-0-13.wav"
ANCHOR_SAMPLE = 184
N1_CAL_DIV = {"CAL_00": 17021, "CAL_01": 1501}
N6_P07A = {
    "CAL_00": {"tuned_fixed": 96646, "true_class": 17021, "fixed_air_conditioner": 384,
               "fixed_jackhammer": 216, "fixed_siren": 416},
    "CAL_01": {"tuned_fixed": 1501, "true_class": 1501, "fixed_air_conditioner": 494,
               "fixed_engine_idling": 1517, "fixed_jackhammer": 198, "fixed_siren": 1446},
}
N4_CLASSES = ["air_conditioner", "engine_idling", "jackhammer"]
N4_MAX_D = 0.5            # clip rule fixed before running: first file per class with max|d| <= 0.5
N4_MU = 0.05
N5_MU1, N5_MU2 = 0.01, 0.1
N5_SWAPS = [16240, 100000, 200000]
N7_MUS = [0.001, 0.01, 0.1, 1.0]
TIMING_MU_NORM = 0.01

_LOG = []
_RESULTS = []


def log(*args):
    s = " ".join(str(a) for a in args)
    print(s, flush=True)
    _LOG.append(s)


def record(test, ok, n_checked, detail):
    ok = bool(ok) and n_checked > 0
    _RESULTS.append((test, ok, n_checked, detail))
    log(f"{test}: {'PASS' if ok else 'FAIL'} ({n_checked} checked) {detail}")


def write_report():
    with open(os.path.join(OUT_DIR, "test_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(_LOG) + "\n")


# =============================================================================
# HELPERS
# =============================================================================
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def protected_hashes():
    out = {}
    for d in HASH_DIRS:
        for root, _dirs, files in os.walk(d):
            for fn in files:
                p = os.path.join(root, fn).replace("\\", "/")
                out[p] = sha256(p)
    for p in HASH_FILES:
        out[p] = sha256(p)
    return dict(sorted(out.items()))


def load_mus():
    with open(MU_PARAMS_PATH, "r", encoding="utf-8") as f:
        params = json.load(f)
    return {c: float(params[c]["optimal_mu"]) for c in CLASSES}, pl.load_mu_global()


def load_tuning():
    import pandas as pd
    df = pd.read_csv(CSV_PATH)
    with open(STATS_PATH, "r", encoding="utf-8") as f:
        stats = json.load(f)
    out = []
    for c in CLASSES:
        for fn in stats[c]["train_files"]:
            row = df[df["slice_file_name"] == fn]
            assert len(row) == 1 and row.iloc[0]["class"] == c, fn
            out.append((c, int(row.iloc[0]["fold"]), fn))
    assert len(out) == 50 and len({t[2] for t in out}) == 50
    return out


def load_clip(fold, fn):
    import librosa
    x, sr = librosa.load(clip_path(fold, fn), sr=16000, duration=2.0)
    assert sr == 16000
    return x


def outcome(fn, *a, **k):
    """Run fn; return ("ok", result) or ("div", FxLMSDiverged). Nothing else is caught."""
    try:
        return "ok", fn(*a, **k)
    except pl.FxLMSDiverged as exc:
        return "div", exc


def same_exc(a, b):
    return (type(a) is type(b) and a.sample == b.sample and a.reason == b.reason
            and (a.abs_e == b.abs_e or (math.isnan(a.abs_e) and math.isnan(b.abs_e)))
            and str(a) == str(b) and np.array_equal(a.e_partial, b.e_partial))


def same_sim(oa, ob):
    """Compare two simulate outcomes. Returns (equal, short description)."""
    (sa, ra), (sb, rb) = oa, ob
    if sa != sb:
        return False, f"status {sa} vs {sb}"
    if sa == "div":
        return same_exc(ra, rb), f"DIV@{ra.sample}/{rb.sample}"
    eq = (np.array_equal(ra["e"], rb["e"]) and np.array_equal(ra["W"], rb["W"])
          and np.array_equal(ra["d_all"], rb["d_all"])
          and all(np.array_equal(ra["state"][k], rb["state"][k]) for k in ra["state"]))
    return eq, "completed"


def first_diff(a, b):
    m = min(len(a), len(b))
    idx = np.flatnonzero(a[:m] != b[:m])
    return int(idx[0]) if len(idx) else None


def stream_inputs(name):
    st = load_stream(name, CALIB_DIR)
    assert st["sr"] == 16000 and st["class_names"] == CLASSES, name
    x = st["audio"]
    return st, x, [int(b) for b in st["boundaries_samples"]], [g["class"] for g in st["segments"]]


# =============================================================================
# N1 / N2: plain mirror
# =============================================================================
def n1_n2(tuning, mu_table, mu_global):
    log("\n=== N1 Plain mirror, engine: simulate_n(normalize=False) vs pipeline.simulate ===")
    cases = []
    for c in CLASSES:
        for cls, fold, fn in [t for t in tuning if t[0] == c][:2]:
            for mname, mu in ((f"table_{c}", mu_table[c]), ("0.0059", 0.0059)):
                cases.append((cls, fold, fn, mname, mu))
    n_ok, n_chk = 0, 0
    for cls, fold, fn, mname, mu in cases:
        x = load_clip(fold, fn)
        mu_arr = np.full(len(x), mu, dtype=np.float64)
        a = outcome(nf.simulate_n, x, mu_arr, normalize=False)
        b = outcome(pl.simulate, x, mu_arr)
        eq, desc = same_sim(a, b)
        n_chk += 1
        n_ok += eq
        log(f"  {fn:22s} {cls[:6]:6s} mu={mname:22s} n={len(x)} {desc:12s} equal={eq}")
    for name in ("CAL_00", "CAL_01"):
        st, x, bnd, segc = stream_inputs(name)
        mu_arr, _ = pl.schedule_true_class(len(x), bnd, segc, mu_table, mu_global)
        a = outcome(nf.simulate_n, x, mu_arr, normalize=False)
        b = outcome(pl.simulate, x, mu_arr)
        eq, desc = same_sim(a, b)
        exp = N1_CAL_DIV[name]
        div_ok = a[0] == "div" and a[1].sample == exp and b[0] == "div" and b[1].sample == exp
        n_chk += 1
        n_ok += eq and div_ok
        log(f"  {name} true_class n={len(x)} {desc} expected DIV@{exp} -> equal={eq} sample_match={div_ok}")
    record("N1", n_ok == n_chk, n_chk, f"{n_ok}/{n_chk} identical (e, W, d_all, state or exception)")

    log("\n=== N2 Plain mirror, file level: run_file_n(normalize=False) vs run_fxlms(show_plots=False) ===")
    n_ok, n_chk = 0, 0
    for cls, fold, fn, mname, mu in cases:
        path = clip_path(fold, fn)
        a = outcome(nf.run_file_n, path, mu, normalize=False)
        try:
            b = ("ok", run_fxlms(path, mu=mu, show_plots=False))
        except RuntimeError as exc:
            if isinstance(exc, pl.FxLMSDiverged):
                raise
            b = ("rt", exc)
        n_chk += 1
        if a[0] == "ok" and b[0] == "ok":
            ra, rb = a[1], b[1]
            bad = []
            if set(ra) != set(rb):
                bad.append(f"keys {sorted(set(ra) ^ set(rb))}")
            for k in rb:
                va, vb = ra.get(k), rb[k]
                if isinstance(vb, np.ndarray):
                    ok = isinstance(va, np.ndarray) and va.dtype == vb.dtype and np.array_equal(va, vb)
                elif vb is None:
                    ok = va is None
                else:
                    ok = type(va) is type(vb) and va == vb
                if not ok:
                    bad.append(k)
            eq = not bad
            log(f"  {fn:22s} mu={mname:22s} completed, {len(rb)} keys, mismatched={bad}")
        elif a[0] == "div" and b[0] == "rt":
            m = re.match(r"FxLMS diverged at sample (\d+):", str(b[1]))
            eq = m is not None and int(m.group(1)) == a[1].sample and str(a[1]) == str(b[1])
            log(f"  {fn:22s} mu={mname:22s} both diverged at {a[1].sample}/{m.group(1) if m else '?'}, "
                f"messages equal={str(a[1]) == str(b[1])}")
        else:
            eq = False
            log(f"  {fn:22s} mu={mname:22s} STATUS MISMATCH {a[0]} vs {b[0]}")
        n_ok += eq
    # anchor
    tf = [t for t in tuning if t[2] == ANCHOR_FILE][0]
    path = clip_path(tf[1], tf[2])
    a = outcome(nf.run_file_n, path, mu_global, normalize=False)
    try:
        run_fxlms(path, mu=mu_global, show_plots=False)
        b = None
    except RuntimeError as exc:
        b = exc
    m = re.match(r"FxLMS diverged at sample (\d+):", str(b)) if b is not None else None
    anc_ok = (a[0] == "div" and a[1].sample == ANCHOR_SAMPLE and m is not None
              and int(m.group(1)) == ANCHOR_SAMPLE and str(a[1]) == str(b))
    n_chk += 1
    n_ok += anc_ok
    log(f"  anchor {ANCHOR_FILE} mu_global: run_file_n {'DIV@' + str(a[1].sample) if a[0] == 'div' else a[0]}, "
        f"run_fxlms {'DIV@' + m.group(1) if m else 'no divergence'}; expected {ANCHOR_SAMPLE} -> {anc_ok}")
    log(f"  issubclass(FxLMSDiverged, RuntimeError) = {issubclass(pl.FxLMSDiverged, RuntimeError)}")
    record("N2", n_ok == n_chk, n_chk, f"{n_ok}/{n_chk} (20 file cases + anchor)")


# =============================================================================
# N3: independent pure-Python reference
# =============================================================================
class RefDiverged(Exception):
    def __init__(self, sample):
        super().__init__(sample)
        self.sample = sample


def ref_nfxlms(x, mu, delta, L=128):
    """Plain-Python normalized FxLMS. Zero-power rule: skip the update if delta + E == 0."""
    Pl, Sl, Sh = [float(v) for v in pl.P], [float(v) for v in pl.S], [float(v) for v in pl.S_hat]
    x = [float(v) for v in x]
    N = len(x)
    d = [sum(Pl[k] * x[n - k] for k in range(len(Pl)) if n - k >= 0) for n in range(N)]
    xp = [sum(Sh[k] * x[n - k] for k in range(len(Sh)) if n - k >= 0) for n in range(N)]
    W = [0.0] * L
    y = [0.0] * N
    e = [0.0] * N
    n_skip = 0
    for n in range(N):
        y[n] = sum(W[k] * x[n - k] for k in range(L) if n - k >= 0)
        yp = sum(Sl[k] * y[n - k] for k in range(len(Sl)) if n - k >= 0)
        e[n] = d[n] - yp
        if not math.isfinite(e[n]) or abs(e[n]) > 10.0:
            raise RefDiverged(n)
        E = sum(xp[n - k] ** 2 for k in range(L) if n - k >= 0)
        if delta + E > 0.0:
            g = mu / (delta + E)
            for k in range(L):
                if n - k >= 0:
                    W[k] += g * e[n] * xp[n - k]
        else:
            n_skip += 1
        if not all(math.isfinite(w) for w in W):
            raise RefDiverged(n)
    return np.array(e), np.array(W), n_skip


def n3():
    log("\n=== N3 Normalized update vs independent pure-Python reference ===")
    log("  zero-power rule (engine and reference): update skipped when delta + E == 0")
    n_ok, n_chk = 0, 0
    for seed in (0, 1, 2):
        s = np.random.default_rng(seed).standard_normal(2000)
        s = s * (0.05 / np.sqrt(np.mean(s ** 2)))
        for mu in (0.01, 0.5):
            for dname, delta in (("DELTA", nf.DELTA), ("0.0", 0.0)):
                e_r, W_r, n_skip = ref_nfxlms(s, mu, delta)
                out = nf.simulate_n(s, np.full(len(s), mu, dtype=np.float64), normalize=True, delta=delta)
                ok_e = np.allclose(out["e"], e_r, rtol=1e-10, atol=1e-15)
                ok_W = np.allclose(out["W"], W_r, rtol=1e-10, atol=1e-15)
                n_chk += 1
                n_ok += ok_e and ok_W
                log(f"  seed={seed} mu~={mu:<4} delta={dname:5s} e ok={ok_e} W ok={ok_W} "
                    f"max|de|={np.max(np.abs(out['e'] - e_r)):.2e} max|dW|={np.max(np.abs(out['W'] - W_r)):.2e} "
                    f"ref skipped updates={n_skip}")
    record("N3", n_ok == n_chk, n_chk, f"{n_ok}/{n_chk} cases within rtol=1e-10, atol=1e-15")


# =============================================================================
# N4: level invariance
# =============================================================================
def n4(tuning):
    log("\n=== N4 Level invariance (delta = 0, normalize=True, mu~ = 0.05) ===")
    clips = []
    for c in N4_CLASSES:
        for cls, fold, fn in [t for t in tuning if t[0] == c]:
            x = load_clip(fold, fn)
            d = np.convolve(x, pl.P, mode="full")[:len(x)]
            if np.max(np.abs(d)) <= N4_MAX_D:
                clips.append((cls, fn, x, d))
                break
    log(f"  clips (first per class in study_stats order with max|d| <= {N4_MAX_D}): "
        + ", ".join(f"{c[1]} ({c[0][:6]}, max|d|={np.max(np.abs(c[3])):.3f})" for c in clips))
    n_ok, n_chk = 0, 0
    desc = []
    for cls, fn, x, d in clips:
        x64 = x.astype(np.float64)
        mu_arr = np.full(len(x), N4_MU, dtype=np.float64)
        base = nf.simulate_n(x64, mu_arr, d_all=d, normalize=True, delta=0.0)
        base_D = nf.simulate_n(x64, mu_arr, d_all=d, normalize=True, delta=nf.DELTA)
        for k in (0.1, 10.0):
            r = nf.simulate_n(k * x64, mu_arr, d_all=k * d, normalize=True, delta=0.0)
            okW = np.allclose(r["W"], base["W"], rtol=1e-9)
            oke = np.allclose(r["e"], k * base["e"], rtol=1e-9)
            strictW = np.allclose(r["W"], base["W"], rtol=1e-9, atol=0.0)
            stricte = np.allclose(r["e"], k * base["e"], rtol=1e-9, atol=0.0)
            relW = np.max(np.abs(r["W"] - base["W"])) / np.max(np.abs(base["W"]))
            rele = np.max(np.abs(r["e"] - k * base["e"])) / np.max(np.abs(k * base["e"]))
            n_chk += 1
            n_ok += okW and oke
            log(f"  {fn:22s} k={k:<4} W ok={okW} e ok={oke} (atol=0: W {strictW}, e {stricte}) "
                f"max|dW|/max|W|={relW:.2e} max|de|/max|k e|={rele:.2e}")
            rD = nf.simulate_n(k * x64, mu_arr, d_all=k * d, normalize=True, delta=nf.DELTA)
            desc.append((fn, k, np.max(np.abs(rD["W"] - base_D["W"])) / np.max(np.abs(base_D["W"]))))
    record("N4", n_ok == n_chk, n_chk, f"{n_ok}/{n_chk} (allclose rtol=1e-9, default atol)")
    log("  descriptive, delta = DELTA: max|W_k - W_1| / max|W_1| per case:")
    for fn, k, v in desc:
        log(f"    {fn:22s} k={k:<4} {v:.3e}")


# =============================================================================
# N5: swap invariance
# =============================================================================
def n5():
    log(f"\n=== N5 Swap invariance on CAL_02, normalize=True, mu~ {N5_MU1} -> {N5_MU2} ===")
    _st, x, _b, _s = stream_inputs("CAL_02")
    n = len(x)
    d = np.convolve(x, pl.P, mode="full")[:n]
    c = nf.simulate_n(x, np.full(n, N5_MU1, dtype=np.float64), normalize=True)
    n_ok, n_chk = 0, 0
    for s in N5_SWAPS:
        mu_arr = np.full(n, N5_MU1, dtype=np.float64)
        mu_arr[s:] = N5_MU2
        a = nf.simulate_n(x, mu_arr, normalize=True)
        b1 = nf.simulate_n(x[:s], np.full(s, N5_MU1, dtype=np.float64), d_all=d[:s], normalize=True)
        b2 = nf.simulate_n(x[s:], np.full(n - s, N5_MU2, dtype=np.float64), d_all=d[s:],
                           state=b1["state"], normalize=True)
        e_b = np.concatenate([b1["e"], b2["e"]])
        same_e = np.array_equal(a["e"], e_b)
        same_W = np.array_equal(a["W"], b2["W"])
        prefix = np.array_equal(a["e"][: s + 1], c["e"][: s + 1])
        fd = first_diff(a["e"], c["e"])
        w_nz = bool(np.any(b1["state"]["W"] != 0))
        ok = same_e and same_W and prefix and fd is not None and fd > s and w_nz
        n_chk += 1
        n_ok += ok
        log(f"  s={s}: one-call vs two-call e equal={same_e} ({n} samples), final W equal={same_W}; "
            f"W carried nonzero={w_nz}; e[0..{s}] equal to constant mu~1={prefix}; "
            f"first diff={fd} (s+{None if fd is None else fd - s})")
    record("N5", n_ok == n_chk, n_chk, f"{n_ok}/{n_chk} swap points")


# =============================================================================
# N6: run_all mirror + start-up identity
# =============================================================================
def cal_runs(mu_table, mu_global):
    runs = [("tuned_fixed", "fixed", {"mu": mu_global}),
            ("true_class", "true_class", {"start": 16240})]
    return runs + [(f"fixed_{c}", "fixed", {"mu": mu_table[c]}) for c in CLASSES]


def n6(mu_table, mu_global):
    log("\n=== N6 run_all_n(normalize=False) vs pipeline.run_all, CAL_00 and CAL_01, 7 runs ===")
    n_ok, n_chk = 0, 0
    for name in ("CAL_00", "CAL_01"):
        _st, x, bnd, segc = stream_inputs(name)
        runs = cal_runs(mu_table, mu_global)
        ra = nf.run_all_n(x, runs, None, mu_table, mu_global, boundaries=bnd, seg_classes=segc,
                          normalize=False)
        rb = pl.run_all(x, runs, None, mu_table, mu_global, boundaries=bnd, seg_classes=segc)
        got = {}
        for run in RUN_NAMES:
            a, b = ra[run], rb[run]
            eq = (a["status"] == b["status"] and np.array_equal(a["e"], b["e"])
                  and np.array_equal(a["mu_arr"], b["mu_arr"]) and a["swap_log"] == b["swap_log"]
                  and a["divergence"] == b["divergence"] and np.array_equal(a["d_all"], b["d_all"])
                  and ((a["W"] is None and b["W"] is None) or np.array_equal(a["W"], b["W"])))
            if a["status"] == "diverged":
                got[run] = a["divergence"]["sample"]
            n_chk += 1
            n_ok += eq
            log(f"  {name} {run:22s} {a['status']:9s} "
                f"{'DIV@' + str(a['divergence']['sample']) if a['divergence'] else '':10s} equal={eq}")
        dm = got == N6_P07A[name]
        n_chk += 1
        n_ok += dm
        log(f"  {name} divergence samples vs P07a: {'MATCH' if dm else 'DIFFERENT'} {got}")
    record("N6a", n_ok == n_chk, n_chk, f"{n_ok}/{n_chk} (14 run comparisons + 2 divergence-set checks)")

    log("\n=== N6b Start-up identity, normalize=True, tuned_fixed vs true_class, 10 calibration streams ===")
    log("  (mu_global and the table values are used as mu~ here: mechanics only)")
    n_ok, n_chk = 0, 0
    for name in STREAM_NAMES:
        _st, x, bnd, segc = stream_inputs(name)
        runs = cal_runs(mu_table, mu_global)[:2]
        r = nf.run_all_n(x, runs, None, mu_table, mu_global, boundaries=bnd, seg_classes=segc,
                         normalize=True)
        ea, eb = r["tuned_fixed"]["e"], r["true_class"]["e"]
        m = min(sm.START, len(ea), len(eb))
        eq = bool(np.array_equal(ea[:m], eb[:m]))
        n_chk += 1
        n_ok += eq
        log(f"  {name}: tf {r['tuned_fixed']['status']}, tc {r['true_class']['status']}, "
            f"equal on [0, {m}) = {eq}; first diff = {first_diff(ea, eb)}")
    record("N6b", n_ok == n_chk, n_chk, f"{n_ok}/{n_chk} streams equal on [0, min(16240, len_a, len_b))")


# =============================================================================
# N7: descriptive sweep
# =============================================================================
def n7(mu_global):
    log("\n=== N7 Descriptive stability sweep (not pass/fail; nothing decided) ===")
    rows = []
    configs = [("norm", mu) for mu in N7_MUS] + [("plain", mu_global)]
    data = {name: stream_inputs(name)[1] for name in STREAM_NAMES}
    for mode, mu in configs:
        for name in STREAM_NAMES:
            x = data[name]
            n = len(x)
            d = np.convolve(x, pl.P, mode="full")[:n]
            st, res = outcome(nf.simulate_n, x, np.full(n, mu, dtype=np.float64), d_all=d,
                              normalize=(mode == "norm"))
            rows.append({"engine": mode, "mu": mu, "stream": name, "status":
                         "completed" if st == "ok" else "diverged",
                         "divergence_sample": res.sample if st == "div" else None,
                         "whole_stream_nr_db": sm.nr_db(d, res["e"], sm.START, n) if st == "ok" else None})
    log(f"{'engine':6s} {'mu':>20s} {'div/10':>7s}  divergence samples           "
        f"NR from {sm.START} over completed: mean   min    max  n")
    for mode, mu in configs:
        rr = [r for r in rows if r["engine"] == mode and r["mu"] == mu]
        dv = [f"{r['stream'][-2:]}:{r['divergence_sample']}" for r in rr if r["status"] == "diverged"]
        nr = [r["whole_stream_nr_db"] for r in rr if r["status"] == "completed"]
        nrs = f"{np.mean(nr):6.2f} {min(nr):6.2f} {max(nr):6.2f}" if nr else "     -      -      -"
        comp = ",".join(r["stream"][-2:] for r in rr if r["status"] == "completed")
        log(f"{mode:6s} {mu!r:>20s} {len(dv):>4}/10  {' '.join(dv) or '-':28s} {nrs} {len(nr):>2} CAL_{{{comp}}}")
    # cross-check plain mu_global against P07a tuned_fixed
    with open(P07A_RUNS, "r", encoding="utf-8") as f:
        p7 = {r["stream"]: r for r in csv.DictReader(f) if r["run"] == "tuned_fixed"}
    n_match = 0
    for r in [q for q in rows if q["engine"] == "plain"]:
        q = p7[r["stream"]]
        same = (q["status"] == r["status"]
                and (q["divergence_sample"] or None) == (None if r["divergence_sample"] is None
                                                         else str(r["divergence_sample"]))
                and (r["whole_stream_nr_db"] is None
                     or float(q["whole_stream_nr_db"]) == r["whole_stream_nr_db"]))
        n_match += same
    log(f"  plain mu_global vs P07a tuned_fixed (status, sample, NR exact): {n_match}/10 streams match")
    with open(os.path.join(OUT_DIR, "n7_sweep.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})


# =============================================================================
# TIMING
# =============================================================================
def timing(mu_global):
    log("\n=== Timing on CAL_02 (desktop CPU, single process, median of 3 full-stream calls) ===")
    _st, x, _b, _s = stream_inputs("CAL_02")
    n = len(x)
    d = np.convolve(x, pl.P, mode="full")[:n]
    cases = [("pipeline.simulate", lambda: pl.simulate(x, np.full(n, mu_global), d_all=d), mu_global),
             ("simulate_n plain", lambda: nf.simulate_n(x, np.full(n, mu_global), d_all=d,
                                                        normalize=False), mu_global),
             ("simulate_n normalized", lambda: nf.simulate_n(x, np.full(n, TIMING_MU_NORM), d_all=d,
                                                             normalize=True), TIMING_MU_NORM)]
    med = {}
    for label, fn, mu in cases:
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            out = fn()
            ts.append(time.perf_counter() - t0)
            assert len(out["e"]) == n
        med[label] = float(np.median(ts))
        log(f"  {label:22s} mu={mu!r:22s} {n} samples, median {med[label]:.2f} s -> "
            f"{n / med[label]:,.0f} samples/s (runs {', '.join(f'{t:.2f}' for t in ts)} s)")
    log(f"  ratio normalized / pipeline.simulate time = {med['simulate_n normalized'] / med['pipeline.simulate']:.3f}; "
        f"plain / pipeline = {med['simulate_n plain'] / med['pipeline.simulate']:.3f}")


# =============================================================================
# MAIN
# =============================================================================
def main():
    if os.path.exists(OUT_DIR):
        print(f"STOP: {OUT_DIR} already exists (new folder expected)")
        sys.exit(1)
    os.makedirs(OUT_DIR)
    t_start = time.perf_counter()
    log(f"P08 test_nfxlms.py started {datetime.datetime.now().isoformat(timespec='seconds')}")
    log(f"python {sys.executable}  numpy {np.__version__}")
    hb = protected_hashes()
    with open(os.path.join(OUT_DIR, "hashes_before.json"), "w", encoding="utf-8") as f:
        json.dump(hb, f, indent=2)
    log(f"hashes recorded: {len(hb)} files")

    mu_table, mu_global = load_mus()
    log("mu (from optimal_params.json / global_mu.json): "
        + ", ".join(f"{c}={mu_table[c]!r}" for c in CLASSES) + f", mu_global={mu_global!r}")
    log(f"nfxlms constants: DELTA={nf.DELTA!r} MU_TILDE_LOW={nf.MU_TILDE_LOW!r} "
        f"MU_TILDE_HIGH={nf.MU_TILDE_HIGH!r}")
    log(f"identity checks: nf.FxLMSDiverged is pl.FxLMSDiverged = {nf.FxLMSDiverged is pl.FxLMSDiverged}; "
        f"P/S/S_hat are pipeline's = {nf.P is pl.P and nf.S is pl.S and nf.S_hat is pl.S_hat}")
    for fn in (nf.simulate_n, nf.run_file_n, nf.run_all_n):
        log(f"  {fn.__name__}{inspect.signature(fn)}")
    tuning = load_tuning()
    log(f"tuning files: {len(tuning)}")

    n1_n2(tuning, mu_table, mu_global)
    n3()
    n4(tuning)
    n5()
    n6(mu_table, mu_global)
    n7(mu_global)
    timing(mu_global)

    log("\n=== Protection check ===")
    ha = protected_hashes()
    changed = [k for k in hb if k in ha and hb[k] != ha[k]]
    missing = [k for k in hb if k not in ha]
    added = [k for k in ha if k not in hb]
    ok = not changed and not missing and not added
    lines = [f"files before: {len(hb)}  after: {len(ha)}",
             f"changed: {len(changed)} {changed}", f"missing: {len(missing)} {missing}",
             f"added: {len(added)} {added}",
             f"{'PASS' if ok else 'FAIL'}: {sum(1 for k in hb if ha.get(k) == hb[k])}/{len(hb)} hashes match"]
    for s in lines:
        log(s)
    with open(os.path.join(OUT_DIR, "hash_check.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    log(f"\nclassifier_runtime imported: {'classifier_runtime' in sys.modules}")
    log("\n=== Summary ===")
    for t, okk, nc, det in _RESULTS:
        log(f"  {t:4s} {'PASS' if okk else 'FAIL'}  ({nc} checked)")
    n_pass = sum(1 for r in _RESULTS if r[1])
    log(f"  {n_pass}/{len(_RESULTS)} test groups pass; hash check {'PASS' if ok else 'FAIL'}")
    log(f"run time: {time.perf_counter() - t_start:.1f} s (wall clock)")
    write_report()
    if n_pass != len(_RESULTS) or not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
