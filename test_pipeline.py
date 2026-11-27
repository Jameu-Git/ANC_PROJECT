"""
test_pipeline.py
----------------
P04 tests for pipeline.py (V10 Section 15.11). Writes only to
results/pipeline/p04_tests/ (test_report.txt, timing.json).

Uses the 50 mu-tuning files (global_mu.json["train_files"]) only. Does not load
anything from streams/ (streams/manifest.json is only hashed in T8).
Exactness tests use np.array_equal (no tolerances).
"""

import csv
import hashlib
import json
import os
import platform
import re
import sys
import time

os.environ.setdefault("MPLBACKEND", "Agg")

import librosa
import numpy as np
from threadpoolctl import threadpool_limits

from baseline_fxlms import run_fxlms
from classifier_runtime import FrozenClassifier
import pipeline as pl

OUT_DIR = os.path.join("results", "pipeline", "p04_tests")
META_CSV = os.path.join("data", "UrbanSound8K", "metadata", "UrbanSound8K.csv")
AUDIO_DIR = os.path.join("data", "UrbanSound8K", "audio")
HASHES_BEFORE = os.path.join(OUT_DIR, "hashes_before.json")

LOG = []
RESULTS = []  # (test, passed, summary)


def log(msg=""):
    print(msg, flush=True)
    LOG.append(str(msg))


def record(test, passed, summary):
    RESULTS.append((test, bool(passed), summary))
    log(f"[{'PASS' if passed else 'FAIL'}] {test}: {summary}")


def first_diff(a, b):
    """First index where a and b differ over their common length (None if none)."""
    m = min(len(a), len(b))
    idx = np.flatnonzero(a[:m] != b[:m])
    return int(idx[0]) if idx.size else None


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_folds():
    folds = {}
    with open(META_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            folds[row["slice_file_name"]] = int(row["fold"])
    return folds


def clip_path(fname, folds):
    return os.path.join(AUDIO_DIR, f"fold{folds[fname]}", fname)


def load_clip(path):
    x, _ = librosa.load(path, sr=16000, duration=2.0)
    return x


# =============================================================================
# TESTS
# =============================================================================
def t1_exact(train_files, folds, mu_table, mu_global):
    log("\n=== T1 Exact reproduction vs run_fxlms ===")
    cases, ok, fails = 0, 0, []
    for cls in mu_table:
        for fname in train_files[cls][:2]:
            path = clip_path(fname, folds)
            x = load_clip(path)
            for label, mu in (("table", mu_table[cls]), ("0.0059", 0.0059)):
                cases += 1
                ref = run_fxlms(path, mu=mu, show_plots=False)
                out = pl.simulate(x, np.full(len(x), mu, dtype=np.float64))
                eq = (np.array_equal(ref["error"], out["e"])
                      and np.array_equal(ref["weights"], out["W"])
                      and np.array_equal(ref["primary"], out["d_all"]))
                log(f"  {cls:16s} {fname:22s} mu={label:6s} ({mu:.6g}) len={len(x)} "
                    f"x.dtype={x.dtype} equal={eq}")
                if eq:
                    ok += 1
                else:
                    fails.append((fname, label))
    record("T1", cases == 20 and ok == cases,
           f"{ok}/{cases} cases array_equal on e, W, d_all; failures={fails}")


def t1b_divergence(folds, mu_global):
    log("\n=== T1b Divergence reproduction (36263-9-0-13.wav at mu_global) ===")
    fname = "36263-9-0-13.wav"
    path = clip_path(fname, folds)
    msg = None
    try:
        run_fxlms(path, mu=mu_global, show_plots=False)
    except RuntimeError as err:
        msg = str(err)
    log(f"  run_fxlms RuntimeError message: {msg!r}")

    x = load_clip(path)
    exc = None
    try:
        pl.simulate(x, np.full(len(x), mu_global, dtype=np.float64))
    except pl.FxLMSDiverged as err:
        exc = err
    if exc is None or msg is None:
        record("T1b", False, f"run_fxlms raised={msg is not None}, simulate raised={exc is not None}")
        return
    log(f"  FxLMSDiverged: sample={exc.sample} abs_e={exc.abs_e!r} reason={exc.reason} "
        f"len(e_partial)={len(exc.e_partial)} message={str(exc)!r}")
    m = re.search(r"sample (\d+).*\|e\| = (-?[0-9.]+|nan|inf|-inf)", msg)
    ref_sample, ref_e = int(m.group(1)), float(m.group(2))
    passed = (exc.sample == 184 and ref_sample == 184
              and f"{exc.abs_e:.2f}" == f"{abs(ref_e):.2f}" == "10.35"
              and len(exc.e_partial) == 185 and str(exc) == msg)
    record("T1b", passed,
           f"run_fxlms sample={ref_sample} |e|={abs(ref_e):.2f}; simulate sample={exc.sample} "
           f"|e|={exc.abs_e:.2f}; messages identical={str(exc) == msg}; e_partial len={len(exc.e_partial)}")


def t2_state(x, mu_global, mu_table):
    log("\n=== T2 State continuity (weights untouched by a swap) ===")
    s = 16240
    mu1, mu2 = mu_global, mu_table["jackhammer"]
    n = len(x)
    d = np.convolve(x, pl.P, mode="full")[:n]

    mu_arr = np.full(n, mu1, dtype=np.float64)
    mu_arr[s:] = mu2
    a = pl.simulate(x, mu_arr)

    b1 = pl.simulate(x[:s], np.full(s, mu1, dtype=np.float64), d_all=d[:s])
    b2 = pl.simulate(x[s:], np.full(n - s, mu2, dtype=np.float64), d_all=d[s:], state=b1["state"])
    e_b = np.concatenate([b1["e"], b2["e"]])

    c = pl.simulate(x, np.full(n, mu1, dtype=np.float64))
    fd = first_diff(a["e"], c["e"])

    same_e = np.array_equal(a["e"], e_b)
    same_W = np.array_equal(a["W"], b2["W"])
    prefix = np.array_equal(a["e"][: s + 1], c["e"][: s + 1])
    w_nonzero = bool(np.any(b1["state"]["W"] != 0))
    log(f"  n={n}, s={s}, mu1={mu1!r}, mu2={mu2!r}")
    log(f"  one-call vs two-call: e equal={same_e} ({n} samples), final W equal={same_W}")
    log(f"  W carried into 2nd call nonzero={w_nonzero} (no reset)")
    log(f"  vs constant mu1: e equal at 0..{s}={prefix}; first differing index={fd}")
    record("T2", same_e and same_W and prefix and fd is not None and fd > s and w_nonzero,
           f"e/W one-call==two-call; prefix 0..{s} equal; first diff vs const mu1 = {fd}")


def scripted_classes():
    seq = (["air_conditioner"] * 3 + ["jackhammer"] * 2 + ["air_conditioner"]
           + ["jackhammer"] * 3 + ["siren"] + ["jackhammer"] * 20 + ["air_conditioner"])
    assert len(seq) == 31
    return seq


def scripted_preds(n, hop):
    seq = scripted_classes()
    preds = []
    j = 0
    while pl.WINDOW + hop * j <= n and j < len(seq):
        preds.append({"t": pl.WINDOW + hop * j, "pred": seq[j], "probs": {}})
        j += 1
    return preds


def expected_mu(n, mu_start, changes, mu_table):
    arr = np.full(n, mu_start, dtype=np.float64)
    for idx, cls in changes:
        arr[idx:] = mu_table[cls]
    return arr


def t3_scheduling(mu_table, mu_global, x4):
    log("\n=== T3 Scheduling with scripted predictions ===")
    n = 64000
    preds = scripted_preds(n, 1600)
    log(f"  scripted windows: {len(preds)} (t = {preds[0]['t']}..{preds[-1]['t']})")
    checks = []

    def check(name, mu_arr, log_, exp_changes, exp_unapplied=()):
        exp = expected_mu(n, mu_global, exp_changes, mu_table)
        applied = [(w["applied"], w["new_class"]) for w in log_ if w["applied_in_signal"]]
        unapplied = [(w["applied"], w["new_class"]) for w in log_ if not w["applied_in_signal"]]
        ok = (np.array_equal(mu_arr, exp) and mu_arr.dtype == np.float64 and len(mu_arr) == n
              and applied == list(exp_changes) and unapplied == list(exp_unapplied))
        log(f"  {name:24s} applied={applied} not_applied={unapplied} mu_arr equal={np.array_equal(mu_arr, exp)} -> {ok}")
        checks.append(ok)
        return log_

    all_logs = []
    mu3, log3 = pl.schedule_periodic(n, preds, mu_table, mu_global, 3)
    all_logs += check("periodic k=3", mu3, log3,
                      [(19440, "air_conditioner"), (29040, "jackhammer")])
    mu1, log1 = pl.schedule_periodic(n, preds, mu_table, mu_global, 1)
    all_logs += check("periodic k=1", mu1, log1,
                      [(16240, "air_conditioner"), (21040, "jackhammer"), (24240, "air_conditioner"),
                       (25840, "jackhammer"), (30640, "siren"), (32240, "jackhammer")],
                      [(64240, "air_conditioner")])
    muo, logo = pl.schedule_one_shot(n, preds, mu_table, mu_global)
    all_logs += check("one_shot", muo, logo, [(16240, "air_conditioner")])
    mut, logt = pl.schedule_true_class(n, [32000], ["air_conditioner", "street_music"],
                                       mu_table, mu_global)
    check("true_class", mut, logt, [(16240, "air_conditioner"), (32000, "street_music")])

    preds_h = scripted_preds(n, 3200)
    muh, logh = pl.schedule_periodic(n, preds_h, mu_table, mu_global, 3)
    first_h = [w["applied"] for w in logh if w["applied_in_signal"]][:1]
    ok_h = first_h == [22640]
    log(f"  periodic k=3 hop 3200: windows={len(preds_h)}, first applied swap={first_h} -> {ok_h}")
    checks.append(ok_h)
    all_logs += logh

    gaps = [w["applied"] - w["t"] for w in all_logs]
    ok_gap = len(gaps) > 0 and all(g == pl.DELAY for g in gaps)
    log(f"  applied - t == 240 for {sum(g == 240 for g in gaps)}/{len(gaps)} logged swaps "
        f"(periodic k=3, k=1, one_shot, hop 3200)")
    checks.append(ok_gap)

    # mu actually used: k=3 schedule vs constant mu_global on the real 4 s array
    assert len(x4) == n
    try:
        r3 = pl.simulate(x4, mu3)
        e3, st3 = r3["e"], "completed"
    except pl.FxLMSDiverged as exc:
        e3, st3 = exc.e_partial, f"diverged at {exc.sample}"
    rc = pl.simulate(x4, np.full(n, mu_global, dtype=np.float64))
    fd = first_diff(e3, rc["e"])
    prefix = len(e3) > 19440 and np.array_equal(e3[:19441], rc["e"][:19441])
    ok_used = prefix and fd is not None and fd > 19440
    log(f"  mu actually used: k=3 run {st3}; e equal at 0..19440={prefix}; first differing index={fd}")
    checks.append(ok_used)

    record("T3", all(checks), f"{sum(checks)}/{len(checks)} checks; first diff (k=3 vs const) = {fd}")


def run_t4(clf, x4, mu_table, mu_global):
    preds, timings = pl.compute_predictions(x4, clf)
    res = pl.run_all(x4, pl.default_runs(), preds, mu_table, mu_global,
                     boundaries=[32000], seg_classes=["air_conditioner", "air_conditioner"])
    return preds, timings, res


def t4_startup(clf, x4, mu_table, mu_global):
    log("\n=== T4 Start-up identity with FrozenClassifier ===")
    preds, timings, res = run_t4(clf, x4, mu_table, mu_global)
    log(f"  windows classified: {len(preds)} (t = {preds[0]['t']}..{preds[-1]['t']}, hop {pl.HOP})")
    log("  predicted sequence: " + " ".join(p["pred"] for p in preds))
    ref = res["tuned_fixed"]["e"]
    names = ["tuned_fixed", "one_shot", "periodic", "true_class", "periodic_unsmoothed"]
    oks = []
    for nm in names:
        r = res[nm]
        e = r["e"]
        ok = len(e) > 16240 and np.array_equal(e[:16241], ref[:16241])
        oks.append(ok)
        applied = [(w["applied"], w["new_class"]) for w in r["swap_log"] if w["applied_in_signal"]]
        log(f"  {nm:20s} status={r['status']:9s} e[0..16240] identical={ok} "
            f"first diff vs tuned_fixed={first_diff(e, ref)} swaps={applied}")
    fd59 = first_diff(res["fixed_0.0059"]["e"], ref)
    log(f"  fixed_0.0059 status={res['fixed_0.0059']['status']} first index differing from tuned_fixed={fd59}")
    statuses = {k: v["status"] for k, v in res.items()}
    record("T4", all(oks), f"{sum(oks)}/{len(oks)} runs identical at 0..16240; "
           f"fixed_0.0059 first diff={fd59}; statuses={statuses}")
    return preds, timings, res


def t5_divergence(x_ac1, mu_table, mu_global):
    log("\n=== T5 Divergence handling ===")
    runs = [("huge", "fixed", {"mu": 5.0}), ("tuned_fixed", "fixed", {"mu": mu_global})]
    res = pl.run_all(x_ac1, runs, [], mu_table, mu_global)
    h, t = res["huge"], res["tuned_fixed"]
    rec = h["divergence"]
    keys = ["sample", "time_s", "abs_e", "reason", "mu_in_use", "last_swap_applied",
            "time_since_last_swap_s", "active_class"]
    complete = rec is not None and all(k in rec for k in keys)
    log(f"  huge: status={h['status']} record={rec} len(e)={len(h['e'])}")
    log(f"  tuned_fixed: status={t['status']} len(e)={len(t['e'])}")
    ok1 = (h["status"] == "diverged" and complete and rec["mu_in_use"] == 5.0
           and rec["reason"] in ("error_bound", "nonfinite_error", "nonfinite_weights")
           and len(h["e"]) == rec["sample"] + 1 and t["status"] == "completed"
           and len(t["e"]) == len(x_ac1))

    # with boundaries: true_class and segment_index in the record
    res_b = pl.run_all(x_ac1, runs[:1], [], mu_table, mu_global,
                       boundaries=[16000], seg_classes=["air_conditioner", "siren"])
    rb = res_b["huge"]["divergence"]
    ok_b = rb is not None and "true_class" in rb and "segment_index" in rb
    log(f"  huge with boundaries: segment_index={rb.get('segment_index')} true_class={rb.get('true_class')} -> {ok_b}")

    x2d = np.stack([x_ac1, x_ac1])
    raised = None
    try:
        pl.run_all(x2d, runs, [], mu_table, mu_global)
    except pl.FxLMSDiverged as exc:
        raised = f"FxLMSDiverged (wrong): {exc}"
    except Exception as exc:  # expected: any non-divergence exception propagates
        raised = f"{type(exc).__name__}: {exc}"
    ok2 = raised is not None and not raised.startswith("FxLMSDiverged")
    log(f"  2-D x (shape {x2d.shape}): run_all raised {raised!r} -> {ok2}")
    record("T5", ok1 and ok_b and ok2,
           f"huge diverged at sample {rec['sample'] if rec else None} ({rec['reason'] if rec else None}), "
           f"tuned_fixed completed; 2-D x raised={ok2}")


def t6_determinism(clf, x4, mu_table, mu_global, first):
    log("\n=== T6 Determinism (repeat T4 with fresh predictions) ===")
    p1, _, r1 = first
    p2, _, r2 = run_t4(clf, x4, mu_table, mu_global)
    same_preds = (len(p1) == len(p2) and all(
        a["t"] == b["t"] and a["pred"] == b["pred"] and a["probs"] == b["probs"]
        for a, b in zip(p1, p2)))
    n_runs, n_same = 0, 0
    for nm in r1:
        n_runs += 1
        a, b = r1[nm], r2[nm]
        same = (a["status"] == b["status"] and a["swap_log"] == b["swap_log"]
                and np.array_equal(a["e"], b["e"]) and np.array_equal(a["mu_arr"], b["mu_arr"]))
        n_same += same
        log(f"  {nm:20s} identical={same}")
    log(f"  predictions identical (t, class, probabilities): {same_preds} ({len(p1)} windows)")
    record("T6", same_preds and n_runs == 6 and n_same == n_runs,
           f"{len(p1)} predictions identical={same_preds}; {n_same}/{n_runs} runs identical")


def t7_timing(clf, x4, mu_global):
    log("\n=== T7 Timing (informational; not part of PASS logic) ===")
    starts = list(range(0, len(x4) - pl.WINDOW + 1, 160))
    with threadpool_limits(1):
        for s in starts[:5]:  # warm-up, excluded
            clf.predict_proba(x4[s:s + pl.WINDOW])
        times = []
        for s in starts:
            w = x4[s:s + pl.WINDOW]
            t0 = time.perf_counter()
            clf.predict_proba(w)
            times.append(time.perf_counter() - t0)
    ms = np.array(times) * 1000.0
    over = int(np.sum(ms > 15.0))

    sim_times = []
    mu_arr = np.full(len(x4), mu_global, dtype=np.float64)
    for _ in range(3):
        t0 = time.perf_counter()
        pl.simulate(x4, mu_arr)
        sim_times.append(time.perf_counter() - t0)
    sim_med = float(np.median(sim_times))

    out = {
        "note": "Desktop CPU, single window per call, threadpool_limits(1), FrozenClassifier.predict_proba "
                "(feature extraction + inference). 5 warm-up calls excluded. Not embedded figures.",
        "cpu": platform.processor(),
        "python": sys.version.split()[0],
        "predict_proba_calls": int(len(ms)),
        "median_ms": float(np.median(ms)),
        "p95_ms": float(np.percentile(ms, 95)),
        "p99_ms": float(np.percentile(ms, 99)),
        "max_ms": float(np.max(ms)),
        "calls_over_15ms": over,
        "share_over_15ms": over / len(ms),
        "simulate_samples": int(len(x4)),
        "simulate_repeats": 3,
        "simulate_median_s": sim_med,
        "simulate_samples_per_s": len(x4) / sim_med,
    }
    with open(os.path.join(OUT_DIR, "timing.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    for k, v in out.items():
        log(f"  {k}: {v}")


def t8_hashes():
    log("\n=== T8 Re-hash protected files ===")
    with open(HASHES_BEFORE, "r", encoding="utf-8") as f:
        before = json.load(f)
    changed = [p for p, h in before.items() if sha256(p) != h]
    record("T8", len(before) > 0 and not changed,
           f"{len(before) - len(changed)}/{len(before)} files unchanged; changed={changed}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    if not os.path.exists(HASHES_BEFORE):
        raise FileNotFoundError(f"{HASHES_BEFORE} missing (step 0e)")

    with open(pl.GLOBAL_MU_PATH, "r", encoding="utf-8") as f:
        gm = json.load(f)
    train_files = gm["train_files"]
    mu_global = pl.load_mu_global()
    clf = FrozenClassifier()
    mu_table = pl.load_mu_table(clf)

    # independent cross-check of the table against the JSON file
    with open(os.path.join("results", "optuna", "optimal_params.json"), "r", encoding="utf-8") as f:
        raw = json.load(f)
    assert all(mu_table[c] == float(raw[c]["optimal_mu"]) for c in mu_table)
    assert list(mu_table) == clf.class_order
    log(f"mu_global = {mu_global!r}")
    for c, m in mu_table.items():
        log(f"mu_table[{c}] = {m!r}")
    log(f"train files: {sum(len(v) for v in train_files.values())}")

    folds = load_folds()
    ac = train_files["air_conditioner"]
    x_ac1 = load_clip(clip_path(ac[0], folds))
    x_ac2 = load_clip(clip_path(ac[1], folds))
    log(f"AC clips: {ac[0]} (len {len(x_ac1)}), {ac[1]} (len {len(x_ac2)}), dtype {x_ac1.dtype}")
    if len(x_ac1) != 32000 or len(x_ac2) != 32000:
        raise RuntimeError("STOP: an air_conditioner clip is shorter than 2.0 s")
    x4 = np.concatenate([x_ac1, x_ac2])

    t1_exact(train_files, folds, mu_table, mu_global)
    t1b_divergence(folds, mu_global)
    t2_state(x_ac1, mu_global, mu_table)
    t3_scheduling(mu_table, mu_global, x4)
    first = t4_startup(clf, x4, mu_table, mu_global)
    t5_divergence(x_ac1, mu_table, mu_global)
    t6_determinism(clf, x4, mu_table, mu_global, first)
    t7_timing(clf, x4, mu_global)
    t8_hashes()

    log("\n=== SUMMARY ===")
    for test, passed, summary in RESULTS:
        log(f"{test}: {'PASS' if passed else 'FAIL'}")
    n_pass = sum(p for _, p, _ in RESULTS)
    log(f"{n_pass}/{len(RESULTS)} tests passed (T7 timing is informational)")

    with open(os.path.join(OUT_DIR, "test_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")
    return 0 if n_pass == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
