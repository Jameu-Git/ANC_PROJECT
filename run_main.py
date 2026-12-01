"""
run_main.py
-----------
P11: main runs and supporting experiments on the 19 held-out test streams
(streams/, folds 9-10). This is the one run on the test streams: every
setting below was fixed before it (CLAUDE.md "Since V10", P11 run set; V10
Section 15.11 decisions 6-10) and is not changed after seeing any output.

Engines
- normalized runs: nfxlms.run_all_n(..., normalize=True, delta=nfxlms.DELTA),
  mu~ from results/optuna_nfxlms/ (never from FrozenClassifier.mu_for);
- plain-engine references: pipeline.run_all, plain table through
  pipeline.load_mu_table(FrozenClassifier) and plain mu_global through
  pipeline.load_mu_global().
Schedules come only from pipeline (default_runs + _build_schedule inside the
run_all functions). Metrics only via stream_metrics. Classifier only through
FrozenClassifier via pipeline.compute_predictions inside threadpool_limits(1);
predictions are computed once per stream and hop (main process, sequential,
so the per-call timing is not affected by the FxLMS worker processes) and
shared by every run at that hop.

Only pipeline.FxLMSDiverged is caught (inside run_all / run_all_n); any other
exception stops the script.

Run: D:\\Anaconda3\\envs\\anc_env\\python.exe run_main.py
Outputs: results/pipeline/p11_main/ (refuses to run if the folder exists).
"""

import csv
import datetime
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

import nfxlms
import pipeline
import stream_metrics as sm
from stream_utils import load_stream

# =============================================================================
# FIXED CONFIGURATION (before any test-stream run)
# =============================================================================
OUT_DIR = os.path.join("results", "pipeline", "p11_main")
MANIFEST_PATH = os.path.join("streams", "manifest.json")
MU_N_PATH = os.path.join("results", "optuna_nfxlms", "optimal_params_n.json")
MU_N_GLOBAL_PATH = os.path.join("results", "optuna_nfxlms", "global_mu_n.json")
MU_P_PATH = os.path.join("results", "optuna", "optimal_params.json")
THRESHOLD_PATH = os.path.join("results", "pipeline", "p10_calibration_n", "frozen_threshold.json")

HASH_DIRS = ["streams", "streams_calib", os.path.join("models", "final"),
             os.path.join("results", "optuna"), os.path.join("results", "optuna_global"),
             os.path.join("results", "optuna_nfxlms"),
             os.path.join("results", "pipeline", "p10_calibration_n")]
HASH_FILES = ["pipeline.py", "nfxlms.py", "stream_metrics.py", "stream_utils.py",
              "classifier_runtime.py"]

CLASSES = ["air_conditioner", "engine_idling", "jackhammer", "siren", "street_music"]
EXPECTED_MU_N = {
    "air_conditioner": 0.16598161435678999,
    "engine_idling": 0.17822060104691761,
    "jackhammer": 0.19542367311863307,
    "siren": 0.18458564742235703,
    "street_music": 0.18029132161525183,
}
EXPECTED_MU_N_GLOBAL = 0.1788101219120661
EXPECTED_MU_P = {                                   # V10 Section 16.5
    "air_conditioner": 0.03402584646976291,
    "engine_idling": 0.014035680695928343,
    "jackhammer": 0.06245446210070417,
    "siren": 0.02751804496272084,
    "street_music": 0.0032197691575725365,
}
EXPECTED_MU_P_GLOBAL = 0.016242004498666092
EXPECTED_THRESHOLD_RETURN = ["threshold", 15]

N_STREAMS, N_BOUNDARIES, N_SEGMENTS = 19, 54, 73

# hops in samples (100 ms main = pipeline.HOP; 50 / 200 ms supporting)
HOPS = {100: pipeline.HOP, 50: 800, 200: 3200}
DELAY_0, DELAY_100 = 0, 1600                       # 0 ms and 100 ms at 16 kHz
FLOOR = sm.NR_WIN                                   # 1600-sample minimum time

MAIN_N = ["tuned_fixed", "one_shot", "periodic", "true_class", "periodic_unsmoothed"]
SUPPORT_N = ["periodic_delay0", "periodic_delay100", "periodic_hop50", "periodic_hop200"]
PLAIN = ["fixed_0.0059", "plain_tuned_fixed", "plain_periodic"]
ALL_RUNS = MAIN_N + SUPPORT_N + PLAIN
TABLE_RUNS = ["tuned_fixed", "one_shot", "periodic", "true_class"]
IDENT_N = ["tuned_fixed", "one_shot", "periodic", "true_class", "periodic_unsmoothed",
           "periodic_hop50", "periodic_hop200"]
IDENT_P = ["plain_tuned_fixed", "plain_periodic"]
SUPPORT_PAIRS = [("periodic", "one_shot"), ("true_class", "tuned_fixed"),
                 ("periodic_unsmoothed", "tuned_fixed"),
                 ("periodic_delay0", "tuned_fixed"), ("periodic_delay100", "tuned_fixed"),
                 ("periodic_hop50", "tuned_fixed"), ("periodic_hop200", "tuned_fixed"),
                 ("periodic", "fixed_0.0059"), ("plain_periodic", "plain_tuned_fixed")]

_LOG = []
_OUT = [OUT_DIR]


def log(*args):
    s = " ".join(str(a) for a in args)
    print(s, flush=True)
    _LOG.append(s)


def write_report():
    with open(os.path.join(_OUT[0], "report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(_LOG) + "\n")


class Stop(Exception):
    pass


def stop(msg):
    log(f"STOP: {msg}")
    raise Stop(msg)


def fmt(v, nd=2, sign=False):
    if v is None:
        return "-"
    if isinstance(v, float) and not math.isfinite(v):
        return str(v)
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def csv_write(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})


# =============================================================================
# HASHES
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


def git_head():
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()


# =============================================================================
# RUN SPECS (from pipeline.default_runs only)
# =============================================================================
def build_groups(mu_n_global, mu_p_global):
    """One group = one run_all / run_all_n call (same preds, delay, engine)."""
    dn = {r[0]: r for r in pipeline.default_runs(mu_n_global)}
    dp = {r[0]: r for r in pipeline.default_runs(mu_p_global)}
    main = [dn[k] for k in MAIN_N]
    per = dn["periodic"]

    def renamed(new, spec):
        return (new, spec[1], dict(spec[2]))

    groups = [
        {"group": "main_n", "engine": "nfxlms", "hop_ms": 100, "delay": pipeline.DELAY,
         "runs": [renamed(r[0], r) for r in main]},
        {"group": "delay0_n", "engine": "nfxlms", "hop_ms": 100, "delay": DELAY_0,
         "runs": [renamed("periodic_delay0", per)]},
        {"group": "delay100_n", "engine": "nfxlms", "hop_ms": 100, "delay": DELAY_100,
         "runs": [renamed("periodic_delay100", per)]},
        {"group": "hop50_n", "engine": "nfxlms", "hop_ms": 50, "delay": pipeline.DELAY,
         "runs": [renamed("periodic_hop50", per)]},
        {"group": "hop200_n", "engine": "nfxlms", "hop_ms": 200, "delay": pipeline.DELAY,
         "runs": [renamed("periodic_hop200", per)]},
        {"group": "plain", "engine": "plain", "hop_ms": 100, "delay": pipeline.DELAY,
         "runs": [renamed("fixed_0.0059", dp["fixed_0.0059"]),
                  renamed("plain_tuned_fixed", dp["tuned_fixed"]),
                  renamed("plain_periodic", dp["periodic"])]},
    ]
    names = [r[0] for g in groups for r in g["runs"]]
    assert sorted(names) == sorted(ALL_RUNS), names
    spec = {r[0]: (g, r) for g in groups for r in g["runs"]}
    # spec checks (values as the P11 run set states them)
    assert spec["tuned_fixed"][1][1:] == ("fixed", {"mu": mu_n_global})
    assert spec["one_shot"][1][1:] == ("one_shot", {})
    assert spec["true_class"][1][1:] == ("true_class", {})          # start = WINDOW + DELAY
    assert spec["periodic_unsmoothed"][1][1:] == ("periodic", {"k": 1})
    for nm in ["periodic"] + SUPPORT_N + ["plain_periodic"]:
        assert spec[nm][1][1:] == ("periodic", {"k": pipeline.K_SMOOTH}), nm
    assert spec["fixed_0.0059"][1][1:] == ("fixed", {"mu": 0.0059})
    assert spec["plain_tuned_fixed"][1][1:] == ("fixed", {"mu": mu_p_global})
    return groups


# =============================================================================
# WORKER (top level, for Windows spawn)
# =============================================================================
def last_mu_change(mu_arr, s):
    """Last i in [1, s] with mu_arr[i] != mu_arr[i-1]; None if none."""
    if s <= 0:
        return None
    ch = np.flatnonzero(mu_arr[1:s + 1] != mu_arr[:s])
    return None if len(ch) == 0 else int(ch[-1] + 1)


def group_worker(task):
    t0 = time.perf_counter()
    st, grp, preds = task["stream"], task["group"], task["preds"]
    mu_table, mu_global = task["mu_table"], task["mu_global"]
    x = st["x"]
    n = len(x)
    boundaries = list(st["boundaries"])
    seg_classes = list(st["seg_classes"])
    seg_starts = [0] + boundaries
    delay = grp["delay"]
    runs = [(r[0], r[1], dict(r[2])) for r in grp["runs"]]

    if grp["engine"] == "nfxlms":
        res = nfxlms.run_all_n(x, runs, preds, mu_table, mu_global, boundaries=boundaries,
                               seg_classes=seg_classes, delay=delay, normalize=True,
                               delta=nfxlms.DELTA)
    elif grp["engine"] == "plain":
        res = pipeline.run_all(x, runs, preds, mu_table, mu_global, boundaries=boundaries,
                               seg_classes=seg_classes, delay=delay)
    else:
        raise ValueError(f"unknown engine {grp['engine']!r}")

    seg_idx = np.searchsorted(np.asarray(boundaries), np.arange(n), side="right")
    mu_true = np.array([mu_table[c] for c in seg_classes], dtype=np.float64)[seg_idx]

    out, d_sha = {}, None
    for name, kind, params in runs:
        r = res[name]
        e, d, mu_arr = r["e"], r["d_all"], r["mu_arr"]
        sha = hashlib.sha256(np.ascontiguousarray(d).tobytes()).hexdigest()
        assert d_sha is None or sha == d_sha
        d_sha = sha
        assert mu_arr.dtype == np.float64 and len(mu_arr) == n
        swaps_in = [w for w in r["swap_log"] if w["applied_in_signal"]]
        n_true = int(np.count_nonzero(mu_arr[sm.START:] == mu_true[sm.START:]))
        rec = {
            "engine": grp["engine"], "group": grp["group"], "kind": kind, "params": params,
            "hop_ms": grp["hop_ms"], "delay": delay, "status": r["status"], "n": n,
            "n_done": len(e), "mu_start": float(mu_arr[0]),
            "n_mu_changes": int(np.count_nonzero(mu_arr[1:] != mu_arr[:-1])),
            "n_swaps_in_signal": len(swaps_in), "swap_log": r["swap_log"],
            "n_true_mu_after_start": n_true, "n_after_start": n - sm.START,
            "share_true_mu_after_start": n_true / (n - sm.START),
            "divergence": None, "eval": None, "whole_stream_nr_db": None,
            "e_prefix": np.array(e[:min(sm.START, len(e))], dtype=np.float64, copy=True),
        }
        if r["status"] == "completed":
            assert len(e) == n
            rec["eval"] = sm.evaluate_run(d, e, boundaries, n, seg_classes)
            rec["whole_stream_nr_db"] = sm.nr_db(d, e, sm.START, n)
        else:
            assert r["status"] == "diverged"
            dv = r["divergence"]
            s = dv["sample"]
            assert len(e) == s + 1
            seg = int(np.searchsorted(boundaries, s, side="right"))
            assert seg == dv["segment_index"]
            lc = last_mu_change(mu_arr, s)
            since = s - (lc if lc is not None else 0)
            latest, latest_t = None, None
            if kind == "periodic":
                avail = [p for p in preds if p["t"] + delay <= s]
                if avail:
                    latest, latest_t = avail[-1]["pred"], avail[-1]["t"]
            elif kind == "one_shot" and preds and preds[0]["t"] + delay <= s:
                latest, latest_t = preds[0]["pred"], preds[0]["t"]
            rec["divergence"] = {
                "stream": st["name"], "run": name, "engine": grp["engine"], "sample": s,
                "time_s": s / pipeline.SR, "segment_index": seg,
                "true_class": seg_classes[seg], "segment_start_sample": seg_starts[seg],
                "samples_since_segment_start": s - seg_starts[seg],
                "predicted_class_in_use": dv["active_class"] if kind in ("one_shot", "periodic") else None,
                "latest_prediction": latest, "latest_prediction_window_end": latest_t,
                "mu_in_use": float(mu_arr[s]), "last_mu_change_sample": lc,
                "samples_since_last_mu_change": since,
                "ms_since_last_mu_change": since * 1000.0 / pipeline.SR,
                "since_reference": "last mu change" if lc is not None else "sample 0 (no mu change)",
                "abs_e": dv["abs_e"], "reason": dv["reason"],
            }
        out[name] = rec
    return {"stream": st["name"], "group": grp["group"], "d_sha": d_sha, "runs": out,
            "secs": time.perf_counter() - t0}


# =============================================================================
# RESULT HELPERS
# =============================================================================
def cov(streams, all_names):
    excl = [s for s in all_names if s not in streams]
    return f"{len(streams)}/{len(all_names)} streams" + (f" (excluded: {excl})" if excl else " (all)")


def time_at(b, thr):
    sp = [x for x in b["time_to_threshold"] if x["thr_db"] == thr]
    assert len(sp) == 1
    return sp[0]["time_samples"]


def compare_pair(R, names, a, b, thr, early=False):
    streams = [s for s in names if R[s][a]["status"] == "completed"
               and R[s][b]["status"] == "completed"]
    nr_a, nr_b = [], []
    for s in streams:
        nr_a += R[s][a]["eval"]["segment_nr"]
        nr_b += R[s][b]["eval"]["segment_nr"]
    sd = sm.segment_differences(nr_a, nr_b)

    def speed(t):
        rows, out_rows = [], []
        counts = {o: 0 for o in sm.OUTCOMES}
        reach = {"a": 0, "b": 0, "n": 0}
        reach_cls = {c: {"a": 0, "b": 0, "n": 0} for c in CLASSES}
        floor_both, both_t = 0, []
        for s in streams:
            ba, bb = R[s][a]["eval"]["boundaries"], R[s][b]["eval"]["boundaries"]
            assert len(ba) == len(bb)
            for i, (xa, xb) in enumerate(zip(ba, bb)):
                assert xa["boundary"] == xb["boundary"] and xa["new_class"] == xb["new_class"]
                ta, tb = time_at(xa, t), time_at(xb, t)
                o = sm.compare_times(ta, tb)
                counts[o] += 1
                c = xa["new_class"]
                rows.append((c, o))
                reach["n"] += 1
                reach_cls[c]["n"] += 1
                if ta is not None:
                    reach["a"] += 1
                    reach_cls[c]["a"] += 1
                if tb is not None:
                    reach["b"] += 1
                    reach_cls[c]["b"] += 1
                if ta == FLOOR and tb == FLOOR:
                    floor_both += 1
                if ta is not None and tb is not None:
                    both_t.append((ta, tb))
                out_rows.append({"stream": s, "boundary_index": i, "boundary": xa["boundary"],
                                 "new_class": c, "time_a": ta, "time_b": tb, "outcome": o})
        cv = sm.class_verdicts(rows)
        return {
            "thr_db": t, "n_boundaries": len(rows), "outcome_counts": counts,
            "class_verdicts": cv, "reach": reach, "reach_per_class": reach_cls,
            "n_both_at_floor": floor_both, "n_both_reached": len(both_t),
            "median_time_ms_a": float(np.median([p[0] for p in both_t])) * 1000 / pipeline.SR if both_t else None,
            "median_time_ms_b": float(np.median([p[1] for p in both_t])) * 1000 / pipeline.SR if both_t else None,
            "rows": out_rows,
        }

    res = {"a": a, "b": b, "streams": streams, "n_streams": len(streams),
           "segment_differences": sd, "speed": speed(thr)}
    if early:
        rows, counts, vals = [], {o: 0 for o in sm.OUTCOMES}, []
        for s in streams:
            for xa, xb in zip(R[s][a]["eval"]["boundaries"], R[s][b]["eval"]["boundaries"]):
                o = sm.compare_early(xa["early_nr"], xb["early_nr"])
                counts[o] += 1
                rows.append((xa["new_class"], o))
                if xa["early_nr"] is not None and xb["early_nr"] is not None:
                    vals.append((xa["early_nr"], xb["early_nr"]))
        res["early"] = {"n_boundaries": len(rows), "outcome_counts": counts,
                        "class_verdicts": sm.class_verdicts(rows), "n_both": len(vals),
                        "mean_early_nr_a": float(np.mean([v[0] for v in vals])) if vals else None,
                        "mean_early_nr_b": float(np.mean([v[1] for v in vals])) if vals else None}
    return res


def log_pair(c, names):
    sd, sp = c["segment_differences"], c["speed"]
    cv = sp["class_verdicts"]
    won = [k for k in CLASSES if k in cv["per_class"] and cv["per_class"][k]["won"]]
    oc = sp["outcome_counts"]
    log(f"  {c['a']} - {c['b']}: {cov(c['streams'], names)}")
    log(f"    segments n={sd['n_pairs']}: mean {fmt(sd['mean_diff'], 3, True)} dB, median "
        f"{fmt(sd['median_diff'], 3, True)} dB; >+0.5: {sd['n_better']}, within: {sd['n_within']}, "
        f"<-0.5: {sd['n_worse']}")
    log(f"    time@{sp['thr_db']}dB, {sp['n_boundaries']} boundaries: a wins {oc['a']}, b wins {oc['b']}, "
        f"tie {oc['tie']}, neither {oc['neither']}; classes won by a {cv['n_classes_won']}/5 {won}; "
        f"reach a {sp['reach']['a']}/{sp['reach']['n']}, b {sp['reach']['b']}/{sp['reach']['n']}; "
        f"both at {FLOOR}-sample floor {sp['n_both_at_floor']}")


def mean_or_none(v):
    return float(np.mean(v)) if v else None


# =============================================================================
# MAIN
# =============================================================================
def main(cfg=None):
    cfg = dict(cfg or {})
    out_dir = cfg.get("out_dir", OUT_DIR)
    _OUT[0] = out_dir
    loader = cfg.get("loader", load_stream)
    names_override = cfg.get("names")
    expect = cfg.get("expect", (N_STREAMS, N_BOUNDARIES, N_SEGMENTS))
    check_manifest = cfg.get("check_manifest", True)
    label = cfg.get("label", "P11")

    t_start = time.perf_counter()
    if os.path.exists(out_dir):
        print(f"REFUSE: output folder {out_dir} already exists; nothing done.")
        sys.exit(1)
    os.makedirs(out_dir)
    try:
        _main(out_dir, loader, names_override, expect, check_manifest, label, t_start)
    except BaseException as exc:
        log(f"SCRIPT STOPPED: {type(exc).__name__}: {exc}")
        log(traceback.format_exc())
        write_report()
        raise


def _main(out_dir, loader, names_override, expect, check_manifest, label, t_start):
    log(f"{label} run_main.py  started {datetime.datetime.now().isoformat(timespec='seconds')}")
    # ------------------------------------------------------------------ STEP 0
    log("=" * 78)
    log("STEP 0 - inputs and protection")
    log("=" * 78)
    hb = protected_hashes()
    with open(os.path.join(out_dir, "hashes_before.json"), "w", encoding="utf-8") as f:
        json.dump(hb, f, indent=2)
    per_dir = {d.replace("\\", "/"): sum(1 for p in hb if p.startswith(d.replace("\\", "/") + "/"))
               for d in HASH_DIRS}
    log(f"hashes recorded: {len(hb)} files {per_dir} (incl. {len(HASH_FILES)} code files)")
    head = git_head()
    log(f"git rev-parse HEAD: {head}")

    with open(MU_N_PATH, "r", encoding="utf-8") as f:
        pn = json.load(f)
    with open(MU_N_GLOBAL_PATH, "r", encoding="utf-8") as f:
        gn = json.load(f)
    with open(MU_P_PATH, "r", encoding="utf-8") as f:
        pp = json.load(f)
    mu_n = {c: float(pn[c]["optimal_mu"]) for c in CLASSES}
    mu_n_global = float(gn["optimal_mu"])

    from classifier_runtime import FrozenClassifier
    clf = FrozenClassifier()
    mu_p = pipeline.load_mu_table(clf)                 # plain table via FrozenClassifier
    mu_p_json = {c: float(pp[c]["optimal_mu"]) for c in CLASSES}
    mu_p_global = pipeline.load_mu_global()

    checks = []
    for c in CLASSES:
        checks.append((f"mu~ {c}", mu_n[c], EXPECTED_MU_N[c]))
    checks.append(("mu~ global", mu_n_global, EXPECTED_MU_N_GLOBAL))
    for c in CLASSES:
        checks.append((f"plain mu {c} (FrozenClassifier)", mu_p[c], EXPECTED_MU_P[c]))
        checks.append((f"plain mu {c} (json)", mu_p_json[c], EXPECTED_MU_P[c]))
    checks.append(("plain mu global", mu_p_global, EXPECTED_MU_P_GLOBAL))
    log("exact float equality checks:")
    n_ok = 0
    for nm, got, exp in checks:
        ok = got == exp
        n_ok += ok
        log(f"  {nm:40s} {got!r:24s} expected {exp!r:24s} {'OK' if ok else 'MISMATCH'}")
    if sorted(mu_p) != sorted(CLASSES) or list(clf.class_order) != CLASSES:
        stop(f"class order mismatch: {clf.class_order}")
    with open(THRESHOLD_PATH, "r", encoding="utf-8") as f:
        thr_json = json.load(f)
    thr_ret = thr_json["choose_threshold_return"]
    ok = thr_ret == EXPECTED_THRESHOLD_RETURN
    n_ok += ok
    log(f"  {'frozen threshold choose_threshold_return':40s} {thr_ret!r:24s} expected "
        f"{EXPECTED_THRESHOLD_RETURN!r:24s} {'OK' if ok else 'MISMATCH'}")
    log(f"checks passed: {n_ok} of {len(checks) + 1}")
    if n_ok != len(checks) + 1:
        stop("value mismatch")
    THR = int(thr_ret[1])

    const = {"WINDOW": pipeline.WINDOW, "HOP": pipeline.HOP, "DELAY": pipeline.DELAY,
             "K_SMOOTH": pipeline.K_SMOOTH, "START": sm.START, "TRANSITION": sm.TRANSITION,
             "DIFF_MARGIN_DB": sm.DIFF_MARGIN_DB, "BLOCK": sm.BLOCK, "RMS_MIN": sm.RMS_MIN,
             "NR_WIN": sm.NR_WIN, "NR_STEP": sm.NR_STEP, "NEED": sm.NEED,
             "TIE_SAMPLES": sm.TIE_SAMPLES, "EARLY": sm.EARLY,
             "EARLY_MARGIN_DB": sm.EARLY_MARGIN_DB, "DELTA": nfxlms.DELTA}
    expected_const = {"WINDOW": 16000, "HOP": 1600, "DELAY": 240, "K_SMOOTH": 3, "START": 16240,
                      "TRANSITION": 16000, "DIFF_MARGIN_DB": 0.5, "BLOCK": 1600, "RMS_MIN": 0.001,
                      "NR_WIN": 1600, "NR_STEP": 160, "NEED": 10, "TIE_SAMPLES": 800,
                      "EARLY": 8000, "EARLY_MARGIN_DB": 0.5, "DELTA": 1.28e-4}
    log(f"constants: {const}")
    if const != expected_const:
        stop(f"constants differ from the fixed values: {expected_const}")

    groups = build_groups(mu_n_global, mu_p_global)
    log("run specs (from pipeline.default_runs; name, kind, params | engine, hop, delay):")
    for g in groups:
        for r in g["runs"]:
            log(f"  {r[0]:20s} {r[1]:10s} {str(r[2]):32s} | {g['engine']:6s} hop {g['hop_ms']} ms "
                f"({HOPS[g['hop_ms']]} samples)  delay {g['delay']} samples  [{g['group']}]")
    log("  start-up mu: normalized runs mu~_global; plain_periodic plain mu_global; "
        "true_class start = WINDOW + DELAY = 16240 (pipeline default)")

    # streams
    if names_override is not None:
        names = list(names_override)
        manifest = None
    else:
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        names = [s["name"] for s in manifest["streams"]]
    streams = {}
    n_sha_ok = 0
    for nm in names:
        st = loader(nm)
        if st["sr"] != pipeline.SR or st["class_names"] != CLASSES:
            stop(f"{nm}: sr {st['sr']} or class names {st['class_names']} unexpected")
        b = [int(v) for v in st["boundaries_samples"]]
        cl = [g["class"] for g in st["segments"]]
        if len(cl) != len(b) + 1:
            stop(f"{nm}: {len(cl)} segments for {len(b)} boundaries")
        streams[nm] = {"name": nm, "x": st["audio"], "boundaries": b, "seg_classes": cl}
        if check_manifest:
            ms = [s for s in manifest["streams"] if s["name"] == nm][0]
            n_sha_ok += hb.get(f"streams/{nm}.npz") == ms["npz_sha256"]
            if len(st["audio"]) != ms["length_samples"]:
                stop(f"{nm}: length {len(st['audio'])} != manifest {ms['length_samples']}")
    if check_manifest:
        log(f"npz SHA-256 equal to manifest: {n_sha_ok} of {len(names)}")
        if n_sha_ok != len(names):
            stop("npz hash mismatch with manifest")
    n_b = sum(len(s["boundaries"]) for s in streams.values())
    n_s = sum(len(s["seg_classes"]) for s in streams.values())
    per_new = {c: sum(cl.count(c) for cl in (s["seg_classes"][1:] for s in streams.values()))
               for c in CLASSES}
    log(f"streams: {len(streams)}, boundaries: {n_b}, segments: {n_s}")
    log(f"boundaries per new class: {per_new}")
    lens = {k: len(v["x"]) for k, v in streams.items()}
    log(f"stream lengths (samples): {lens}")
    if (len(streams), n_b, n_s) != tuple(expect):
        stop(f"expected {expect} streams/boundaries/segments")

    # ------------------------------------------------------------------ STEP 1
    log("=" * 78)
    log("STEP 1 - predictions (main process, sequential, threadpool_limits(1))")
    log("=" * 78)
    t1 = time.perf_counter()
    preds = {nm: {} for nm in names}
    timings = {h: [] for h in HOPS}
    pred_rows = []
    with threadpool_limits(1):
        # 5 untimed warm-up calls on a seeded synthetic window (not test audio), as in P04 T7;
        # outputs discarded (the model is stateless).
        warm = (np.random.default_rng(0).standard_normal(pipeline.WINDOW) * 0.05).astype(np.float32)
        for _ in range(5):
            clf.predict_proba(warm)
        for nm in names:
            for h in (100, 50, 200):
                p, tm = pipeline.compute_predictions(streams[nm]["x"], clf, hop=HOPS[h])
                preds[nm][h] = p
                timings[h] += tm
                for q in p:
                    row = {"stream": nm, "hop_ms": h, "window_end_sample": q["t"],
                           "predicted_class": q["pred"]}
                    for c in CLASSES:
                        row[f"p_{c}"] = q["probs"][c]
                    pred_rows.append(row)
    log(f"predictions done in {time.perf_counter() - t1:.1f} s; calls per hop: "
        f"{ {h: len(v) for h, v in timings.items()} }")
    csv_write(os.path.join(out_dir, "predictions.csv"),
              ["stream", "hop_ms", "window_end_sample", "predicted_class"] + [f"p_{c}" for c in CLASSES],
              pred_rows)
    # same window -> same output across hops (determinism check, descriptive)
    n_shared = n_same = 0
    for nm in names:
        ref = {q["t"]: q for q in preds[nm][100]}
        for h in (50, 200):
            for q in preds[nm][h]:
                if q["t"] in ref:
                    n_shared += 1
                    n_same += (q["pred"] == ref[q["t"]]["pred"] and q["probs"] == ref[q["t"]]["probs"])
    log(f"windows shared between hop 100 and hop 50/200: {n_shared}; identical pred and probs: {n_same}")

    def tstats(v):
        a = np.asarray(v) * 1000.0
        return {"n_calls": int(len(a)), "median_ms": float(np.median(a)),
                "p95_ms": float(np.percentile(a, 95)), "p99_ms": float(np.percentile(a, 99)),
                "max_ms": float(np.max(a)), "share_over_15ms": float(np.mean(a > 15.0))}
    timing = {"note": "FrozenClassifier.predict_proba per call (feature extraction + inference), "
                      "time.perf_counter, desktop CPU, one thread (threadpool_limits(1)), main "
                      "process with no FxLMS workers running; 5 untimed warm-up calls on a "
                      "synthetic window first (as P04 T7); kept apart from the results",
              "per_hop": {str(h): tstats(v) for h, v in timings.items()},
              "all": tstats([t for v in timings.values() for t in v])}
    with open(os.path.join(out_dir, "timing.json"), "w", encoding="utf-8") as f:
        json.dump(timing, f, indent=2)
    ta = timing["all"]
    log(f"timing (all calls): n={ta['n_calls']} median {ta['median_ms']:.2f} ms, p95 {ta['p95_ms']:.2f}, "
        f"p99 {ta['p99_ms']:.2f}, max {ta['max_ms']:.2f}, share > 15 ms {ta['share_over_15ms']:.4f}")

    # ------------------------------------------------------------------ STEP 2
    log("=" * 78)
    log("STEP 2 - runs (12 per stream)")
    log("=" * 78)
    tables = {"nfxlms": (mu_n, mu_n_global), "plain": (mu_p, mu_p_global)}
    tasks = []
    for nm in names:
        for g in groups:
            mt, mg = tables[g["engine"]]
            tasks.append({"stream": streams[nm], "group": g, "preds": preds[nm][g["hop_ms"]],
                          "mu_table": mt, "mu_global": mg})
    order = sorted(range(len(tasks)), key=lambda i: -len(tasks[i]["stream"]["x"]) * len(tasks[i]["group"]["runs"]))
    t2 = time.perf_counter()
    workers = min(len(tasks), os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {i: ex.submit(group_worker, tasks[i]) for i in order}
        outs = [futs[i].result() for i in range(len(tasks))]
    log(f"runs done in {time.perf_counter() - t2:.1f} s wall ({workers} worker processes, "
        f"{len(tasks)} tasks)")

    R = {nm: {} for nm in names}
    d_sha = {nm: set() for nm in names}
    for o in outs:
        d_sha[o["stream"]].add(o["d_sha"])
        for run, rec in o["runs"].items():
            assert run not in R[o["stream"]]
            R[o["stream"]][run] = rec
    n_dsame = sum(len(v) == 1 for v in d_sha.values())
    log(f"d (primary signal) identical across the 6 engine calls: {n_dsame} of {len(names)} streams")
    if n_dsame != len(names):
        stop("d differs between engine calls")
    for nm in names:
        assert sorted(R[nm]) == sorted(ALL_RUNS), (nm, sorted(R[nm]))

    # start-up identity
    def ident(runs_):
        res_, n_eq = {}, 0
        for nm in names:
            pre = [R[nm][r]["e_prefix"] for r in runs_]
            m = min(len(p) for p in pre)
            eq = all(np.array_equal(pre[0][:m], p[:m]) for p in pre[1:])
            n_eq += eq
            res_[nm] = {"m": int(m), "equal": bool(eq)}
        return n_eq, res_
    n_id_n, id_n = ident(IDENT_N)
    n_id_p, id_p = ident(IDENT_P)
    log(f"start-up identity {IDENT_N} on [0, min(16240, lengths)): {n_id_n} of {len(names)} streams "
        f"equal; m values: {sorted(set(v['m'] for v in id_n.values()))}")
    log(f"start-up identity {IDENT_P}: {n_id_p} of {len(names)} streams equal; m values: "
        f"{sorted(set(v['m'] for v in id_p.values()))}")
    for nm in names:
        for r in ALL_RUNS:
            del R[nm][r]["e_prefix"]

    # ------------------------------------------------------------------ STEP 3
    log("=" * 78)
    log("STEP 3 - results")
    log("=" * 78)
    comps = {"threshold_db": THR, "floor_samples": FLOOR}

    # 1. divergences
    log(f"1. Divergence counts (streams diverged of {len(names)}, per run)")
    divs, div_counts = [], {}
    for r in ALL_RUNS:
        bad = [nm for nm in names if R[nm][r]["status"] != "completed"]
        div_counts[r] = bad
        log(f"  {r:20s} {len(bad):2d} / {len(names)}  {bad if bad else ''}")
        divs += [R[nm][r]["divergence"] for nm in bad]
    log(f"  total diverged runs: {len(divs)} of {len(names) * len(ALL_RUNS)}")
    for dv in divs:
        log(f"   {dv['stream']} {dv['run']} sample {dv['sample']} ({dv['time_s']:.4f} s) seg "
            f"{dv['segment_index']} true {dv['true_class']} pred-in-use {dv['predicted_class_in_use']} "
            f"latest-pred {dv['latest_prediction']} mu {dv['mu_in_use']!r} since-mu-change "
            f"{dv['ms_since_last_mu_change']:.1f} ms ({dv['since_reference']}) |e| {fmt(dv['abs_e'], 3)} "
            f"{dv['reason']}")
    comps["divergence_counts"] = {r: {"n": len(v), "streams": v} for r, v in div_counts.items()}

    # 2. main result
    main_c = compare_pair(R, names, "periodic", "tuned_fixed", THR, early=True)
    sd = main_c["segment_differences"]
    log("2. MAIN RESULT segment_differences(periodic, tuned_fixed), normalized engine: "
        f"{cov(main_c['streams'], names)}")
    log(f"  n={sd['n_pairs']} segments: mean {fmt(sd['mean_diff'], 3, True)} dB, median "
        f"{fmt(sd['median_diff'], 3, True)} dB; > +0.5 dB: {sd['n_better']}, within: {sd['n_within']}, "
        f"< -0.5 dB: {sd['n_worse']} (skipped {sd['n_skipped']})")

    # 3. main table
    tab_streams = [nm for nm in names if all(R[nm][r]["status"] == "completed" for r in TABLE_RUNS)]
    log(f"3. Main table, normalized engine: {cov(tab_streams, names)}")
    log(f"  {'run':14s} {'segNR(n)':>14s} {'trans(n)':>13s} {'settled(n)':>13s} "
        f"{'neg blocks':>14s} {'meanShare':>9s} {'worst':>7s} {'wholeNR mean+-std':>18s}")
    main_table = {"streams": tab_streams}
    for r in TABLE_RUNS:
        seg, tr, se, cls = [], [], [], {c: [] for c in CLASSES}
        neg = used = skipped = 0
        shares, worst, whole = [], [], []
        for nm in tab_streams:
            ev = R[nm][r]["eval"]
            seg += ev["segment_nr"]
            for c, v in zip(ev["segment_classes"], ev["segment_nr"]):
                cls[c].append(v)
            tr += [p[0] for p in ev["transition_settled"]]
            se += [p[1] for p in ev["transition_settled"]]
            w = ev["worse_than_off"]
            neg += w["n_negative"]
            used += w["n_blocks_used"]
            skipped += w["n_skipped"]
            if w["share_negative"] is not None:
                shares.append(w["share_negative"])
            if w["worst_block_nr"] is not None:
                worst.append(w["worst_block_nr"])
            whole.append(R[nm][r]["whole_stream_nr_db"])
        row = {"mean_segment_nr": mean_or_none(seg), "n_segments": len(seg),
               "by_class": {c: {"mean": mean_or_none(v), "n": len(v)} for c, v in cls.items()},
               "mean_transition_nr": mean_or_none(tr), "n_transition": len(tr),
               "mean_settled_nr": mean_or_none(se), "n_settled": len(se),
               "blocks_negative": neg, "blocks_used": used, "blocks_skipped": skipped,
               "pooled_share_negative": neg / used if used else None,
               "mean_stream_share_negative": mean_or_none(shares),
               "worst_block_nr": min(worst) if worst else None,
               "whole_stream_nr_mean": mean_or_none(whole),
               "whole_stream_nr_std": float(np.std(whole, ddof=1)) if len(whole) > 1 else None,
               "n_streams": len(whole)}
        main_table[r] = row
        log(f"  {r:14s} {fmt(row['mean_segment_nr']):>9s} ({row['n_segments']:2d}) "
            f"{fmt(row['mean_transition_nr']):>8s} ({row['n_transition']:2d}) "
            f"{fmt(row['mean_settled_nr']):>8s} ({row['n_settled']:2d}) "
            f"{neg:5d}/{used:5d} {fmt(row['pooled_share_negative'], 4):>9s} "
            f"{fmt(row['worst_block_nr']):>7s} {fmt(row['whole_stream_nr_mean']):>8s} +- "
            f"{fmt(row['whole_stream_nr_std'])}")
    log("  mean segment NR (dB) by true class (n segments):")
    log("  " + " " * 14 + "".join(f"{c[:14]:>20s}" for c in CLASSES))
    for r in TABLE_RUNS:
        bc = main_table[r]["by_class"]
        log(f"  {r:14s}" + "".join(f"{fmt(bc[c]['mean']):>14s} ({bc[c]['n']:2d})  " for c in CLASSES))
    log("  (neg blocks = pooled 100 ms blocks with NR < 0 over blocks used; meanShare = mean of "
        "per-stream shares; worst = lowest block NR; whole NR from 1.015 s, std ddof=1)")
    comps["main_table"] = main_table

    # 4. Phase 6 target
    sp = main_c["speed"]
    cv = sp["class_verdicts"]
    log(f"4. Phase 6 target: compare_times(periodic, tuned_fixed) at {THR} dB (a = periodic); "
        f"{cov(main_c['streams'], names)}, {sp['n_boundaries']} boundaries")
    log(f"  {'class':16s} wins losses ties neither  n  won  reach periodic  reach tuned_fixed")
    for c in CLASSES:
        if c not in cv["per_class"]:
            log(f"  {c:16s} (no boundaries)")
            continue
        pc = cv["per_class"][c]
        rc = sp["reach_per_class"][c]
        log(f"  {c:16s} {pc['wins']:4d} {pc['losses']:6d} {pc['ties']:4d} {pc['neither']:7d} "
            f"{pc['n']:2d}  {str(pc['won']):5s} {rc['a']:3d}/{rc['n']:<10d} {rc['b']:3d}/{rc['n']}")
    log(f"  classes won by periodic: {cv['n_classes_won']} of 5; target_met: {cv['target_met']}")
    log(f"  reach rate at {THR} dB: periodic {sp['reach']['a']}/{sp['reach']['n']}, tuned_fixed "
        f"{sp['reach']['b']}/{sp['reach']['n']}; boundaries with both times = {FLOOR} samples "
        f"(floor): {sp['n_both_at_floor']}")
    log(f"  median time over boundaries both reached (n={sp['n_both_reached']}): periodic "
        f"{fmt(sp['median_time_ms_a'], 1)} ms, tuned_fixed {fmt(sp['median_time_ms_b'], 1)} ms")
    # supporting: every candidate threshold (V10 15.11 decision 8)
    allc = {}
    for t in sm.CANDIDATES_DB:
        cc = compare_pair(R, names, "periodic", "tuned_fixed", t)["speed"]
        allc[str(t)] = {k: v for k, v in cc.items() if k != "rows"}
    log("  supporting, every candidate (classes won / reach periodic / reach tuned_fixed / both at floor): "
        + "; ".join(f"{t} dB {allc[str(t)]['class_verdicts']['n_classes_won']}/"
                    f"{allc[str(t)]['reach']['a']}/{allc[str(t)]['reach']['b']}/"
                    f"{allc[str(t)]['n_both_at_floor']}" for t in sm.CANDIDATES_DB))
    comps["main"] = main_c
    comps["main_all_candidates"] = allc

    # 5. supporting comparisons
    log(f"5. Supporting comparisons (segment_differences; compare_times at {THR} dB; a = first run)")
    comps["supporting"] = {}
    for a, b in SUPPORT_PAIRS:
        c = compare_pair(R, names, a, b, THR)
        comps["supporting"][f"{a} - {b}"] = c
        log_pair(c, names)
    ea = main_c["early"]
    log(f"  early NR (first 500 ms) periodic vs tuned_fixed, {ea['n_boundaries']} boundaries: "
        f"periodic {ea['outcome_counts']['a']}, tuned_fixed {ea['outcome_counts']['b']}, tie "
        f"{ea['outcome_counts']['tie']}, neither {ea['outcome_counts']['neither']}; classes won by "
        f"periodic {ea['class_verdicts']['n_classes_won']}/5; mean early NR {fmt(ea['mean_early_nr_a'])} vs "
        f"{fmt(ea['mean_early_nr_b'])} dB (n={ea['n_both']})")
    # hop and delay tables (V10 decisions 2 and 10): equal detail per row
    log("  hop / delay table vs tuned_fixed (smoothed periodic, normalized):")
    log(f"  {'run':18s} {'streams':>7s} {'mean segdiff':>12s} {'n':>3s} {'classes won':>11s} "
        f"{f'mean mu changes/stream (all {len(names)})':>32s}")
    hd = {}
    for r in ["periodic_hop50", "periodic", "periodic_hop200", "periodic_delay0", "periodic_delay100"]:
        c = main_c if r == "periodic" else comps["supporting"][f"{r} - tuned_fixed"]
        mch = [R[nm][r]["n_mu_changes"] for nm in names]
        hd[r] = {"n_streams": c["n_streams"], "mean_diff": c["segment_differences"]["mean_diff"],
                 "n_pairs": c["segment_differences"]["n_pairs"],
                 "classes_won": c["speed"]["class_verdicts"]["n_classes_won"],
                 "mean_mu_changes": float(np.mean(mch))}
        log(f"  {r:18s} {c['n_streams']:7d} {fmt(hd[r]['mean_diff'], 3, True):>12s} "
            f"{hd[r]['n_pairs']:3d} {hd[r]['classes_won']:11d} {hd[r]['mean_mu_changes']:32.2f}")
    comps["hop_delay_table"] = hd

    # 6. classifier on the test streams
    mch = {nm: R[nm]["periodic"]["n_mu_changes"] for nm in names}
    nt = sum(R[nm]["periodic"]["n_true_mu_after_start"] for nm in names)
    na = sum(R[nm]["periodic"]["n_after_start"] for nm in names)
    share = {nm: R[nm]["periodic"]["share_true_mu_after_start"] for nm in names}
    log(f"6. Classifier on the test streams (descriptive; from the periodic mu schedule, all "
        f"{len(names)} streams, independent of divergence)")
    log(f"  mu changes per stream (periodic): {mch}; mean {np.mean(list(mch.values())):.2f}")
    log(f"  share of samples in [16240, n) with the true class's mu~ (periodic): pooled "
        f"{nt}/{na} = {nt / na:.4f}; per stream: "
        + ", ".join(f"{k} {v:.3f}" for k, v in share.items()))
    comps["classifier"] = {"periodic_mu_changes": mch, "share_true_mu_pooled": nt / na,
                           "share_true_mu_per_stream": share, "n_true": nt, "n_after": na}

    # ---------------------------------------------------------------- OUTPUTS
    run_rows, seg_rows, bnd_rows = [], [], []
    for nm in names:
        for r in ALL_RUNS:
            rr = R[nm][r]
            ev = rr["eval"]
            run_rows.append({
                "stream": nm, "run": r, "engine": rr["engine"], "kind": rr["kind"],
                "hop_ms": rr["hop_ms"], "delay_samples": rr["delay"], "status": rr["status"],
                "n": rr["n"], "n_done": rr["n_done"], "mu_start": rr["mu_start"],
                "n_mu_changes": rr["n_mu_changes"], "n_swaps_in_signal": rr["n_swaps_in_signal"],
                "divergence_sample": None if rr["divergence"] is None else rr["divergence"]["sample"],
                "whole_stream_nr_db": rr["whole_stream_nr_db"],
                "startup_nr_db": None if ev is None else ev["startup_nr"],
                "share_negative": None if ev is None else ev["worse_than_off"]["share_negative"],
                "worst_block_nr_db": None if ev is None else ev["worse_than_off"]["worst_block_nr"],
                "share_true_mu_after_start": rr["share_true_mu_after_start"],
            })
            if ev is None:
                continue
            for i, ((a0, b0), c, v) in enumerate(zip(ev["segments"], ev["segment_classes"],
                                                     ev["segment_nr"])):
                ts = ev["transition_settled"][i - 1] if i > 0 else [None, None]
                seg_rows.append({"stream": nm, "segment_index": i, "start": a0, "end": b0,
                                 "class": c, "run": r, "nr_db": v, "transition_nr_db": ts[0],
                                 "settled_nr_db": ts[1]})
            for i, b in enumerate(ev["boundaries"]):
                row = {"stream": nm, "boundary_index": i, "sample": b["boundary"],
                       "previous_class": ev["segment_classes"][i], "new_class": b["new_class"],
                       "run": r, "early_nr_db": b["early_nr"]}
                for x in b["time_to_threshold"]:
                    row[f"time_ms_{x['thr_db']}dB"] = x["time_ms"]
                bnd_rows.append(row)
    csv_write(os.path.join(out_dir, "runs.csv"),
              ["stream", "run", "engine", "kind", "hop_ms", "delay_samples", "status", "n", "n_done",
               "mu_start", "n_mu_changes", "n_swaps_in_signal", "divergence_sample",
               "whole_stream_nr_db", "startup_nr_db", "share_negative", "worst_block_nr_db",
               "share_true_mu_after_start"], run_rows)
    csv_write(os.path.join(out_dir, "segments.csv"),
              ["stream", "segment_index", "start", "end", "class", "run", "nr_db",
               "transition_nr_db", "settled_nr_db"], seg_rows)
    csv_write(os.path.join(out_dir, "boundaries.csv"),
              ["stream", "boundary_index", "sample", "previous_class", "new_class", "run",
               "early_nr_db"] + [f"time_ms_{t}dB" for t in sm.CANDIDATES_DB], bnd_rows)
    div_fields = ["stream", "run", "engine", "sample", "time_s", "segment_index", "true_class",
                  "segment_start_sample", "samples_since_segment_start", "predicted_class_in_use",
                  "latest_prediction", "latest_prediction_window_end", "mu_in_use",
                  "last_mu_change_sample", "samples_since_last_mu_change", "ms_since_last_mu_change",
                  "since_reference", "abs_e", "reason"]
    csv_write(os.path.join(out_dir, "divergences.csv"), div_fields, divs)
    log(f"rows written: runs.csv {len(run_rows)}, segments.csv {len(seg_rows)}, boundaries.csv "
        f"{len(bnd_rows)}, divergences.csv {len(divs)}, predictions.csv {len(pred_rows)}")

    metrics = {
        "task": label, "git_head": head, "threshold_db": THR, "constants": const,
        "mu_tilde_table": mu_n, "mu_tilde_global": mu_n_global,
        "plain_mu_table": mu_p, "plain_mu_global": mu_p_global,
        "run_specs": [{"group": g["group"], "engine": g["engine"], "hop_ms": g["hop_ms"],
                       "hop_samples": HOPS[g["hop_ms"]], "delay_samples": g["delay"],
                       "runs": [list(r) for r in g["runs"]]} for g in groups],
        "startup_identity": {"normalized": {"runs": IDENT_N, "n_equal": n_id_n, "per_stream": id_n},
                             "plain": {"runs": IDENT_P, "n_equal": n_id_p, "per_stream": id_p}},
        "streams": {nm: {"n": len(streams[nm]["x"]), "boundaries": streams[nm]["boundaries"],
                         "seg_classes": streams[nm]["seg_classes"], "runs": R[nm]} for nm in names},
    }
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1)
    with open(os.path.join(out_dir, "comparisons.json"), "w", encoding="utf-8") as f:
        json.dump(comps, f, indent=1)

    # ------------------------------------------------------------------ STEP 4
    log("=" * 78)
    log("STEP 4 - protection check")
    log("=" * 78)
    ha = protected_hashes()
    same = [p for p in hb if ha.get(p) == hb[p]]
    changed = [p for p in hb if p in ha and ha[p] != hb[p]]
    missing = [p for p in hb if p not in ha]
    added = [p for p in ha if p not in hb]
    ok = len(same) == len(hb) and not added and len(hb) > 0
    lines = [f"files checked: {len(hb)}; matching: {len(same)}; changed: {len(changed)}; "
             f"missing: {len(missing)}; added: {len(added)}",
             f"hash check: {'PASS' if ok else 'FAIL'}"]
    lines += [f"changed: {p}" for p in changed] + [f"missing: {p}" for p in missing] + \
             [f"added: {p}" for p in added]
    with open(os.path.join(out_dir, "hash_check.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    for s in lines:
        log(s)
    log(f"run time: {time.perf_counter() - t_start:.1f} s (wall clock, whole script)")
    write_report()


if __name__ == "__main__":
    main()
