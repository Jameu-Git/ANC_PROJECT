"""
calibrate_n.py
--------------
P10: calibration run with the power-normalized FxLMS engine (nfxlms.py, P08)
and the normalized step sizes from P09 (results/optuna_nfxlms/).

Streams: CAL_00..CAL_09 only (streams_calib/, folds 1-8). No test-stream audio
is loaded (streams/ is only hashed). No classifier: classifier_runtime is not
imported and compute_predictions is not called. calibrate.py is not imported.

Runs per stream (7): tuned_fixed_n, true_class_n, fixed_<class>_n x 5.
Engine: nfxlms.run_all_n(..., normalize=True, delta=nfxlms.DELTA) with
pipeline's schedules. Metrics only via stream_metrics.

Freeze rule (fixed before running): only if all 70 runs complete,
stream_metrics.choose_threshold is called exactly once on the tuned_fixed_n
reach rates over the 40 calibration boundaries, and its return value is
written unchanged to frozen_threshold.json. Otherwise nothing is frozen.

Only pipeline.FxLMSDiverged is caught (inside run_all_n); any other exception
stops the script.

Run: D:\\Anaconda3\\envs\\anc_env\\python.exe calibrate_n.py
Outputs: results/pipeline/p10_calibration_n/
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
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import nfxlms
import pipeline
import stream_metrics as sm
from stream_utils import load_stream

OUT_DIR = os.path.join("results", "pipeline", "p10_calibration_n")
CALIB_DIR = "streams_calib"
MU_N_PATH = os.path.join("results", "optuna_nfxlms", "optimal_params_n.json")
MU_N_GLOBAL_PATH = os.path.join("results", "optuna_nfxlms", "global_mu_n.json")
P07A_RUNS = os.path.join("results", "pipeline", "p07a_stability", "stream_runs.csv")

HASH_DIRS = ["streams", "streams_calib", os.path.join("models", "final"),
             os.path.join("results", "optuna"), os.path.join("results", "optuna_global"),
             os.path.join("results", "optuna_nfxlms")]
HASH_FILES = ["pipeline.py", "nfxlms.py", "stream_metrics.py", "stream_utils.py"]

CLASSES = ["air_conditioner", "engine_idling", "jackhammer", "siren", "street_music"]
EXPECTED_MU_N = {
    "air_conditioner": 0.16598161435678999,
    "engine_idling": 0.17822060104691761,
    "jackhammer": 0.19542367311863307,
    "siren": 0.18458564742235703,
    "street_music": 0.18029132161525183,
}
EXPECTED_MU_N_GLOBAL = 0.1788101219120661

STREAM_NAMES = [f"CAL_{i:02d}" for i in range(10)]
RUN_NAMES = ["tuned_fixed_n", "true_class_n"] + [f"fixed_{c}_n" for c in CLASSES]
SR = pipeline.SR
N_BOUNDARIES_EXPECTED = 40
FALLBACK_THR_DB = 10

FREEZE_RULE = ("highest candidate with reach rate >= 0.80 over the 40 calibration "
               "boundaries; early_nr if 3 dB < 0.80")
FREEZE_LINE = "frozen before any test-stream run; never changed afterwards"

_LOG = []


def log(*args):
    s = " ".join(str(a) for a in args)
    print(s, flush=True)
    _LOG.append(s)


def write_report():
    with open(os.path.join(OUT_DIR, "report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(_LOG) + "\n")


def stop(msg):
    log(f"STOP: {msg}")
    write_report()
    sys.exit(1)


def fmt(v, nd=2):
    if v is None:
        return "-"
    if isinstance(v, float) and not math.isfinite(v):
        return str(v)
    return f"{v:.{nd}f}"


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
# WORKER (top level, for Windows spawn)
# =============================================================================
def last_mu_change(mu_arr, s):
    """Last i in [1, s] with mu_arr[i] != mu_arr[i-1]; None if none."""
    ch = np.flatnonzero(mu_arr[1:s + 1] != mu_arr[:s])
    return None if len(ch) == 0 else int(ch[-1] + 1)


def stream_worker(name, mu_table, mu_global):
    assert name.startswith("CAL_"), name
    t0 = time.perf_counter()
    st = load_stream(name, CALIB_DIR)
    assert st["sr"] == SR and st["class_names"] == CLASSES, name
    x = st["audio"]
    n = len(x)
    boundaries = [int(b) for b in st["boundaries_samples"]]
    seg_classes = [g["class"] for g in st["segments"]]
    seg_starts = [0] + boundaries
    assert sm.START == 16240

    runs = [("tuned_fixed_n", "fixed", {"mu": mu_global}),
            ("true_class_n", "true_class", {"start": 16240})]
    runs += [(f"fixed_{c}_n", "fixed", {"mu": mu_table[c]}) for c in CLASSES]
    assert [r[0] for r in runs] == RUN_NAMES
    res = nfxlms.run_all_n(x, runs, None, mu_table, mu_global,
                           boundaries=boundaries, seg_classes=seg_classes,
                           normalize=True, delta=nfxlms.DELTA)
    d = res["tuned_fixed_n"]["d_all"]

    out_runs, divs = {}, []
    for run in RUN_NAMES:
        r = res[run]
        assert r["d_all"] is d
        e = r["e"]
        mu_arr = r["mu_arr"]
        rec = {"status": r["status"], "n": n, "n_done": len(e),
               "mu_start": float(mu_arr[0]), "n_mu_changes": int(np.sum(mu_arr[1:] != mu_arr[:-1])),
               "divergence": None, "eval": None, "whole_stream_nr_db": None}
        if r["status"] == "completed":
            assert len(e) == n
            rec["eval"] = sm.evaluate_run(d, e, boundaries, n, seg_classes)
            rec["whole_stream_nr_db"] = sm.nr_db(d, e, sm.START, n)
        else:
            dv = r["divergence"]
            s = dv["sample"]
            assert len(e) == s + 1
            seg = int(np.searchsorted(boundaries, s, side="right"))
            assert seg == dv["segment_index"]
            lc = last_mu_change(mu_arr, s)
            since_mu = s - (lc if lc is not None else 0)
            drow = {
                "stream": name, "run": run, "sample": s, "time_s": s / SR,
                "segment_index": seg, "segment_class": seg_classes[seg],
                "segment_start_sample": seg_starts[seg],
                "samples_since_segment_start": s - seg_starts[seg],
                "mu_tilde_in_use": float(mu_arr[s]),
                "last_mu_change_sample": lc,
                "samples_since_last_mu_change": since_mu,
                "since_reference": "last mu change" if lc is not None else "sample 0 (no mu change)",
                "abs_e": dv["abs_e"], "reason": dv["reason"],
            }
            rec["divergence"] = drow
            divs.append(drow)
        out_runs[run] = rec

    e_tf, e_tc = res["tuned_fixed_n"]["e"], res["true_class_n"]["e"]
    m = min(sm.START, len(e_tf), len(e_tc))
    ident = {"m": int(m), "len_tf": len(e_tf), "len_tc": len(e_tc),
             "equal": bool(np.array_equal(e_tf[:m], e_tc[:m]))}
    return {"name": name, "n": n, "boundaries": boundaries, "seg_classes": seg_classes,
            "runs": out_runs, "divs": divs, "ident": ident,
            "secs": time.perf_counter() - t0}


# =============================================================================
# MAIN
# =============================================================================
def main():
    t_start = time.perf_counter()
    if os.path.exists(OUT_DIR):
        print(f"REFUSE: output folder {OUT_DIR} already exists; nothing done.")
        sys.exit(1)
    os.makedirs(OUT_DIR)

    # ------------------------------------------------------------------ STEP 0
    log("=" * 78)
    log("STEP 0 - protection and inputs")
    log("=" * 78)
    hb = protected_hashes()
    with open(os.path.join(OUT_DIR, "hashes_before.json"), "w", encoding="utf-8") as f:
        json.dump(hb, f, indent=2)
    per_dir = {d.replace("\\", "/"): sum(1 for p in hb if p.startswith(d.replace("\\", "/") + "/"))
               for d in HASH_DIRS}
    log(f"hashes recorded: {len(hb)} files  {per_dir}  + {len(HASH_FILES)} code files")
    head = git_head()
    log(f"git rev-parse HEAD: {head}")

    with open(MU_N_PATH, "r", encoding="utf-8") as f:
        params = json.load(f)
    with open(MU_N_GLOBAL_PATH, "r", encoding="utf-8") as f:
        gparams = json.load(f)
    mu_table = {c: float(params[c]["optimal_mu"]) for c in CLASSES}
    mu_global = float(gparams["optimal_mu"])
    log("mu~ values, exact float equality with the task's expected values:")
    n_ok = 0
    for c in CLASSES:
        eq = mu_table[c] == EXPECTED_MU_N[c]
        n_ok += eq
        log(f"  {c:16s} {mu_table[c]!r:24s} expected {EXPECTED_MU_N[c]!r:24s} equal={eq}")
    eqg = mu_global == EXPECTED_MU_N_GLOBAL
    n_ok += eqg
    log(f"  {'global':16s} {mu_global!r:24s} expected {EXPECTED_MU_N_GLOBAL!r:24s} equal={eqg}")
    log(f"mu~ checks passed: {n_ok} of 6")
    if n_ok != 6:
        stop("mu~ mismatch")
    deltas = {c: params[c].get("delta") for c in CLASSES}
    deltas["global"] = gparams.get("delta")
    engines = {c: params[c].get("engine") for c in CLASSES}
    engines["global"] = gparams.get("engine")
    log(f"nfxlms.DELTA = {nfxlms.DELTA!r}; delta in json files: {sorted(set(deltas.values()))}; "
        f"all equal to DELTA: {all(v == nfxlms.DELTA for v in deltas.values())} "
        f"(checked {len(deltas)})")
    log(f"engine in json files: {sorted(set(engines.values()))}")

    # ------------------------------------------------------------------ STEP 1
    log("=" * 78)
    log("STEP 1 - runs (7 per stream x 10 streams), engine nfxlms normalize=True")
    log("=" * 78)
    for nm in STREAM_NAMES:
        assert nm.startswith("CAL_"), nm
    log(f"streams: {len(STREAM_NAMES)} ({STREAM_NAMES[0]}..{STREAM_NAMES[-1]}), all start with 'CAL_'")
    t1 = time.perf_counter()
    workers = min(len(STREAM_NAMES), os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(stream_worker, nm, mu_table, mu_global) for nm in STREAM_NAMES]
        results = [f.result() for f in futs]
    log(f"runs done in {time.perf_counter() - t1:.1f} s wall ({workers} worker processes)")
    for r in results:
        log(f"  {r['name']}: n={r['n']}  boundaries={r['boundaries']}  "
            f"classes={r['seg_classes']}  {r['secs']:.1f} s")

    n_bnd = sum(len(r["boundaries"]) for r in results)
    log(f"total boundaries: {n_bnd}")
    if n_bnd != N_BOUNDARIES_EXPECTED:
        stop(f"expected {N_BOUNDARIES_EXPECTED} boundaries, got {n_bnd}")
    new_cls_count = {c: 0 for c in CLASSES}
    for r in results:
        for c in r["seg_classes"][1:]:
            new_cls_count[c] += 1
    log(f"boundaries per new class: {new_cls_count}")

    # divergences
    divs = [dv for r in results for dv in r["divs"]]
    n_runs = sum(len(r["runs"]) for r in results)
    n_div = len(divs)
    log("")
    log("Table 1 - divergence counts per run (streams diverged of 10)")
    div_per_run = {}
    for run in RUN_NAMES:
        bad = [r["name"] for r in results if r["runs"][run]["status"] != "completed"]
        div_per_run[run] = bad
        log(f"  {run:26s} {len(bad):2d} / {len(results)}  {bad if bad else ''}")
    log(f"  total: {n_div} of {n_runs} runs diverged")
    if divs:
        log("  divergences (stream run sample time_s seg class since_seg mu~ since_mu |e| reason):")
        for dv in divs:
            log(f"    {dv['stream']} {dv['run']} {dv['sample']} {dv['time_s']:.4f} "
                f"{dv['segment_index']} {dv['segment_class']} {dv['samples_since_segment_start']} "
                f"{dv['mu_tilde_in_use']!r} {dv['samples_since_last_mu_change']} "
                f"({dv['since_reference']}) {fmt(dv['abs_e'], 3)} {dv['reason']}")

    # start-up identity
    idents = [(r["name"], r["ident"]) for r in results]
    n_eq = sum(i["equal"] for _, i in idents)
    log("")
    log(f"start-up identity tuned_fixed_n vs true_class_n on [0, min(16240, len_a, len_b)): "
        f"{n_eq} of {len(idents)} streams equal; m per stream: "
        f"{[i['m'] for _, i in idents]}")

    # ------------------------------------------------------------------ STEP 2
    log("")
    log("=" * 78)
    log("STEP 2 - freeze rule")
    log("=" * 78)
    tf_done = [r for r in results if r["runs"]["tuned_fixed_n"]["status"] == "completed"]
    n_tf_bnd = sum(len(r["boundaries"]) for r in tf_done)
    reach_counts = {thr: 0 for thr in sm.CANDIDATES_DB}
    for r in tf_done:
        for b in r["runs"]["tuned_fixed_n"]["eval"]["boundaries"]:
            for sp in b["time_to_threshold"]:
                if sp["time_samples"] is not None:
                    reach_counts[sp["thr_db"]] += 1
    all_done = n_div == 0 and n_runs == 70
    frozen = None
    if all_done:
        assert n_tf_bnd == N_BOUNDARIES_EXPECTED
        reach_rates = {thr: reach_counts[thr] / N_BOUNDARIES_EXPECTED for thr in sm.CANDIDATES_DB}
        choice = sm.choose_threshold(reach_rates)       # called exactly once
        frozen = {
            "choose_threshold_return": list(choice),
            "reach_counts": {str(k): v for k, v in reach_counts.items()},
            "reach_rates": {str(k): v for k, v in reach_rates.items()},
            "n_boundaries": N_BOUNDARIES_EXPECTED,
            "run": "tuned_fixed_n",
            "streams": STREAM_NAMES,
            "rule": FREEZE_RULE,
            "REACH_RATE": sm.REACH_RATE,
            "CANDIDATES_DB": list(sm.CANDIDATES_DB),
            "engine": "nfxlms",
            "normalize": True,
            "delta": nfxlms.DELTA,
            "mu_tilde_global": mu_global,
            "git_head": head,
            "date": datetime.datetime.now().isoformat(timespec="seconds"),
            "note": FREEZE_LINE,
        }
        with open(os.path.join(OUT_DIR, "frozen_threshold.json"), "w", encoding="utf-8") as f:
            json.dump(frozen, f, indent=2)
        label = "used for the freeze"
        log(f"FROZEN: {choice}")
    else:
        reach_rates = ({thr: reach_counts[thr] / n_tf_bnd for thr in sm.CANDIDATES_DB}
                       if n_tf_bnd else {thr: None for thr in sm.CANDIDATES_DB})
        label = "not used"
        log(f"NOT FROZEN: {n_div} of {n_runs} runs diverged")
    log(f"Table 2 - reach rates, tuned_fixed_n ({label}); boundaries counted: {n_tf_bnd} "
        f"(streams completed: {len(tf_done)})")
    reach_rows = []
    for thr in sm.CANDIDATES_DB:
        log(f"  {thr:2d} dB  {reach_counts[thr]:2d} / {n_tf_bnd}  rate {fmt(reach_rates[thr], 3)}")
        reach_rows.append({"thr_db": thr, "count": reach_counts[thr], "n_boundaries": n_tf_bnd,
                           "rate": reach_rates[thr], "status": label})
    csv_write(os.path.join(OUT_DIR, "reach_rates.csv"),
              ["thr_db", "count", "n_boundaries", "rate", "status"], reach_rows)

    # ------------------------------------------------------------------ STEP 3
    log("")
    log("=" * 78)
    log("STEP 3 - descriptive tables (decide nothing)")
    log("=" * 78)
    tables = {}

    # Table 3
    if frozen is not None and frozen["choose_threshold_return"][0] == "threshold":
        thr3 = frozen["choose_threshold_return"][1]
        lab3 = f"at the frozen threshold {thr3} dB"
    elif frozen is not None:
        thr3 = FALLBACK_THR_DB
        lab3 = f"frozen mode is early_nr (no threshold); times shown at {thr3} dB, descriptive only"
    else:
        thr3 = FALLBACK_THR_DB
        lab3 = f"NOT FROZEN; times shown at {thr3} dB, descriptive only"
    log(f"Table 3 - tuned_fixed_n per new class, {lab3} (streams completed: {len(tf_done)})")
    log(f"  {'class':16s} reached  median_ms  mean_early_nr_dB (n)")
    t3 = {}
    for c in CLASSES:
        times, early, nb = [], [], 0
        for r in tf_done:
            for b in r["runs"]["tuned_fixed_n"]["eval"]["boundaries"]:
                if b["new_class"] != c:
                    continue
                nb += 1
                sp = [s for s in b["time_to_threshold"] if s["thr_db"] == thr3][0]
                if sp["time_ms"] is not None:
                    times.append(sp["time_ms"])
                if b["early_nr"] is not None:
                    early.append(b["early_nr"])
        med = float(np.median(times)) if times else None
        me = float(np.mean(early)) if early else None
        t3[c] = {"n_boundaries": nb, "reached": len(times), "median_ms": med,
                 "mean_early_nr_db": me, "n_early": len(early)}
        log(f"  {c:16s} {len(times):2d} / {nb}  {fmt(med, 1):>9s}  {fmt(me):>8s} ({len(early)})")
    tables["table3"] = {"label": lab3, "thr_db": thr3, "per_class": t3}

    # Table 4
    log("Table 4 - mean segment NR (dB) by mu~ used (rows, fixed_<class>_n) x true segment "
        "class (cols); first segment from 16240; cell count in ()")
    log("  " + " " * 22 + "".join(f"{c[:12]:>17s}" for c in CLASSES))
    t4 = {}
    for mc in CLASSES:
        run = f"fixed_{mc}_n"
        cells = {c: [] for c in CLASSES}
        for r in results:
            rr = r["runs"][run]
            if rr["status"] != "completed":
                continue
            for cls, v in zip(rr["eval"]["segment_classes"], rr["eval"]["segment_nr"]):
                if v is not None:
                    cells[cls].append(v)
        t4[mc] = {c: {"mean": float(np.mean(v)) if v else None, "n": len(v)} for c, v in cells.items()}
        log(f"  mu~ {mc:18s}" + "".join(
            f"{fmt(t4[mc][c]['mean']):>12s} ({t4[mc][c]['n']:2d})" for c in CLASSES))
    tables["table4"] = t4

    # Table 5
    both = [r for r in results if r["runs"]["true_class_n"]["status"] == "completed"
            and r["runs"]["tuned_fixed_n"]["status"] == "completed"]
    nr_a, nr_b = [], []
    for r in both:
        nr_a += r["runs"]["true_class_n"]["eval"]["segment_nr"]
        nr_b += r["runs"]["tuned_fixed_n"]["eval"]["segment_nr"]
    sd = sm.segment_differences(nr_a, nr_b)
    log(f"Table 5 - segment_differences(true_class_n, tuned_fixed_n), calibration data, not a "
        f"result; streams both completed: {len(both)} {[r['name'] for r in both]}")
    log(f"  n_pairs={sd['n_pairs']} n_skipped={sd['n_skipped']} mean_diff={fmt(sd['mean_diff'], 3)} "
        f"median_diff={fmt(sd['median_diff'], 3)} better={sd['n_better']} "
        f"within={sd['n_within']} worse={sd['n_worse']} (margin {sm.DIFF_MARGIN_DB} dB)")
    tables["table5"] = {"streams": [r["name"] for r in both], **sd}

    # Table 6
    log("Table 6 - whole-stream NR from 1.015 s (completed runs only) and worse_than_off "
        "share_negative")
    log(f"  {'run':26s} n  mean_NR_dB  std_NR_dB  mean_share_negative")
    t6 = {}
    for run in RUN_NAMES:
        done = [r for r in results if r["runs"][run]["status"] == "completed"]
        nrs = [r["runs"][run]["whole_stream_nr_db"] for r in done]
        shares = [r["runs"][run]["eval"]["worse_than_off"]["share_negative"] for r in done]
        shares_v = [s for s in shares if s is not None]
        t6[run] = {"n": len(done), "streams": [r["name"] for r in done],
                   "mean_nr_db": float(np.mean(nrs)) if nrs else None,
                   "std_nr_db": float(np.std(nrs, ddof=1)) if len(nrs) > 1 else None,
                   "mean_share_negative": float(np.mean(shares_v)) if shares_v else None,
                   "n_share": len(shares_v)}
        log(f"  {run:26s} {len(done):2d} {fmt(t6[run]['mean_nr_db']):>10s} "
            f"{fmt(t6[run]['std_nr_db']):>10s} {fmt(t6[run]['mean_share_negative'], 4):>12s} "
            f"(n={len(shares_v)})")
    tables["table6"] = t6

    # Table 7
    with open(P07A_RUNS, "r", encoding="utf-8", newline="") as f:
        p07a = [row for row in csv.DictReader(f) if row["run"] == "tuned_fixed"]
    p07a_done = [row for row in p07a if row["status"] == "completed"]
    p07a_mean = (float(np.mean([float(row["whole_stream_nr_db"]) for row in p07a_done]))
                 if p07a_done else None)
    log(f"Table 7 - reference, P07a stream_runs.csv (read only): plain tuned_fixed completed "
        f"{len(p07a_done)}/{len(p07a)}, mean whole-stream NR {fmt(p07a_mean)} dB on those "
        f"{len(p07a_done)} {[row['stream'] for row in p07a_done]}")
    tables["table7_p07a"] = {"n_rows": len(p07a), "n_completed": len(p07a_done),
                             "streams": [row["stream"] for row in p07a_done],
                             "mean_whole_stream_nr_db": p07a_mean}

    # ---------------------------------------------------------------- OUTPUTS
    run_rows, bnd_rows = [], []
    for r in results:
        for run in RUN_NAMES:
            rr = r["runs"][run]
            ev = rr["eval"]
            run_rows.append({
                "stream": r["name"], "run": run, "status": rr["status"], "n": rr["n"],
                "n_done": rr["n_done"], "mu_start": rr["mu_start"],
                "n_mu_changes": rr["n_mu_changes"],
                "divergence_sample": None if rr["divergence"] is None else rr["divergence"]["sample"],
                "whole_stream_nr_db": rr["whole_stream_nr_db"],
                "startup_nr_db": None if ev is None else ev["startup_nr"],
                "share_negative": None if ev is None else ev["worse_than_off"]["share_negative"],
            })
            if ev is None:
                continue
            for i, b in enumerate(ev["boundaries"]):
                row = {"stream": r["name"], "boundary_index": i, "sample": b["boundary"],
                       "previous_class": r["seg_classes"][i], "new_class": b["new_class"],
                       "run": run, "early_nr_db": b["early_nr"]}
                for sp in b["time_to_threshold"]:
                    row[f"time_ms_{sp['thr_db']}dB"] = sp["time_ms"]
                bnd_rows.append(row)
    csv_write(os.path.join(OUT_DIR, "runs.csv"),
              ["stream", "run", "status", "n", "n_done", "mu_start", "n_mu_changes",
               "divergence_sample", "whole_stream_nr_db", "startup_nr_db", "share_negative"],
              run_rows)
    csv_write(os.path.join(OUT_DIR, "boundaries.csv"),
              ["stream", "boundary_index", "sample", "previous_class", "new_class", "run",
               "early_nr_db"] + [f"time_ms_{t}dB" for t in sm.CANDIDATES_DB], bnd_rows)
    csv_write(os.path.join(OUT_DIR, "divergences.csv"),
              ["stream", "run", "sample", "time_s", "segment_index", "segment_class",
               "segment_start_sample", "samples_since_segment_start", "mu_tilde_in_use",
               "last_mu_change_sample", "samples_since_last_mu_change", "since_reference",
               "abs_e", "reason"], divs)
    log("")
    log(f"rows written: runs.csv {len(run_rows)}, boundaries.csv {len(bnd_rows)}, "
        f"divergences.csv {len(divs)}, reach_rates.csv {len(reach_rows)}")

    metrics = {
        "task": "P10", "engine": "nfxlms", "normalize": True, "delta": nfxlms.DELTA,
        "git_head": head, "mu_tilde_table": mu_table, "mu_tilde_global": mu_global,
        "streams": {r["name"]: {"n": r["n"], "boundaries": r["boundaries"],
                                "seg_classes": r["seg_classes"], "secs": r["secs"],
                                "startup_identity": r["ident"], "runs": r["runs"]}
                    for r in results},
        "divergence_counts": {k: len(v) for k, v in div_per_run.items()},
        "n_runs": n_runs, "n_diverged": n_div, "all_completed": all_done,
        "reach": {"status": label, "counts": {str(k): v for k, v in reach_counts.items()},
                  "n_boundaries": n_tf_bnd,
                  "rates": {str(k): v for k, v in reach_rates.items()}},
        "frozen": frozen, "tables": tables,
    }
    with open(os.path.join(OUT_DIR, "calib_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1)

    # ------------------------------------------------------------------ STEP 4
    log("")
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
    with open(os.path.join(OUT_DIR, "hash_check.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    for s in lines:
        log(s)
    log(f"classifier_runtime imported: {'classifier_runtime' in sys.modules}; "
        f"calibrate imported: {'calibrate' in sys.modules}")
    log(f"run time: {time.perf_counter() - t_start:.1f} s (wall clock, whole script)")
    write_report()


if __name__ == "__main__":
    main()
