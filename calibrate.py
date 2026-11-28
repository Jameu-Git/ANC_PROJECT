"""
calibrate.py
------------
P07: calibration run on the 10 calibration streams (streams_calib/, folds 1-8).

(1) Speed threshold: the tuned global mu run (tuned_fixed) on CAL_00..CAL_09,
    reach rate per candidate over the 40 boundaries, stream_metrics.choose_threshold
    called once, result frozen in results/pipeline/p07_calibration/frozen_threshold.json.
(2) Stability check (descriptive only): true_class run and each table mu held fixed.

No classifier: classifier_runtime is not imported; the mu table is read directly
from results/optuna/optimal_params.json. The test streams (streams/) are never
loaded, only hashed. pipeline.py and stream_metrics.py are imported, not changed.

Spec: FYDP_Thesis_Reference_Document_V10.md Section 15.11 (decisions 6-8).
Run: D:\\Anaconda3\\envs\\anc_env\\python.exe calibrate.py
"""

import csv
import datetime
import hashlib
import inspect
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

import pipeline
import stream_metrics as sm
from stream_utils import load_stream

OUT_DIR = os.path.join("results", "pipeline", "p07_calibration")
CALIB_DIR = "streams_calib"
STREAM_NAMES = [f"CAL_{i:02d}" for i in range(10)]
CLASSES = ["air_conditioner", "engine_idling", "jackhammer", "siren", "street_music"]
MU_PARAMS_PATH = os.path.join("results", "optuna", "optimal_params.json")

EXPECTED_MU = {
    "air_conditioner": 0.03402584646976291,
    "engine_idling": 0.014035680695928343,
    "jackhammer": 0.06245446210070417,
    "siren": 0.02751804496272084,
    "street_music": 0.0032197691575725365,
}
EXPECTED_MU_GLOBAL = 0.016242004498666092

HASH_DIRS = ["streams", "streams_calib", os.path.join("models", "final"),
             os.path.join("results", "optuna"), os.path.join("results", "optuna_global")]
HASH_FILES = ["pipeline.py", "stream_metrics.py", "stream_utils.py", "baseline_fxlms.py"]

RUN_NAMES = ["tuned_fixed", "true_class"] + [f"fixed_{c}" for c in CLASSES]

_LOG = []


def log(*args):
    s = " ".join(str(a) for a in args)
    print(s, flush=True)
    _LOG.append(s)


def stop(msg):
    log(f"STOP: {msg}")
    _write_report()
    sys.exit(1)


def _write_report():
    with open(os.path.join(OUT_DIR, "report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(_LOG) + "\n")


def fmt(v, nd=2):
    if v is None:
        return "None"
    if isinstance(v, float) and not math.isfinite(v):
        return str(v)
    return f"{v:.{nd}f}"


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
# STEP 0
# =============================================================================
def step0():
    log("=" * 78)
    log("STEP 0 - protection and inputs")
    log("=" * 78)
    hb = protected_hashes()
    with open(os.path.join(OUT_DIR, "hashes_before.json"), "w", encoding="utf-8") as f:
        json.dump(hb, f, indent=2)
    per_dir = {d.replace("\\", "/"): sum(1 for k in hb if k.startswith(d.replace("\\", "/") + "/"))
               for d in HASH_DIRS}
    log(f"hashes recorded: {len(hb)} files  {per_dir}  + {len(HASH_FILES)} code files")
    head = git_head()
    log(f"git rev-parse HEAD: {head}")

    # pipeline.py facts, with line numbers taken from the source itself
    src = inspect.getsource(pipeline).splitlines()
    log("pipeline.py facts:")
    for fn in (pipeline.simulate, pipeline.schedule_fixed, pipeline.schedule_true_class,
               pipeline.run_all):
        line = inspect.getsourcelines(fn)[1]
        log(f"  L{line}: def {fn.__name__}{inspect.signature(fn)}")
    for i, s in enumerate(src, 1):
        st = s.strip()
        if st.startswith("return {\"e\": e") or "d_all = np.convolve(x, P" in st \
                or st.startswith("class FxLMSDiverged") or st.startswith("self.") \
                or "e_partial=e[: n + 1]" in st:
            log(f"  L{i}: {st}")

    # mu values
    with open(MU_PARAMS_PATH, "r", encoding="utf-8") as f:
        params = json.load(f)
    mu_table = {c: float(params[c]["optimal_mu"]) for c in CLASSES}
    mu_global = pipeline.load_mu_global()
    log("mu values (label order), exact float equality with V10 16.5:")
    ok = True
    for c in CLASSES:
        eq = mu_table[c] == EXPECTED_MU[c]
        ok &= eq
        log(f"  {c:16s} {mu_table[c]!r:24s} {'OK' if eq else 'MISMATCH'}")
    eq = mu_global == EXPECTED_MU_GLOBAL
    ok &= eq
    log(f"  {'mu_global':16s} {mu_global!r:24s} {'OK' if eq else 'MISMATCH'}")
    if not ok:
        stop("mu mismatch")
    log(f"mu check: 6/6 equal")
    return hb, head, mu_table, mu_global


# =============================================================================
# STEP 1
# =============================================================================
def last_mu_change(mu_arr, s):
    """Index of the last i in [1, s] with mu_arr[i] != mu_arr[i-1]; None if none."""
    ch = np.flatnonzero(mu_arr[1:s + 1] != mu_arr[:s])
    return None if len(ch) == 0 else int(ch[-1] + 1)


def step1(mu_table, mu_global):
    log("")
    log("=" * 78)
    log("STEP 1 - runs (7 per stream x 10 streams)")
    log("=" * 78)
    runs = [("tuned_fixed", "fixed", {"mu": mu_global}),
            ("true_class", "true_class", {})]
    runs += [(f"fixed_{c}", "fixed", {"mu": mu_table[c]}) for c in CLASSES]
    assert [r[0] for r in runs] == RUN_NAMES

    metrics, rows_runs, divergences, streams = {}, [], [], {}
    n_identity, n_sched_checked = 0, 0
    for name in STREAM_NAMES:
        st = load_stream(name, CALIB_DIR)
        assert st["name"].startswith("CAL_"), st["name"]
        assert st["sr"] == pipeline.SR, st["sr"]
        assert st["class_names"] == CLASSES, st["class_names"]
        x = st["audio"]
        n = len(x)
        boundaries = [int(b) for b in st["boundaries_samples"]]
        seg_classes = [g["class"] for g in st["segments"]]
        assert len(seg_classes) == len(boundaries) + 1
        streams[name] = {"n": n, "boundaries": boundaries, "seg_classes": seg_classes}

        t0 = time.perf_counter()
        res = pipeline.run_all(x, runs, None, mu_table, mu_global,
                               boundaries=boundaries, seg_classes=seg_classes)
        dt = time.perf_counter() - t0
        d = res["tuned_fixed"]["d_all"]

        # schedule sanity (mu actually used)
        seg_idx = np.searchsorted(boundaries, np.arange(n), side="right")
        exp_tc = np.array([mu_table[seg_classes[i]] for i in seg_idx], dtype=np.float64)
        exp_tc[:sm.START] = mu_global
        assert np.array_equal(res["true_class"]["mu_arr"], exp_tc), name
        assert np.all(res["tuned_fixed"]["mu_arr"] == mu_global), name
        for c in CLASSES:
            assert np.all(res[f"fixed_{c}"]["mu_arr"] == mu_table[c]), (name, c)
        n_sched_checked += 1

        metrics[name] = {}
        status_line = []
        for run in RUN_NAMES:
            r = res[run]
            e = r["e"]
            assert r["d_all"] is d
            m = sm.evaluate_run(d, e, boundaries, n, seg_classes)
            metrics[name][run] = m
            completed = r["status"] == "completed"
            assert completed == m["completed"], (name, run)
            whole = sm.nr_db(d, e, sm.START, n) if completed else None
            div_sample = None
            if not completed:
                dv = r["divergence"]
                s = dv["sample"]
                div_sample = s
                lc = last_mu_change(r["mu_arr"], s)
                if lc != dv["last_swap_applied"] and run == "true_class":
                    log(f"  NOTE {name} {run}: mu_arr last change {lc} != swap log {dv['last_swap_applied']}")
                since = s - (lc if lc is not None else 0)
                divergences.append({
                    "stream": name, "run": run, "sample": s, "time_s": s / pipeline.SR,
                    "segment_index": dv["segment_index"], "true_class": dv["true_class"],
                    "mu_in_use": dv["mu_in_use"],
                    "last_mu_change_sample": lc,
                    "samples_since_last_mu_change": since,
                    "ms_since_last_mu_change": since * 1000.0 / pipeline.SR,
                    "since_reference": "last mu change" if lc is not None else "sample 0 (no mu change)",
                    "abs_e": dv["abs_e"], "reason": dv["reason"],
                })
                status_line.append(f"{run}=DIV@{s}")
            rows_runs.append({"stream": name, "run": run, "completed": completed,
                              "n_done": len(e), "divergence_sample": div_sample,
                              "whole_stream_nr_db": whole})
        # start-up identity: tuned_fixed vs true_class on [0, START)
        e_tf, e_tc = res["tuned_fixed"]["e"], res["true_class"]["e"]
        same = (len(e_tf) >= sm.START and len(e_tc) >= sm.START
                and np.array_equal(e_tf[:sm.START], e_tc[:sm.START]))
        if not same:
            stop(f"start-up identity failed on {name}")
        n_identity += 1
        n_div = sum(1 for run in RUN_NAMES if res[run]["status"] != "completed")
        log(f"{name}: n={n} boundaries={boundaries} classes={[c[:5] for c in seg_classes]} "
            f"diverged={n_div}/7 {' '.join(status_line)} ({dt:.1f} s)")
        del res

    log(f"schedule check (mu_arr as specified, all 7 runs): {n_sched_checked}/10 streams")
    log(f"start-up identity tuned_fixed vs true_class on [0, {sm.START}): "
        f"{n_identity}/{len(STREAM_NAMES)} streams np.array_equal")
    return metrics, rows_runs, divergences, streams


# =============================================================================
# STEP 2
# =============================================================================
def step2(metrics, head):
    log("")
    log("=" * 78)
    log("STEP 2 - threshold calibration (tuned_fixed only)")
    log("=" * 78)
    bnds = [(s, b) for s in STREAM_NAMES for b in metrics[s]["tuned_fixed"]["boundaries"]]
    total = len(bnds)
    if total != 40:
        stop(f"expected 40 boundaries, got {total}")
    reached = {}
    not_eval = 0
    for s, b in bnds:
        if any(t["stopped_by_divergence"] or t["n_checks"] == 0 for t in b["time_to_threshold"]) \
                and not metrics[s]["tuned_fixed"]["completed"]:
            not_eval += 1
    for thr in sm.CANDIDATES_DB:
        cnt = 0
        for s, b in bnds:
            t = [q for q in b["time_to_threshold"] if q["thr_db"] == thr]
            assert len(t) == 1
            if t[0]["time_samples"] is not None:
                cnt += 1
        reached[thr] = cnt
    reach_rates = {thr: reached[thr] / total for thr in sm.CANDIDATES_DB}
    log(f"boundaries checked: {total}; affected by tuned_fixed divergence: {not_eval} "
        f"(counted as not reached)")
    log(f"{'thr_dB':>6} {'reached':>8} {'total':>6} {'rate':>6}")
    for thr in sm.CANDIDATES_DB:
        log(f"{thr:>6} {reached[thr]:>8} {total:>6} {reach_rates[thr]:>6.3f}")

    choice = sm.choose_threshold(reach_rates)   # called exactly once
    log(f"choose_threshold -> {choice!r}")
    frozen = {
        "choose_threshold_return": list(choice),
        "reach_rates": {str(thr): {"reached": reached[thr], "total": total,
                                   "fraction": reach_rates[thr]} for thr in sm.CANDIDATES_DB},
        "rule": ("highest candidate with reach rate >= 0.80 over the 40 calibration "
                 "boundaries, not-evaluated counted as not reached; early_nr if 3 dB < 0.80"),
        "run": "tuned_fixed (mu_global from sample 0) on streams_calib CAL_00..CAL_09",
        "git_head": head,
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "note": "frozen before any test-stream run; never changed afterwards",
    }
    with open(os.path.join(OUT_DIR, "frozen_threshold.json"), "w", encoding="utf-8") as f:
        json.dump(frozen, f, indent=2)
    with open(os.path.join(OUT_DIR, "reach_rates.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["thr_db", "reached", "total", "fraction"])
        for thr in sm.CANDIDATES_DB:
            w.writerow([thr, reached[thr], total, reach_rates[thr]])
    log(f"FROZEN: {choice[0]} {choice[1]}" if choice[0] == "threshold" else f"FROZEN: {choice!r}")

    # descriptive
    log("")
    log("descriptive (tuned_fixed; does not affect the choice):")
    if choice[0] == "threshold":
        thr = choice[1]
        log(f"  at {thr} dB, per new class: reached/n, median time ms over reached")
    else:
        thr = None
    for c in CLASSES:
        bs = [(s, b) for s, b in bnds if b["new_class"] == c]
        en = [b["early_nr"] for s, b in bs if b["early_nr"] is not None]
        mean_en = float(np.mean(en)) if en else None
        line = f"  {c:16s} n={len(bs)}"
        if thr is not None:
            ts = [q["time_ms"] for s, b in bs for q in b["time_to_threshold"]
                  if q["thr_db"] == thr and q["time_ms"] is not None]
            med = float(np.median(ts)) if ts else None
            line += f"  reached {len(ts)}/{len(bs)}  median {fmt(med, 1)} ms"
        line += f"  mean early NR {fmt(mean_en)} dB (n={len(en)})"
        log(line)
    return choice


# =============================================================================
# STEP 3
# =============================================================================
def step3(metrics, divergences):
    log("")
    log("=" * 78)
    log("STEP 3 - stability summary (descriptive)")
    log("=" * 78)
    log(f"{'run':24s} {'diverged/10':>11}  classes at failing samples")
    for run in RUN_NAMES:
        dv = [d for d in divergences if d["run"] == run]
        cls = ", ".join(f"{d['stream']}:{d['true_class']}" for d in dv)
        log(f"{run:24s} {len(dv):>6}/10    {cls}")

    log("")
    log(f"divergence list ({len(divergences)} cases, sorted by run):")
    order = {r: i for i, r in enumerate(RUN_NAMES)}
    for d in sorted(divergences, key=lambda d: (order[d["run"]], d["stream"])):
        lc = d["last_mu_change_sample"]
        log(f"  {d['run']:22s} {d['stream']} s={d['sample']} t={d['time_s']:.4f}s "
            f"seg={d['segment_index']} {d['true_class']} mu={d['mu_in_use']:.6g} "
            f"since={d['ms_since_last_mu_change']:.1f}ms "
            f"({'from ' + str(lc) if lc is not None else 'from 0'}) "
            f"|e|={fmt(d['abs_e'])} {d['reason']}")

    log("")
    log("mean segment NR (dB) by mu used (rows) x true segment class (cols), completed streams only")
    log("  first segment = [16240, b0) as in segment_nr; cell = mean (n segments)")
    hdr = f"{'mu used':24s}" + "".join(f"{c[:14]:>17}" for c in CLASSES) + "  streams"
    log(hdr)
    table = {}

    def row_for(run):
        cells = {c: [] for c in CLASSES}
        n_comp = 0
        for s in STREAM_NAMES:
            m = metrics[s][run]
            if not m["completed"]:
                continue
            n_comp += 1
            for v, c in zip(m["segment_nr"], m["segment_classes"]):
                cells[c].append(v)
        out = {c: (float(np.mean(v)) if v else None, len(v)) for c, v in cells.items()}
        return out, n_comp

    for run in [f"fixed_{c}" for c in CLASSES] + ["tuned_fixed"]:
        out, n_comp = row_for(run)
        table[run] = {c: {"mean_nr_db": out[c][0], "n": out[c][1]} for c in CLASSES}
        table[run]["n_streams_completed"] = n_comp
        label = run if run != "tuned_fixed" else "tuned_fixed (ref row)"
        log(f"{label:24s}" + "".join(f"{fmt(out[c][0]):>11} ({out[c][1]:>2})" for c in CLASSES)
            + f"  {n_comp}/10")

    log("")
    both = [s for s in STREAM_NAMES
            if metrics[s]["true_class"]["completed"] and metrics[s]["tuned_fixed"]["completed"]]
    a = [v for s in both for v in metrics[s]["true_class"]["segment_nr"]]
    b = [v for s in both for v in metrics[s]["tuned_fixed"]["segment_nr"]]
    sd = sm.segment_differences(a, b)
    log(f"true_class - tuned_fixed segment differences (calibration data, not a result), "
        f"streams both completed: {len(both)}/10 {both}")
    log(f"  n_pairs={sd['n_pairs']} n_skipped={sd['n_skipped']} mean={fmt(sd['mean_diff'], 3)} dB "
        f"median={fmt(sd['median_diff'], 3)} dB  better>0.5: {sd['n_better']}  "
        f"within: {sd['n_within']}  worse<-0.5: {sd['n_worse']}")

    log("")
    log("worse_than_off share_negative, mean over completed streams:")
    wto = {}
    for run in RUN_NAMES:
        vals = [metrics[s][run]["worse_than_off"]["share_negative"] for s in STREAM_NAMES
                if metrics[s][run]["completed"]]
        vals = [v for v in vals if v is not None]
        mv = float(np.mean(vals)) if vals else None
        wto[run] = {"mean_share_negative": mv, "n_streams": len(vals)}
        log(f"  {run:22s} {fmt(mv, 4)} (n={len(vals)} streams)")
    return {"fixed_mu_table": table, "true_vs_tuned": {"streams": both, **sd},
            "worse_than_off": wto}


# =============================================================================
# OUTPUT FILES
# =============================================================================
def write_outputs(metrics, rows_runs, divergences, streams, summary):
    with open(os.path.join(OUT_DIR, "calib_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics, "summary_step3": summary}, f, indent=1)
    with open(os.path.join(OUT_DIR, "runs.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["stream", "run", "completed", "n_done", "divergence_sample",
                    "whole_stream_nr_db"])
        for r in rows_runs:
            w.writerow([r["stream"], r["run"], r["completed"], r["n_done"],
                        "" if r["divergence_sample"] is None else r["divergence_sample"],
                        "" if r["whole_stream_nr_db"] is None else r["whole_stream_nr_db"]])
    with open(os.path.join(OUT_DIR, "boundaries.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["stream", "boundary_index", "sample", "previous_class", "new_class", "run",
                    "early_nr_db"] + [f"time_ms_{t}dB" for t in sm.CANDIDATES_DB])
        for s in STREAM_NAMES:
            sc = streams[s]["seg_classes"]
            for run in RUN_NAMES:
                for i, b in enumerate(metrics[s][run]["boundaries"]):
                    assert b["boundary"] == streams[s]["boundaries"][i]
                    times = {q["thr_db"]: q["time_ms"] for q in b["time_to_threshold"]}
                    w.writerow([s, i, b["boundary"], sc[i], sc[i + 1], run,
                                "" if b["early_nr"] is None else b["early_nr"]]
                               + ["" if times[t] is None else times[t] for t in sm.CANDIDATES_DB])
    fields = ["stream", "run", "sample", "time_s", "segment_index", "true_class", "mu_in_use",
              "last_mu_change_sample", "samples_since_last_mu_change",
              "ms_since_last_mu_change", "since_reference", "abs_e", "reason"]
    order = {r: i for i, r in enumerate(RUN_NAMES)}
    with open(os.path.join(OUT_DIR, "divergences.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for d in sorted(divergences, key=lambda d: (order[d["run"]], d["stream"])):
            w.writerow({k: ("" if d[k] is None else d[k]) for k in fields})


# =============================================================================
# STEP 4
# =============================================================================
def step4(hb):
    log("")
    log("=" * 78)
    log("STEP 4 - protection check")
    log("=" * 78)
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
    return ok


def main():
    if os.path.exists(OUT_DIR):
        print(f"STOP: {OUT_DIR} already exists (new folder expected)")
        sys.exit(1)
    os.makedirs(OUT_DIR)
    t_start = time.perf_counter()
    log(f"P07 calibrate.py  started {datetime.datetime.now().isoformat(timespec='seconds')}")
    log(f"python {sys.executable}  numpy {np.__version__}")
    log(f"stream_metrics: START={sm.START} CANDIDATES_DB={sm.CANDIDATES_DB} REACH_RATE={sm.REACH_RATE}")
    assert "classifier_runtime" not in sys.modules

    hb, head, mu_table, mu_global = step0()
    metrics, rows_runs, divergences, streams = step1(mu_table, mu_global)
    step2(metrics, head)
    summary = step3(metrics, divergences)
    write_outputs(metrics, rows_runs, divergences, streams, summary)
    ok = step4(hb)
    assert "classifier_runtime" not in sys.modules
    log("")
    log(f"run time: {time.perf_counter() - t_start:.1f} s (wall clock, whole script)")
    _write_report()
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
