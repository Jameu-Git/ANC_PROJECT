"""
stability_diagnostic.py
-----------------------
P07a: stability diagnostic (measurement only). Completes the calibration runs
that P07 stopped on and measures what goes with FxLMS divergence. Chooses,
freezes and fixes nothing.

Part A  calibration streams CAL_00..CAL_09, 7 runs each, to the end or divergence
Part B  the 50 calibration source clips alone (empty filter), 6 constant mu values
Part C  the 50 mu-tuning files at 4 s (uncapped load), 6 constant mu values
Part D  levels (RMS of x) of tuning files, calibration clips, test segments (manifest)

No classifier (classifier_runtime is not imported, compute_predictions is not
called). No test-stream audio is loaded: only streams/manifest.json is read.
stream_metrics.choose_threshold is not called. Only pipeline.FxLMSDiverged is
caught; any other exception stops the script.

Run: D:\\Anaconda3\\envs\\anc_env\\python.exe stability_diagnostic.py
Outputs: results/pipeline/p07a_stability/
"""

import csv
import datetime
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import pipeline
import stream_metrics as sm
from stream_utils import load_stream
from build_streams import CSV_PATH, STATS_PATH, clip_path
from calibrate import EXPECTED_MU, EXPECTED_MU_GLOBAL, HASH_DIRS, HASH_FILES, \
    protected_hashes, git_head

OUT_DIR = os.path.join("results", "pipeline", "p07a_stability")
P07_DIR = os.path.join("results", "pipeline", "p07_calibration")
CALIB_DIR = "streams_calib"
CALIB_MANIFEST = os.path.join(CALIB_DIR, "manifest.json")
TEST_MANIFEST = os.path.join("streams", "manifest.json")
MU_PARAMS_PATH = os.path.join("results", "optuna", "optimal_params.json")

STREAM_NAMES = [f"CAL_{i:02d}" for i in range(10)]
CLASSES = ["air_conditioner", "engine_idling", "jackhammer", "siren", "street_music"]
RUN_NAMES = ["tuned_fixed", "true_class"] + [f"fixed_{c}" for c in CLASSES]
MU_NAMES = CLASSES + ["mu_global"]          # 6 constant mu values for Parts B and C

SR = 16000
SEG = 64000                                 # 4.0 s
HALF = 32000                                # 2.0 s
PRE = 1600                                  # 100 ms before the failing sample
ANCHOR_FILE = "36263-9-0-13.wav"
ANCHOR_P03_SAMPLE = 184
BINS = [(0.0, 0.03, "<0.03"), (0.03, 0.1, "0.03-0.1"), (0.1, 0.2, "0.1-0.2"),
        (0.2, math.inf, ">=0.2")]
P07_CAL00 = {"tuned_fixed": 96646, "true_class": 17021, "fixed_air_conditioner": 384,
             "fixed_jackhammer": 216, "fixed_siren": 416}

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


def fmt(v, nd=4):
    if v is None:
        return "-"
    if isinstance(v, float) and not math.isfinite(v):
        return str(v)
    return f"{v:.{nd}f}"


def rms(a):
    a = np.asarray(a, dtype=np.float64)
    return float(np.sqrt(np.mean(a ** 2))) if len(a) else None


def rms4_from_halves(r02, r24):
    """RMS over 4 s from the two 2 s RMS values (equal-length halves)."""
    return float(math.sqrt((r02 ** 2 + r24 ** 2) / 2.0))


def bin_of(v):
    for lo, hi, name in BINS:
        if lo <= v < hi:
            return name
    raise ValueError(v)


def csv_write(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})


# =============================================================================
# WORKERS (top level, for Windows spawn)
# =============================================================================
def last_mu_change(mu_arr, s):
    """Last i in [1, s] with mu_arr[i] != mu_arr[i-1]; None if none."""
    ch = np.flatnonzero(mu_arr[1:s + 1] != mu_arr[:s])
    return None if len(ch) == 0 else int(ch[-1] + 1)


def stream_worker(name, mu_table, mu_global, manifest_segments):
    t0 = time.perf_counter()
    st = load_stream(name, CALIB_DIR)
    assert st["sr"] == SR and st["class_names"] == CLASSES, name
    x = st["audio"]
    n = len(x)
    boundaries = [int(b) for b in st["boundaries_samples"]]
    seg_classes = [g["class"] for g in st["segments"]]
    assert [g["file"] for g in st["segments"]] == [g["file"] for g in manifest_segments], name
    assert sm.START == 16240
    runs = [("tuned_fixed", "fixed", {"mu": mu_global}),
            ("true_class", "true_class", {"start": 16240})]
    runs += [(f"fixed_{c}", "fixed", {"mu": mu_table[c]}) for c in CLASSES]
    res = pipeline.run_all(x, runs, None, mu_table, mu_global,
                           boundaries=boundaries, seg_classes=seg_classes)
    d = res["tuned_fixed"]["d_all"]
    seg_starts = [0] + boundaries

    rows, divs = [], []
    for run in RUN_NAMES:
        r = res[run]
        assert r["d_all"] is d
        e = r["e"]
        completed = r["status"] == "completed"
        row = {"stream": name, "run": run, "status": r["status"], "n": n, "n_done": len(e),
               "divergence_sample": None, "whole_stream_nr_db": None}
        if completed:
            assert len(e) == n
            row["whole_stream_nr_db"] = sm.nr_db(d, e, sm.START, n)
        else:
            dv = r["divergence"]
            s = dv["sample"]
            assert len(e) == s + 1
            row["divergence_sample"] = s
            seg = int(np.searchsorted(boundaries, s, side="right"))
            assert seg == dv["segment_index"]
            g = manifest_segments[seg]
            lc = last_mu_change(r["mu_arr"], s)
            since_mu = s - (lc if lc is not None else 0)
            a = max(0, s - PRE)
            divs.append({
                "stream": name, "run": run, "sample": s, "time_s": s / SR,
                "segment_index": seg, "true_class": seg_classes[seg],
                "segment_file": g["file"], "segment_fold": g["fold"],
                "segment_start_sample": seg_starts[seg],
                "samples_since_segment_start": s - seg_starts[seg],
                "ms_since_segment_start": (s - seg_starts[seg]) * 1000.0 / SR,
                "samples_since_stream_start_of_segment": s - g["stream_start"],
                "mu_in_use": float(r["mu_arr"][s]),
                "last_mu_change_sample": lc,
                "samples_since_last_mu_change": since_mu,
                "ms_since_last_mu_change": since_mu * 1000.0 / SR,
                "since_reference": "last mu change" if lc is not None else "sample 0 (no mu change)",
                "abs_e": dv["abs_e"], "reason": dv["reason"],
                "segment_rms_4s_manifest": rms4_from_halves(g["rms_0_2s"], g["rms_2_4s"]),
                "pre_window_start": a, "pre_window_len": s - a,
                "rms_x_pre": rms(x[a:s]), "rms_d_pre": rms(d[a:s]),
            })
        rows.append(row)
    e_tf, e_tc = res["tuned_fixed"]["e"], res["true_class"]["e"]
    ident = {
        "len_tf": len(e_tf), "len_tc": len(e_tc),
        "status_tf": res["tuned_fixed"]["status"], "status_tc": res["true_class"]["status"],
        "div_tf": None if res["tuned_fixed"]["divergence"] is None else res["tuned_fixed"]["divergence"]["sample"],
        "div_tc": None if res["true_class"]["divergence"] is None else res["true_class"]["divergence"]["sample"],
    }
    m = min(sm.START, len(e_tf), len(e_tc))
    ident["m"] = m
    ident["equal"] = bool(np.array_equal(e_tf[:m], e_tc[:m]))
    return {"name": name, "n": n, "boundaries": boundaries, "seg_classes": seg_classes,
            "rows": rows, "divs": divs, "ident": ident, "secs": time.perf_counter() - t0}


def run_mu_set(x, mus):
    """simulate at each constant mu; only FxLMSDiverged is caught."""
    out = {}
    for mname, mu in mus.items():
        try:
            pipeline.simulate(x, np.full(len(x), mu, dtype=np.float64))
        except pipeline.FxLMSDiverged as exc:
            out[mname] = {"diverged": True, "sample": exc.sample, "within_2s": exc.sample < HALF,
                          "abs_e": exc.abs_e, "reason": exc.reason}
        else:
            out[mname] = {"diverged": False, "sample": None, "within_2s": None,
                          "abs_e": None, "reason": None}
    return out


def clip_worker(kind, cls, fold, fname, mus, anchor_capped=False):
    import librosa
    t0 = time.perf_counter()
    path = clip_path(fold, fname)
    y, sr = librosa.load(path, sr=SR)
    assert sr == SR and y.dtype == np.float32, (fname, sr, y.dtype)
    full_len = len(y)
    if kind == "calib":
        assert full_len >= SEG, (fname, full_len)
    x = y[:min(full_len, SEG)].copy()
    rec = {"kind": kind, "class": cls, "fold": fold, "file": fname, "full_len": full_len,
           "n_used": len(x), "rms_0_2s": rms(x[:HALF]),
           "rms_2_4s": rms(x[HALF:]) if len(x) > HALF else None, "rms_0_4s": rms(x),
           "runs": run_mu_set(x, mus)}
    if anchor_capped:
        yc, _ = librosa.load(path, sr=SR, duration=2.0)
        rec["anchor_capped"] = {"n": len(yc),
                                "max_abs_diff_vs_uncapped_first_n": float(np.max(np.abs(
                                    yc.astype(np.float64) - y[:len(yc)].astype(np.float64)))),
                                "first_diff_sample": (int(np.flatnonzero(yc != y[:len(yc)])[0])
                                                      if np.any(yc != y[:len(yc)]) else None),
                                "runs": run_mu_set(yc, {"mu_global": mus["mu_global"]})}
    rec["secs"] = time.perf_counter() - t0
    return rec


# =============================================================================
# MAIN
# =============================================================================
def load_mus():
    with open(MU_PARAMS_PATH, "r", encoding="utf-8") as f:
        params = json.load(f)
    mu_table = {c: float(params[c]["optimal_mu"]) for c in CLASSES}
    mu_global = pipeline.load_mu_global()
    log("mu values (label order), exact float equality with V10 16.5:")
    ok = 0
    for c in CLASSES:
        eq = mu_table[c] == EXPECTED_MU[c]
        ok += eq
        log(f"  {c:16s} {mu_table[c]!r:24s} {'OK' if eq else 'MISMATCH'}")
    eq = mu_global == EXPECTED_MU_GLOBAL
    ok += eq
    log(f"  {'mu_global':16s} {mu_global!r:24s} {'OK' if eq else 'MISMATCH'}")
    if ok != 6:
        stop(f"mu mismatch ({ok}/6 equal)")
    log("mu check: 6/6 equal")
    return mu_table, mu_global


def summarize_clips(recs, label, log_split):
    """Divergence counts, level boundary and RMS bins per mu. Returns table rows."""
    log(f"--- {label}: divergence counts (clips diverged of {len(recs)}) ---")
    hdr = f"{'mu':16s} {'value':>10} {'div':>4} {'<2s':>4} {'2-4s':>5}  per class (ac/ei/jh/si/sm)"
    log(hdr)
    for m in MU_NAMES:
        dv = [r for r in recs if r["runs"][m]["diverged"]]
        w2 = sum(1 for r in dv if r["runs"][m]["within_2s"])
        pc = "/".join(str(sum(1 for r in dv if r["class"] == c)) for c in CLASSES)
        tot = "/".join(str(sum(1 for r in recs if r["class"] == c)) for c in CLASSES)
        log(f"{m:16s} {recs[0]['mu'][m]:>10.6f} {len(dv):>4} {w2:>4} {len(dv) - w2:>5}  {pc} of {tot}")
    log(f"--- {label}: level boundary per mu (4 s RMS of x{'; full length if shorter' if log_split else ''}) ---")
    log(f"{'mu':16s} {'min RMS diverged':>17} {'max RMS stable':>15} {'overlap':>8}   "
        + "  ".join(f"{b[2]:>9}" for b in BINS) + "   (diverged/n per bin)")
    for m in MU_NAMES:
        dv = [r["rms_0_4s"] for r in recs if r["runs"][m]["diverged"]]
        sb = [r["rms_0_4s"] for r in recs if not r["runs"][m]["diverged"]]
        lo = min(dv) if dv else None
        hi = max(sb) if sb else None
        ov = "-" if lo is None or hi is None else ("yes" if lo <= hi else "no")
        cells = []
        for b in BINS:
            inb = [r for r in recs if bin_of(r["rms_0_4s"]) == b[2]]
            cells.append(f"{sum(1 for r in inb if r['runs'][m]['diverged'])}/{len(inb)}")
        log(f"{m:16s} {fmt(lo):>17} {fmt(hi):>15} {ov:>8}   " + "  ".join(f"{c:>9}" for c in cells))


def stats_line(vals):
    if not vals:
        return f"{'-':>8} {'-':>8} {'-':>8}"
    return f"{min(vals):>8.4f} {float(np.median(vals)):>8.4f} {max(vals):>8.4f}"


def main():
    if os.path.exists(P07_DIR):
        print(f"STOP: {P07_DIR} still exists; please rename it first")
        sys.exit(1)
    if os.path.exists(OUT_DIR):
        print(f"STOP: {OUT_DIR} already exists (new folder expected)")
        sys.exit(1)
    os.makedirs(OUT_DIR)
    t_start = time.perf_counter()
    log(f"P07a stability_diagnostic.py  started {datetime.datetime.now().isoformat(timespec='seconds')}")
    log(f"python {sys.executable}  numpy {np.__version__}  workers {min(8, os.cpu_count() or 1)}")

    # ---------------- STEP 0 ----------------
    log("=" * 78)
    log("STEP 0 - protection and inputs")
    log("=" * 78)
    hb = protected_hashes()
    with open(os.path.join(OUT_DIR, "hashes_before.json"), "w", encoding="utf-8") as f:
        json.dump(hb, f, indent=2)
    per_dir = {d.replace("\\", "/"): sum(1 for k in hb if k.startswith(d.replace("\\", "/") + "/"))
               for d in HASH_DIRS}
    log(f"hashes recorded: {len(hb)} files  {per_dir}  + {len(HASH_FILES)} code files")
    log(f"git rev-parse HEAD: {git_head()}")
    mu_table, mu_global = load_mus()
    mus = {**mu_table, "mu_global": mu_global}

    with open(CALIB_MANIFEST, "r", encoding="utf-8") as f:
        cman = json.load(f)
    assert [s["name"] for s in cman["streams"]] == STREAM_NAMES
    man_segs = {s["name"]: s["segments"] for s in cman["streams"]}
    calib_clips = [(g["class"], g["fold"], g["file"], g) for s in cman["streams"] for g in s["segments"]]
    if len({c[2] for c in calib_clips}) != 50 or len(calib_clips) != 50:
        stop(f"expected 50 unique calibration clips, got {len(calib_clips)} / {len({c[2] for c in calib_clips})}")

    import pandas as pd
    df = pd.read_csv(CSV_PATH)
    with open(STATS_PATH, "r", encoding="utf-8") as f:
        stats = json.load(f)
    tuning = []
    for c in CLASSES:
        for fn in stats[c]["train_files"]:
            row = df[df["slice_file_name"] == fn]
            assert len(row) == 1 and row.iloc[0]["class"] == c, fn
            tuning.append((c, int(row.iloc[0]["fold"]), fn))
    if len(tuning) != 50 or len({t[2] for t in tuning}) != 50:
        stop(f"expected 50 unique tuning files, got {len(tuning)}")
    if ANCHOR_FILE not in {t[2] for t in tuning}:
        stop(f"anchor file {ANCHOR_FILE} not among the tuning files")
    log(f"inputs: {len(STREAM_NAMES)} calibration streams, {len(calib_clips)} calibration clips, "
        f"{len(tuning)} tuning files")

    # ---------------- run everything in a process pool ----------------
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as ex:
        fa = [ex.submit(stream_worker, s, mu_table, mu_global, man_segs[s]) for s in STREAM_NAMES]
        fb = [ex.submit(clip_worker, "calib", c, fo, fn, mus) for c, fo, fn, _g in calib_clips]
        fc = [ex.submit(clip_worker, "tuning", c, fo, fn, mus, fn == ANCHOR_FILE)
              for c, fo, fn in tuning]
        ra = [f.result() for f in fa]
        rb = [f.result() for f in fb]
        rc = [f.result() for f in fc]
    for r in rb + rc:
        r["mu"] = mus

    # ---------------- PART A ----------------
    log("")
    log("=" * 78)
    log("PART A - calibration streams, 7 runs each, to the end or divergence")
    log("=" * 78)
    stream_rows, div_rows = [], []
    n_ident_ok, n_ident_checked = 0, 0
    for r in ra:
        stream_rows += r["rows"]
        div_rows += r["divs"]
        st = " ".join(f"{q['run']}=DIV@{q['divergence_sample']}" for q in r["rows"]
                      if q["status"] != "completed")
        nd = sum(1 for q in r["rows"] if q["status"] != "completed")
        log(f"{r['name']}: n={r['n']} classes={[c[:5] for c in r['seg_classes']]} diverged={nd}/7 "
            f"{st} ({r['secs']:.1f} s)")
        i = r["ident"]
        n_ident_checked += 1
        early = [v for v in (i["div_tf"], i["div_tc"]) if v is not None and v < sm.START]
        same_div = True
        if early:
            same_div = i["div_tf"] == i["div_tc"]
        ok = i["equal"] and same_div
        n_ident_ok += ok
        if not ok:
            log(f"  START-UP IDENTITY MISMATCH {r['name']}: {i}")
        elif early:
            log(f"  start-up: both diverged before {sm.START} at the same sample "
                f"(tf={i['div_tf']}, tc={i['div_tc']}); equal on [0, {i['m']})")
    log(f"start-up identity tuned_fixed vs true_class on [0, min({sm.START}, len_a, len_b)): "
        f"{n_ident_ok}/{n_ident_checked} streams pass")

    cal00 = {q["run"]: q["divergence_sample"] for q in ra[0]["rows"] if q["status"] != "completed"}
    log(f"consistency with P07 CAL_00 (stopped run): {'MATCH' if cal00 == P07_CAL00 else 'DIFFERENT'} "
        f"{cal00}")

    log("")
    log(f"{'run':24s} {'diverged/10':>11}   whole-stream NR from {sm.START} (completed): mean, min, max dB; streams")
    for run in RUN_NAMES:
        rr = [q for q in stream_rows if q["run"] == run]
        dv = [q for q in rr if q["status"] != "completed"]
        nr = [q["whole_stream_nr_db"] for q in rr if q["status"] == "completed"]
        comp = [q["stream"][-2:] for q in rr if q["status"] == "completed"]
        nrs = (f"{np.mean(nr):6.2f} {min(nr):6.2f} {max(nr):6.2f}" if nr else "     -      -      -")
        log(f"{run:24s} {len(dv):>6}/10    {nrs}  n={len(nr)} CAL_{{{','.join(comp)}}}")

    order = {r: i for i, r in enumerate(RUN_NAMES)}
    div_rows.sort(key=lambda d: (order[d["run"]], d["stream"]))
    log("")
    log(f"divergence list ({len(div_rows)} cases, sorted by run; full list in divergences_streams.csv)")
    log("  run / stream / sample / seg:class / since seg start / mu / since mu change / |e| reason / "
        "seg RMS4s / RMS x,d pre 100 ms")
    for d in div_rows:
        log(f"  {d['run']:22s} {d['stream']} s={d['sample']:>6} seg{d['segment_index']}:{d['true_class'][:5]:5s} "
            f"+{d['ms_since_segment_start']:7.1f}ms mu={d['mu_in_use']:.5f} "
            f"+{d['ms_since_last_mu_change']:7.1f}ms({'chg' if d['last_mu_change_sample'] is not None else 'from0'}) "
            f"|e|={fmt(d['abs_e'], 2)} {d['reason']} rms4s={d['segment_rms_4s_manifest']:.4f} "
            f"x={fmt(d['rms_x_pre'])} d={fmt(d['rms_d_pre'])}")

    csv_write(os.path.join(OUT_DIR, "stream_runs.csv"),
              ["stream", "run", "status", "n", "n_done", "divergence_sample", "whole_stream_nr_db"],
              stream_rows)
    csv_write(os.path.join(OUT_DIR, "divergences_streams.csv"), list(div_rows[0].keys()) if div_rows else
              ["stream", "run", "sample"], div_rows)

    # ---------------- PART B / C ----------------
    log("")
    log("=" * 78)
    log("PART B - 50 calibration clips alone, empty filter, constant mu, 4.0 s (64000 samples)")
    log("=" * 78)
    max_dev = 0.0
    n_xc = 0
    for (_c, _fo, fn, g), r in zip(calib_clips, rb):
        assert r["file"] == fn and r["n_used"] == SEG
        dev = max(abs(r["rms_0_2s"] - g["rms_0_2s"]), abs(r["rms_2_4s"] - g["rms_2_4s"]))
        max_dev = max(max_dev, dev)
        n_xc += 1
        r["rms_0_4s_manifest"] = rms4_from_halves(g["rms_0_2s"], g["rms_2_4s"])
        r["rms_0_2s_manifest"] = g["rms_0_2s"]
    log(f"manifest RMS cross-check vs loaded audio: {n_xc}/50 clips, max |diff| = {max_dev:.3e}")
    for r in rb:      # use manifest values for the level analysis (cross-checked above)
        r["rms_0_4s"] = r["rms_0_4s_manifest"]
    summarize_clips(rb, "Part B", False)

    log("")
    log("=" * 78)
    log("PART C - 50 mu-tuning files, uncapped load, samples 0:min(len, 64000), constant mu")
    log("=" * 78)
    short = [r for r in rc if r["n_used"] < SEG]
    log(f"files shorter than 64000 samples: {len(short)}/50"
        + (f"  {[(r['file'], r['n_used']) for r in short]}" if short else ""))
    summarize_clips(rc, "Part C", True)
    an = [r for r in rc if r["file"] == ANCHOR_FILE][0]
    ag = an["runs"]["mu_global"]
    ac = an["anchor_capped"]
    log("")
    log(f"anchor {ANCHOR_FILE} at mu_global (P03: diverged at sample {ANCHOR_P03_SAMPLE}, 2 s capped load):")
    log(f"  uncapped (this task, n={an['n_used']}): diverged={ag['diverged']} sample={ag['sample']} "
        f"|e|={fmt(ag['abs_e'], 2)} {ag['reason']}")
    acg = ac["runs"]["mu_global"]
    log(f"  supplementary, 2 s capped load (n={ac['n']}): diverged={acg['diverged']} sample={acg['sample']}; "
        f"capped vs uncapped first {ac['n']}: first differing sample {ac['first_diff_sample']}, "
        f"max |diff| {ac['max_abs_diff_vs_uncapped_first_n']:.3e}")

    for name, recs in (("clips_calib.csv", rb), ("clips_tuning.csv", rc)):
        fields = ["class", "fold", "file", "full_len", "n_used", "rms_0_2s", "rms_2_4s", "rms_0_4s"]
        rows = []
        for r in recs:
            row = {k: r[k] for k in fields}
            for m in MU_NAMES:
                q = r["runs"][m]
                row[f"{m}_diverged"] = q["diverged"]
                row[f"{m}_sample"] = q["sample"]
                row[f"{m}_within_2s"] = q["within_2s"]
                row[f"{m}_reason"] = q["reason"]
            rows.append(row)
        extra = [f"{m}_{s}" for m in MU_NAMES for s in ("diverged", "sample", "within_2s", "reason")]
        csv_write(os.path.join(OUT_DIR, name), fields + extra, rows)

    # ---------------- PART D ----------------
    log("")
    log("=" * 78)
    log("PART D - levels: RMS of x (no FxLMS); 4 s = full length if shorter")
    log("=" * 78)
    with open(TEST_MANIFEST, "r", encoding="utf-8") as f:
        tman = json.load(f)
    test_segs = [g for s in tman["streams"] for g in s["segments"]]
    lev = []
    for r in rc:
        lev.append({"set": "tuning", "class": r["class"], "fold": r["fold"], "file": r["file"],
                    "n_samples": r["n_used"], "rms_0_2s": r["rms_0_2s"], "rms_0_4s": r["rms_0_4s"],
                    "source": "loaded (uncapped)"})
    for r in rb:
        lev.append({"set": "calib", "class": r["class"], "fold": r["fold"], "file": r["file"],
                    "n_samples": SEG, "rms_0_2s": r["rms_0_2s_manifest"],
                    "rms_0_4s": r["rms_0_4s_manifest"], "source": "manifest (cross-checked 50/50)"})
    for g in test_segs:
        lev.append({"set": "test", "class": g["class"], "fold": g["fold"], "file": g["file"],
                    "n_samples": SEG, "rms_0_2s": g["rms_0_2s"],
                    "rms_0_4s": rms4_from_halves(g["rms_0_2s"], g["rms_2_4s"]),
                    "source": "streams/manifest.json"})
    csv_write(os.path.join(OUT_DIR, "levels.csv"),
              ["set", "class", "fold", "file", "n_samples", "rms_0_2s", "rms_0_4s", "source"], lev)
    log(f"counts: tuning {sum(1 for l in lev if l['set'] == 'tuning')}, "
        f"calib {sum(1 for l in lev if l['set'] == 'calib')}, test {sum(1 for l in lev if l['set'] == 'test')}")
    log(f"{'set':7s} {'class':16s} {'n':>3}   {'2s min':>8} {'median':>8} {'max':>8}   "
        f"{'4s min':>8} {'median':>8} {'max':>8}")
    for sname in ("tuning", "calib", "test"):
        for c in CLASSES + ["ALL"]:
            sel = [l for l in lev if l["set"] == sname and (c == "ALL" or l["class"] == c)]
            log(f"{sname:7s} {c:16s} {len(sel):>3}   {stats_line([l['rms_0_2s'] for l in sel])}   "
                f"{stats_line([l['rms_0_4s'] for l in sel])}")
    log("4 s RMS bins (clips per bin):")
    for sname in ("tuning", "calib", "test"):
        sel = [l for l in lev if l["set"] == sname]
        log(f"  {sname:7s} " + "  ".join(f"{b[2]}: {sum(1 for l in sel if bin_of(l['rms_0_4s']) == b[2])}"
                                       for b in BINS) + f"   (n={len(sel)})")

    # ---------------- STEP E ----------------
    log("")
    log("=" * 78)
    log("STEP E - protection check")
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

    assert "classifier_runtime" not in sys.modules
    log("")
    log("classifier_runtime imported: False; choose_threshold called: no; test-stream audio loaded: no")
    log(f"run time: {time.perf_counter() - t_start:.1f} s (wall clock, whole script, "
        f"{min(8, os.cpu_count() or 1)} worker processes)")
    write_report()
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
