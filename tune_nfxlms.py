"""
tune_nfxlms.py  --  P09: re-tune the per-class step sizes (mu~ table) and one global
mu~ for the power-normalized FxLMS engine (nfxlms.run_file_n, normalize=True).

Method mirrors optuna_tuner.py (objective L47-127, selection L180-199, output keys
L202-225, plots L240-301) and tune_global_mu.py (50-file pooling L245-259,
select_trial L170-179). Changes: engine (nfxlms), search range
[nfxlms.MU_TILDE_LOW, nfxlms.MU_TILDE_HIGH], and only pipeline.FxLMSDiverged is
caught (optuna_tuner caught every exception); any other exception stops the run.
The files of ONE trial are evaluated in a process pool; trials/studies are sequential.

Usage:
    python tune_nfxlms.py --gate-only   # G1-G3 only; prints, writes NOTHING
    python tune_nfxlms.py               # refuses if results/optuna_nfxlms exists;
                                        # hashes, G1-G3 (STOP on mismatch), 6 studies
"""

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import traceback
import warnings
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join("results", "optuna_nfxlms")
PLOT_DIR = os.path.join(OUT_DIR, "plots")
RUN_LOG = os.path.join(OUT_DIR, "run_log.txt")
HASH_BEFORE = os.path.join(OUT_DIR, "hashes_before.json")
HASH_CHECK = os.path.join(OUT_DIR, "hash_check.txt")
PARAMS_JSON = os.path.join(OUT_DIR, "optimal_params_n.json")
GLOBAL_JSON = os.path.join(OUT_DIR, "global_mu_n.json")
STATS_JSON = os.path.join(OUT_DIR, "study_stats_n.json")
TRIALS_CSV = os.path.join(OUT_DIR, "trials_n.csv")
PER_FILE_CSV = os.path.join(OUT_DIR, "per_file_selected.csv")

PROTECTED_DIRS = ["results/optuna", "results/optuna_global", "streams", "streams_calib", "models/final"]
PROTECTED_FILES = ["pipeline.py", "nfxlms.py", "baseline_fxlms.py", "optuna_tuner.py",
                   "tune_global_mu.py", "stream_metrics.py"]
N_WORKERS = 8
SELECTION_OK = "max attenuation with convergence ≤ {} ms"
SELECTION_FALLBACK = "min convergence (no trial met threshold)"


class StopTask(Exception):
    """A check failed: stop and report."""


def require(condition, message):
    if not condition:
        raise StopTask(message)


def log(message=""):
    print(f"[{datetime.now().isoformat(timespec='seconds')}] {message}", flush=True)


class Tee:
    """Copies everything written to the console into run_log.txt."""

    def __init__(self, stream, path):
        self.stream = stream
        self.file = open(path, "a", encoding="utf-8")

    def write(self, s):
        self.stream.write(s)
        self.file.write(s)
        self.file.flush()

    def flush(self):
        self.stream.flush()
        self.file.flush()


# ----------------------------------------------------------------------------
# Hashing (standard library only)
# ----------------------------------------------------------------------------
def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def protected_snapshot():
    snapshot = {}
    for folder in PROTECTED_DIRS:
        require(os.path.isdir(folder), f"protected folder missing: {folder}")
        for base, _, names in os.walk(folder):
            for name in names:
                path = os.path.join(base, name).replace("\\", "/")
                snapshot[path] = sha256_of(path)
    for path in PROTECTED_FILES:
        require(os.path.isfile(path), f"protected file missing: {path}")
        snapshot[path] = sha256_of(path)
    return dict(sorted(snapshot.items()))


def check_hashes():
    with open(HASH_BEFORE, "r", encoding="utf-8") as f:
        before = json.load(f)
    after = protected_snapshot()
    changed = sorted(p for p in before if p in after and before[p] != after[p])
    missing = sorted(p for p in before if p not in after)
    added = sorted(p for p in after if p not in before)
    passed = not (changed or missing or added)
    lines = [
        f"[{datetime.now().isoformat(timespec='seconds')}] P09 hash check",
        f"{'PASS' if passed else 'FAIL'}: {len(before)} protected files before, {len(after)} after",
        f"  changed: {len(changed)} {changed if changed else ''}",
        f"  missing: {len(missing)} {missing if missing else ''}",
        f"  added  : {len(added)} {added if added else ''}",
    ]
    with open(HASH_CHECK, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log("Hash check: " + " | ".join(s.strip() for s in lines[1:]))
    return passed


# ----------------------------------------------------------------------------
# Per-file worker (runs in the pool or in-process)
# ----------------------------------------------------------------------------
def _init_worker():
    warnings.filterwarnings("ignore", category=RuntimeWarning)  # as optuna_tuner L18


def _file_worker(args):
    """One file. Only FxLMSDiverged is caught; anything else propagates and stops the run."""
    path, mu, normalize = args
    import nfxlms

    try:
        res = nfxlms.run_file_n(path, mu, normalize=normalize)
    except nfxlms.FxLMSDiverged as exc:
        return {"diverged": True, "message": str(exc), "sample": int(exc.sample), "reason": exc.reason}
    return {
        "diverged": False,
        "attenuation_db_active": res["attenuation_db_active"],
        "convergence_time_ms": res["convergence_time_ms"],
    }


def score(outcomes):
    """optuna_tuner.objective L49-125, per-file logic and averages, in file order."""
    import numpy as np

    batch_atts, batch_convs, post_atts, post_convs = [], [], [], []
    per_file_raw_att, per_file_raw_conv, per_file_status = [], [], []
    for res in outcomes:
        if not res["diverged"]:
            att = float(res["attenuation_db_active"])
            conv = (
                float(res["convergence_time_ms"])
                if res["convergence_time_ms"] is not None
                else 1000.0
            )
            raw_conv = float(res["convergence_time_ms"]) if res["convergence_time_ms"] is not None else None
            per_file_raw_att.append(att)
            per_file_raw_conv.append(raw_conv)
            if raw_conv is not None and att > 0:
                per_file_status.append("converged")
            elif raw_conv is None:
                per_file_status.append("did not converge")
            else:
                per_file_status.append("negative attenuation")

            if att <= 0 or res["convergence_time_ms"] is None:
                batch_atts.append(0.0)
                batch_convs.append(1000.0)
            else:
                batch_atts.append(att)
                batch_convs.append(conv)

            post_conv = float(res["convergence_time_ms"]) if res["convergence_time_ms"] else 1000.0
            post_att = att
            if post_att <= 0:
                post_att = 0.0
                post_conv = 1000.0
            post_atts.append(post_att)
            post_convs.append(post_conv)
        else:
            per_file_raw_att.append(None)
            per_file_raw_conv.append(None)
            per_file_status.append("diverged")
            batch_atts.append(0.0)
            batch_convs.append(1000.0)
            post_atts.append(0.0)
            post_convs.append(1000.0)

    avg_att = sum(batch_atts) / len(batch_atts)
    avg_conv = sum(batch_convs) / len(batch_convs)
    attrs = {
        "active_attenuation_db": avg_att,
        "convergence_time_ms": avg_conv,
        "per_file_raw_attenuation": per_file_raw_att,
        "per_file_raw_convergence": per_file_raw_conv,
        "per_file_status": per_file_status,
        "post_hoc_attenuation_db": float(np.mean(post_atts)),
        "post_hoc_convergence_ms": float(np.mean(post_convs)),
    }
    return (avg_att, avg_conv), attrs


def evaluate(mu, paths, normalize, pool):
    jobs = [(p, mu, normalize) for p in paths]
    if pool is None:
        outcomes = [_file_worker(j) for j in jobs]
    else:
        outcomes = pool.map(_file_worker, jobs, chunksize=1)  # order preserved
    values, attrs = score(outcomes)
    return values, attrs, outcomes


def objective(trial, paths, pool, store):
    """optuna_tuner.objective with nfxlms (normalize=True) and the mu~ range."""
    import nfxlms

    mu = trial.suggest_float("mu", nfxlms.MU_TILDE_LOW, nfxlms.MU_TILDE_HIGH, log=True)
    values, attrs, outcomes = evaluate(mu, paths, True, pool)
    for k, v in attrs.items():
        trial.set_user_attr(k, v)
    store[trial.number] = outcomes
    return values


def select_trial(trials, limit):
    """Exactly optuna_tuner.run_optimization L180-191 (= tune_global_mu.select_trial)."""
    import optuna

    valid = [t for t in trials if t.state == optuna.trial.TrialState.COMPLETE]
    require(bool(valid), "no completed trials")
    constrained = [t for t in valid if t.user_attrs.get("convergence_time_ms", 1000) <= limit]
    if constrained:
        return max(constrained, key=lambda t: t.values[0]), len(constrained)
    return min(valid, key=lambda t: t.values[1]), 0


def make_plots(study, best, label, limit):
    """optuna_tuner L240-301 (A Pareto, B mu vs att, C mu vs conv), mu~ labels."""
    import matplotlib.pyplot as plt
    import optuna

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    atts = [t.values[0] for t in completed]
    convs = [t.values[1] for t in completed]
    mus = [t.params["mu"] for t in completed]
    trial_nums = [t.number for t in completed]
    best_mu, best_att, best_conv = best.params["mu"], best.values[0], best.values[1]
    title = label.replace("_", " ").title()
    tag = "normalized FxLMS, tuning files"

    plt.figure(figsize=(8, 5))
    plt.scatter(convs, atts, c=trial_nums, cmap="viridis", alpha=0.7, edgecolors="k", label="All trials")
    sorted_pareto = sorted(study.best_trials, key=lambda t: t.values[1])
    plt.plot([t.values[1] for t in sorted_pareto], [t.values[0] for t in sorted_pareto], "r-o",
             lw=2, markersize=6, label="Pareto front")
    plt.scatter(best_conv, best_att, marker="D", s=100, c="gold", edgecolors="k",
                label=f"Selected μ̃={best_mu:.5f} (trial {best.number})")
    plt.axvline(x=limit, color="gray", linestyle="--", label=f"Convergence limit ({limit} ms)")
    plt.title(f"Pareto Front — {title} ({tag})")
    plt.xlabel("Convergence Time (ms)   [lower is better]")
    plt.ylabel("Attenuation (dB)   [higher is better]")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, f"pareto_{label}.png"), dpi=300)
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.scatter(mus, atts, c=atts, cmap="viridis", edgecolors="k", alpha=0.8)
    plt.xscale("log")
    plt.axvline(x=best_mu, color="red", linestyle="--", label=f"Optimal μ̃ = {best_mu:.5f}")
    plt.title(f"Step Size (μ̃) vs Attenuation — {title} ({tag})")
    plt.xlabel("Normalized Step Size (μ̃) [Log Scale]")
    plt.ylabel("Batch Avg Attenuation (dB)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, f"mu_vs_attenuation_{label}.png"), dpi=300)
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.scatter(mus, convs, c=convs, cmap="plasma_r", edgecolors="k", alpha=0.8)
    plt.xscale("log")
    plt.axvline(x=best_mu, color="red", linestyle="--", label=f"Optimal μ̃ = {best_mu:.5f}")
    plt.title(f"Step Size (μ̃) vs Convergence — {title} ({tag})")
    plt.xlabel("Normalized Step Size (μ̃) [Log Scale]")
    plt.ylabel("Batch Avg Convergence Time (ms)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, f"mu_vs_convergence_{label}.png"), dpi=300)
    plt.close()


# ----------------------------------------------------------------------------
def run(gate_only):
    import multiprocessing

    import matplotlib

    matplotlib.use("Agg")
    import librosa
    import numpy as np
    import optuna
    import pandas as pd

    sys.path.insert(0, ROOT)
    import nfxlms
    import optuna_tuner as ot  # import only: sets RuntimeWarning filter + optuna WARNING verbosity

    _init_worker()
    expected = {"N_TRIALS": 100, "SEED": 42, "K_TRAIN_SAMPLES": 10, "FIXED_FILTER_LENGTH": 128,
                "MAX_ACCEPTABLE_CONVERGENCE_MS": 200.0}
    for name, value in expected.items():
        require(getattr(ot, name) == value, f"constant {name}={getattr(ot, name)}, expected {value}")
    require(nfxlms.MU_TILDE_LOW == 1e-4 and nfxlms.MU_TILDE_HIGH == 1.0, "unexpected mu~ range in nfxlms")
    categories = ot.TARGET_CATEGORIES
    limit = ot.MAX_ACCEPTABLE_CONVERGENCE_MS
    mu_range = [nfxlms.MU_TILDE_LOW, nfxlms.MU_TILDE_HIGH]
    log(f"Constants verified: {expected}; DELTA={nfxlms.DELTA!r}; mu~ range={mu_range} (log)")

    with open("results/optuna/study_stats.json", "r", encoding="utf-8") as f:
        stats = json.load(f)
    with open("results/optuna/optimal_params.json", "r", encoding="utf-8") as f:
        table = json.load(f)
    with open("results/optuna_global/global_mu.json", "r", encoding="utf-8") as f:
        gstored = json.load(f)
    gfile = pd.read_csv("results/optuna_global/global_per_file.csv", float_precision="round_trip",
                        keep_default_na=False, na_values=[""])

    # ---------- files ----------
    df = pd.read_csv(ot.CSV_PATH)
    paths, names, meta = {}, {}, []
    for c in categories:
        sample = df[df["class"] == c].sample(n=10, random_state=ot.SEED)
        names[c] = list(sample["slice_file_name"])
        require(names[c] == stats[c]["train_files"], f"train_files mismatch for {c}")
        paths[c] = [os.path.join("data", "UrbanSound8K", "audio", f"fold{row['fold']}", row["slice_file_name"])
                    for _, row in sample.iterrows()]
        for (_, row), p in zip(sample.iterrows(), paths[c]):
            meta.append({"class": c, "file": row["slice_file_name"], "fold": int(row["fold"]), "path": p})
    all_paths = [m["path"] for m in meta]
    require(len(all_paths) == 50 and len(set(all_paths)) == 50, "expected 50 unique files")
    for p in all_paths:
        require(os.path.isfile(p), f"missing file: {p}")
        x, _ = librosa.load(p, sr=16000, duration=2.0)
        require(len(x) > 0 and bool(np.all(np.isfinite(x))), f"empty or non-finite audio: {p}")
    log(f"Files PASS: 5 x 10 = {len(all_paths)} unique files equal study_stats train_files and "
        f"df.sample(n=10, random_state=42) (names and order); all load, non-empty, finite")
    log(f"Folds of the 50 files: {sorted({m['fold'] for m in meta})}")

    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(N_WORKERS, initializer=_init_worker) as pool:
        # ---------- G1 ----------
        log("G1: normalize=False at each stored optimal_mu, 10 files per class "
            "(stored keys: batch_avg_attenuation_db, batch_avg_convergence_ms)")
        print(f"{'class':<17}{'optimal_mu':>22}{'post att dB':>22}{'stored':>22}{'d':>6}"
              f"{'post conv ms':>16}{'stored':>14}{'d':>6}  div  result", flush=True)
        g1, g1_ok = {}, True
        t0 = time.time()
        for c in categories:
            mu = table[c]["optimal_mu"]
            _, attrs, outcomes = evaluate(mu, paths[c], False, pool)
            g1[c] = attrs
            a, s_a = attrs["post_hoc_attenuation_db"], table[c]["batch_avg_attenuation_db"]
            v, s_v = attrs["post_hoc_convergence_ms"], table[c]["batch_avg_convergence_ms"]
            ok = (a - s_a) == 0.0 and (v - s_v) == 0.0
            g1_ok = g1_ok and ok
            print(f"{c:<17}{mu!r:>22}{a!r:>22}{s_a!r:>22}{a - s_a:>6.1g}{v!r:>16}{s_v!r:>14}"
                  f"{v - s_v:>6.1g}  {attrs['per_file_status'].count('diverged'):>3}  {'PASS' if ok else 'FAIL'}",
                  flush=True)
        log(f"G1 {'PASS' if g1_ok else 'FAIL'}: {sum(1 for c in categories)} cases checked "
            f"({time.time() - t0:.1f} s)")

        # ---------- G2 ----------
        mu_g = gstored["optimal_mu"]
        log(f"G2: normalize=False at mu_global={mu_g!r} on all 50 files")
        g2_values, g2, g2_out = evaluate(mu_g, all_paths, False, pool)
        checks = [
            ("post_hoc_batch_attenuation_db", g2["post_hoc_attenuation_db"]),
            ("post_hoc_batch_convergence_ms", g2["post_hoc_convergence_ms"]),
            ("search_time_batch_attenuation_db", g2_values[0]),
            ("search_time_batch_convergence_ms", g2_values[1]),
        ]
        g2_ok = True
        for key, got in checks:
            ok = (got - gstored[key]) == 0.0
            g2_ok = g2_ok and ok
            print(f"  {key:<34} computed {got!r:<22} stored {gstored[key]!r:<22} diff {got - gstored[key]!r}"
                  f"  {'PASS' if ok else 'FAIL'}", flush=True)
        n_div_g2 = g2["per_file_status"].count("diverged")
        n_div_stored = int((gfile["status"] == "diverged").sum())
        ok = n_div_g2 == n_div_stored == 1
        g2_ok = g2_ok and ok
        print(f"  diverged files                     computed {n_div_g2}  global_per_file.csv {n_div_stored}"
              f"  {'PASS' if ok else 'FAIL'}", flush=True)
        # per-file rows vs global_per_file.csv (raw values, status, message), file order
        require(list(gfile["file"]) == [m["file"] for m in meta], "global_per_file.csv file order differs")
        n_rows_ok = 0
        for i, row in gfile.iterrows():
            ra, rv, st = g2["per_file_raw_attenuation"][i], g2["per_file_raw_convergence"][i], g2["per_file_status"][i]
            sa = None if pd.isna(row["raw_attenuation_db"]) else float(row["raw_attenuation_db"])
            sv = None if pd.isna(row["raw_convergence_ms"]) else float(row["raw_convergence_ms"])
            msg = g2_out[i]["message"] if g2_out[i]["diverged"] else ""
            smsg = "" if pd.isna(row["exception_message"]) else row["exception_message"]
            if ra == sa and rv == sv and st == row["status"] and msg == smsg:
                n_rows_ok += 1
        ok = n_rows_ok == 50
        g2_ok = g2_ok and ok
        print(f"  per-file rows (raw att, raw conv, status, message) equal to global_per_file.csv: "
              f"{n_rows_ok}/50  {'PASS' if ok else 'FAIL'}", flush=True)
        log(f"G2 {'PASS' if g2_ok else 'FAIL'}: {len(checks)} stored keys + diverged count + 50 per-file rows")

        # ---------- G3 ----------
        c3 = categories[0]
        log(f"G3: first 3 trials of a throwaway in-memory study ({c3}, normalize=True), pool vs no pool")
        t0 = time.time()
        runs = {}
        for mode, p in (("pool", pool), ("serial", None)):
            st = optuna.create_study(directions=["maximize", "minimize"],
                                     sampler=optuna.samplers.TPESampler(seed=ot.SEED))
            st.optimize(lambda t: objective(t, paths[c3], p, {}), n_trials=3)
            runs[mode] = [(t.params, t.values, t.user_attrs) for t in st.trials]
        g3_ok = True
        for i, (a, b) in enumerate(zip(runs["pool"], runs["serial"])):
            same = a[0] == b[0] and a[1] == b[1] and a[2] == b[2]
            g3_ok = g3_ok and same
            print(f"  trial {i}: mu~={a[0]['mu']!r} values={a[1]} | serial mu~={b[0]['mu']!r} values={b[1]}"
                  f" | params, values, all {len(a[2])} user_attrs equal: {same}", flush=True)
        g3_ok = g3_ok and len(runs["pool"]) == len(runs["serial"]) == 3
        log(f"G3 {'PASS' if g3_ok else 'FAIL'}: {len(runs['pool'])} trial pairs compared ({time.time() - t0:.1f} s)")

        require(g1_ok and g2_ok and g3_ok, f"gate failed: G1={g1_ok} G2={g2_ok} G3={g3_ok}")
        log("GATE PASS (G1 5/5, G2, G3 3/3)")
        if gate_only:
            return

        # ---------- studies ----------
        os.makedirs(PLOT_DIR, exist_ok=False)
        studies = [(c, paths[c]) for c in categories] + [("global", all_paths)]
        results = {}
        for label, files in studies:
            log(f"STUDY {label}: {ot.N_TRIALS} trials x {len(files)} files, TPESampler(seed={ot.SEED})")
            store = {}
            sampler = optuna.samplers.TPESampler(seed=ot.SEED)
            study = optuna.create_study(directions=["maximize", "minimize"], sampler=sampler)
            start = time.time()

            def progress(study_, trial, start=start, store=store):
                if (trial.number + 1) % 10 == 0:
                    ndiv = sum(o["diverged"] for outs in store.values() for o in outs)
                    log(f"  trial {trial.number + 1}/{ot.N_TRIALS}, {time.time() - start:.0f} s, "
                        f"{ndiv} diverged file-runs so far")

            study.optimize(lambda t: objective(t, files, pool, store), n_trials=ot.N_TRIALS,
                           callbacks=[progress])
            runtime = time.time() - start
            require(len(study.trials) == ot.N_TRIALS, f"{label}: {len(study.trials)} trials")
            require(all(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials),
                    f"{label}: not all trials COMPLETE")
            dist = study.trials[0].distributions["mu"]
            require(dist.low == nfxlms.MU_TILDE_LOW and dist.high == nfxlms.MU_TILDE_HIGH and dist.log,
                    f"{label}: unexpected distribution {dist}")
            best, n_meeting = select_trial(study.trials, limit)
            results[label] = {"study": study, "best": best, "n_meeting": n_meeting, "files": files,
                              "store": store, "runtime": runtime, "timestamp": datetime.now().isoformat()}
            ba = best.user_attrs
            log(f"  {label}: selected trial {best.number}, mu~={best.params['mu']!r}, "
                f"branch={'constrained' if n_meeting else 'fallback'} ({n_meeting} trials <= {limit} ms), "
                f"post-hoc {ba['post_hoc_attenuation_db']:.4f} dB / {ba['post_hoc_convergence_ms']:.4f} ms, "
                f"{ba['per_file_status'].count('diverged')} diverged; runtime {runtime:.1f} s")

    # ---------- outputs ----------
    versions = {"python": platform.python_version(), "numpy": np.__version__, "optuna": optuna.__version__,
                "librosa": librosa.__version__, "pandas": pd.__version__}

    def criterion(r):
        return SELECTION_OK.format(limit) if r["n_meeting"] else SELECTION_FALLBACK

    lookup, study_stats, trial_rows, file_rows = {}, {}, [], []
    for label, r in results.items():
        best, ba = r["best"], r["best"].user_attrs
        if label != "global":
            lookup[label] = {
                "optimal_mu": float(best.params["mu"]),
                "filter_length": ot.FIXED_FILTER_LENGTH,
                "batch_avg_attenuation_db": float(ba["post_hoc_attenuation_db"]),
                "batch_avg_convergence_ms": float(ba["post_hoc_convergence_ms"]),
                "train_sample_count": len(r["files"]),
                "selection_criterion": criterion(r),
                "engine": "nfxlms",
                "delta": nfxlms.DELTA,
                "mu_tilde_range": mu_range,
            }
        study_stats[label] = {
            "train_files": names if label == "global" else names[label],
            "trials": ot.N_TRIALS,
            "k_samples": len(r["files"]),
            "sampler": r["study"].sampler.__class__.__name__,
            "seed": ot.SEED,
            "best_mu": float(best.params["mu"]),
            "best_attenuation": float(ba["post_hoc_attenuation_db"]),
            "best_convergence": float(ba["post_hoc_convergence_ms"]),
            "selected_trial_number": best.number,
            "selection_criterion": criterion(r),
            "n_trials_meeting_constraint": r["n_meeting"],
            "pareto_front_size": len(r["study"].best_trials),
            "runtime_seconds": round(r["runtime"], 2),
            "timestamp": r["timestamp"],
            "engine": "nfxlms",
            "delta": nfxlms.DELTA,
            "mu_tilde_range": mu_range,
        }
        for t in r["study"].trials:
            st = t.user_attrs["per_file_status"]
            trial_rows.append({
                "study": label, "trial_number": t.number, "mu_tilde": t.params["mu"],
                "search_attenuation_db": t.values[0], "search_convergence_ms": t.values[1],
                "post_hoc_attenuation_db": t.user_attrs["post_hoc_attenuation_db"],
                "post_hoc_convergence_ms": t.user_attrs["post_hoc_convergence_ms"],
                "meets_constraint": t.user_attrs.get("convergence_time_ms", 1000) <= limit,
                "n_diverged_files": st.count("diverged"), "n_converged_files": st.count("converged"),
                "selected": t.number == best.number, "state": t.state.name,
            })
        outs = r["store"][best.number]
        fmeta = meta if label == "global" else [m for m in meta if m["class"] == label]
        for i, m in enumerate(fmeta):
            file_rows.append({
                "study": label, "class": m["class"], "file": m["file"], "fold": m["fold"],
                "mu_tilde": best.params["mu"],
                "raw_attenuation_db": ba["per_file_raw_attenuation"][i],
                "raw_convergence_ms": ba["per_file_raw_convergence"][i],
                "status": ba["per_file_status"][i],
                "exception_message": outs[i]["message"] if outs[i]["diverged"] else "",
            })
        make_plots(r["study"], best, label, limit)

    with open(PARAMS_JSON, "x", encoding="utf-8") as f:
        json.dump(lookup, f, indent=4)
    with open(STATS_JSON, "x", encoding="utf-8") as f:
        json.dump(study_stats, f, indent=4)
    pd.DataFrame(trial_rows).to_csv(TRIALS_CSV, index=False)
    pd.DataFrame(file_rows).to_csv(PER_FILE_CSV, index=False)

    rg = results["global"]
    gb, gba = rg["best"], rg["best"].user_attrs
    n_trials_div = sum(1 for t in rg["study"].trials if "diverged" in t.user_attrs["per_file_status"])
    gresult = {
        "optimal_mu": float(gb.params["mu"]),
        "filter_length": ot.FIXED_FILTER_LENGTH,
        "selection_criterion": criterion(rg),
        "fallback_used": rg["n_meeting"] == 0,
        "selected_trial_number": gb.number,
        "n_trials_meeting_constraint": rg["n_meeting"],
        "n_trials_with_diverged_file": n_trials_div,
        "n_diverged_files_at_selected": gba["per_file_status"].count("diverged"),
        "search_time_batch_attenuation_db": float(gba["active_attenuation_db"]),
        "search_time_batch_convergence_ms": float(gba["convergence_time_ms"]),
        "post_hoc_batch_attenuation_db": float(gba["post_hoc_attenuation_db"]),
        "post_hoc_batch_convergence_ms": float(gba["post_hoc_convergence_ms"]),
        "pareto_front_size": len(rg["study"].best_trials),
        "seed": ot.SEED,
        "n_trials": ot.N_TRIALS,
        "sampler": rg["study"].sampler.__class__.__name__,
        "engine": "nfxlms",
        "delta": nfxlms.DELTA,
        "mu_tilde_range": mu_range,
        "n_files": len(all_paths),
        "train_files": names,
        "study_runtime_seconds": round(rg["runtime"], 2),
        "timestamp": rg["timestamp"],
        "versions": versions,
        "sha256": {p: sha256_of(p) for p in ["nfxlms.py", "pipeline.py", "baseline_fxlms.py",
                                             "optuna_tuner.py", "tune_nfxlms.py"]},
    }
    with open(GLOBAL_JSON, "x", encoding="utf-8") as f:
        json.dump(gresult, f, indent=4)

    # ---------- summary ----------
    print("\n=== SELECTED (post-hoc user_attrs of the selected trial; tuning files, NOT a test result) ===")
    print(f"{'study':<17}{'mu~':>22}{'trial':>6}  {'branch':<12}{'att dB':>10}{'conv ms':>10}{'div':>5}"
          f"{'conv/N':>8}{'runtime s':>11}")
    for label, r in results.items():
        b, ba = r["best"], r["best"].user_attrs
        st = ba["per_file_status"]
        print(f"{label:<17}{b.params['mu']!r:>22}{b.number:>6}  "
              f"{'constrained' if r['n_meeting'] else 'fallback':<12}{ba['post_hoc_attenuation_db']:>10.4f}"
              f"{ba['post_hoc_convergence_ms']:>10.4f}{st.count('diverged'):>5}"
              f"{st.count('converged'):>5}/{len(st):<2}{r['runtime']:>11.1f}")
    cm = [results[c]["best"].params["mu"] for c in categories]
    print(f"class mu~ max/min = {max(cm)!r} / {min(cm)!r} = {max(cm) / min(cm):.4f}")
    lo, hi = nfxlms.MU_TILDE_LOW, nfxlms.MU_TILDE_HIGH
    for label, r in results.items():
        m = r["best"].params["mu"]
        flag = ("within 5% of LOW" if m <= 1.05 * lo else "within 5% of HIGH" if m >= 0.95 * hi else "no")
        print(f"  edge flag {label:<16} mu~={m:.6g}  mu~/LOW={m / lo:.1f}  HIGH/mu~={hi / m:.2f}  -> {flag}")

    print("\n=== IN-SAMPLE COMPARISON on the same tuning files (NOT a result) ===")
    print("plain = baseline_fxlms engine at stored mu (G1/G2 re-evaluation); norm = nfxlms at selected mu~")
    print(f"{'class':<17}{'plain table':>24}{'norm table':>24}{'plain global':>24}{'norm global':>24}")
    gouts = rg["store"][gb.number]

    def fmt(attrs):
        return (f"{attrs['post_hoc_attenuation_db']:7.3f}/{attrs['post_hoc_convergence_ms']:8.2f}/"
                f"{attrs['per_file_status'].count('diverged')}")

    for k, c in enumerate(categories):
        sl = slice(10 * k, 10 * k + 10)
        _, pg = score(g2_out[sl])
        _, ng = score(gouts[sl])
        print(f"{c:<17}{fmt(g1[c]):>24}{fmt(results[c]['best'].user_attrs):>24}{fmt(pg):>24}{fmt(ng):>24}")
    pt_all = {"post_hoc_attenuation_db": float(np.mean([g1[c]["post_hoc_attenuation_db"] for c in categories])),
              "post_hoc_convergence_ms": float(np.mean([g1[c]["post_hoc_convergence_ms"] for c in categories])),
              "per_file_status": [s for c in categories for s in g1[c]["per_file_status"]]}
    nt_all = {"post_hoc_attenuation_db": float(np.mean([results[c]["best"].user_attrs["post_hoc_attenuation_db"]
                                                         for c in categories])),
              "post_hoc_convergence_ms": float(np.mean([results[c]["best"].user_attrs["post_hoc_convergence_ms"]
                                                         for c in categories])),
              "per_file_status": [s for c in categories for s in results[c]["best"].user_attrs["per_file_status"]]}
    print(f"{'ALL 50':<17}{fmt(pt_all):>24}{fmt(nt_all):>24}{fmt(g2):>24}{fmt(gba):>24}")
    print("cells: post-hoc att dB / post-hoc conv ms / diverged files")

    total_runs = sum(len(o) for r in results.values() for o in r["store"].values())
    total_div = sum(o["diverged"] for r in results.values() for outs in r["store"].values() for o in outs)
    per = {label: sum(o["diverged"] for outs in r["store"].values() for o in outs) for label, r in results.items()}
    print(f"\nDiverged file-runs over all {sum(len(r['store']) for r in results.values())} trials: "
          f"{total_div} of {total_runs}; per study {per}")
    reasons = {}
    for r in results.values():
        for outs in r["store"].values():
            for o in outs:
                if o["diverged"]:
                    reasons[o["reason"]] = reasons.get(o["reason"], 0) + 1
    print(f"Divergence reasons: {reasons}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate-only", action="store_true", help="G1-G3 only; writes nothing")
    args = parser.parse_args()
    os.chdir(ROOT)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if args.gate_only:
        log("=== P09 gate-only run (nothing is written) ===")
        try:
            run(True)
        except StopTask as err:
            log(f"STOP: {err}")
            return 1
        return 0

    if os.path.exists(OUT_DIR):
        print(f"STOP: {OUT_DIR} already exists; refusing to run.")
        return 1
    os.makedirs(OUT_DIR)
    sys.stdout = Tee(sys.__stdout__, RUN_LOG)
    sys.stderr = Tee(sys.__stderr__, RUN_LOG)
    log("=== P09 full run start ===")
    code = 0
    try:
        snapshot = protected_snapshot()
        with open(HASH_BEFORE, "x", encoding="utf-8") as f:
            json.dump(snapshot, f, indent=2)
        log(f"Saved hashes of {len(snapshot)} protected files -> {HASH_BEFORE}")
        run(False)
    except StopTask as err:
        log(f"STOP: {err}")
        code = 1
    except BaseException:
        log("STOP: unhandled error\n" + traceback.format_exc())
        code = 1
    finally:
        if os.path.exists(HASH_BEFORE):
            if not check_hashes():
                code = 1
        else:
            log("Hash check not possible: no hashes_before.json")
            code = 1
        log(f"=== P09 full run end, exit code {code} ===")
    return code


if __name__ == "__main__":
    sys.exit(main())
