"""
tune_global_mu.py  --  P03: tune ONE global step size (mu) for the fixed-mu baseline.

Reuses optuna_tuner.objective() unchanged, pooling the 50 mu-tuning files.
Writes only inside results/optuna_global/. Never calls optuna_tuner.run_optimization().

Usage:
    python tune_global_mu.py --gate-only    # hashes, file checks, reproduction gate
    python tune_global_mu.py                # the above, then the single Optuna study
"""

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join("results", "optuna_global")
HASH_BEFORE = os.path.join(OUT_DIR, "protected_hashes_before.json")
HASH_CHECK = os.path.join(OUT_DIR, "hash_check.txt")
RUN_LOG = os.path.join(OUT_DIR, "run_log.txt")
GLOBAL_JSON = os.path.join(OUT_DIR, "global_mu.json")
TRIALS_CSV = os.path.join(OUT_DIR, "global_trials.csv")
PER_FILE_CSV = os.path.join(OUT_DIR, "global_per_file.csv")
PARETO_PNG = os.path.join(OUT_DIR, "pareto_global.png")
REPORT_TXT = os.path.join(OUT_DIR, "global_report.txt")

PROTECTED_DIRS = ["results/optuna", "models/final", "streams"]
PROTECTED_FILES = [
    "models/classifier.pkl",
    "models/label_encoder.pkl",
    "baseline_fxlms.py",
    "optuna_tuner.py",
]
STUDY_MARKER = "TUNING STARTED"
GATE_TOL = 1e-6
SELECTION_OK = "max attenuation with convergence ≤ {} ms"
SELECTION_FALLBACK = "min convergence (no trial met threshold)"


class StopTask(Exception):
    """A check failed: stop and report."""


def require(condition, message):
    if not condition:
        raise StopTask(message)


def log(message):
    line = f"[{datetime.now().isoformat(timespec='seconds')}] {message}"
    print(line, flush=True)
    with open(RUN_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ----------------------------------------------------------------------------
# Protected-file hashing (standard library only; runs before project imports)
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
        if os.path.isfile(path):
            snapshot[path] = sha256_of(path)
    return dict(sorted(snapshot.items()))


def ensure_baseline_hashes():
    if os.path.exists(HASH_BEFORE):
        with open(HASH_BEFORE, "r", encoding="utf-8") as f:
            count = len(json.load(f))
        log(f"Reusing existing protected hashes: {count} files")
        return
    missing = [p for p in PROTECTED_FILES if not os.path.isfile(p)]
    require(not missing, f"protected files missing: {missing}")
    snapshot = protected_snapshot()
    with open(HASH_BEFORE, "x", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=2)
    log(f"Saved protected hashes: {len(snapshot)} files -> {HASH_BEFORE}")


def check_hashes(mode):
    with open(HASH_BEFORE, "r", encoding="utf-8") as f:
        before = json.load(f)
    after = protected_snapshot()
    changed = sorted(p for p in before if p in after and before[p] != after[p])
    missing = sorted(p for p in before if p not in after)
    added = sorted(p for p in after if p not in before)
    passed = not (changed or missing or added)
    lines = [
        f"[{datetime.now().isoformat(timespec='seconds')}] run mode: {mode}",
        f"{'PASS' if passed else 'FAIL'}: {len(before)} protected files before, {len(after)} now",
        f"  changed: {len(changed)} {changed if changed else ''}",
        f"  missing: {len(missing)} {missing if missing else ''}",
        f"  added  : {len(added)} {added if added else ''}",
    ]
    with open(HASH_CHECK, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n\n")
    log("Hash check: " + " | ".join(s.strip() for s in lines[1:]))
    return passed


# ----------------------------------------------------------------------------
# Exception recorder around optuna_tuner.run_fxlms (in memory only)
# ----------------------------------------------------------------------------
class Recorder:
    def __init__(self, original):
        self.original = original
        self.unexpected = []
        self.n_diverged = 0
        self.last_message = {}  # filepath -> divergence message of the latest call

    def __call__(self, *args, **kwargs):
        path = kwargs.get("filepath", args[0] if args else None)
        self.last_message.pop(path, None)
        try:
            return self.original(*args, **kwargs)
        except Exception as ex:
            if isinstance(ex, RuntimeError) and str(ex).startswith("FxLMS diverged"):
                self.n_diverged += 1
                self.last_message[path] = str(ex)
            else:
                self.unexpected.append(f"{path}: {type(ex).__name__}: {ex}")
            raise

    def stop_if_unexpected(self, stage):
        require(
            not self.unexpected,
            f"{stage}: {len(self.unexpected)} unexpected exception(s), first 5: {self.unexpected[:5]}",
        )
        log(f"{stage}: no unexpected exceptions ({self.n_diverged} divergences so far)")


def evaluate(ot, recorder, mu, paths, stage):
    """objective() at a fixed mu. Also confirms every 'diverged' status is a real divergence."""
    import optuna

    trial = optuna.trial.FixedTrial({"mu": mu})
    before = recorder.n_diverged
    values = ot.objective(trial, paths)
    recorder.stop_if_unexpected(stage)
    n_status = trial.user_attrs["per_file_status"].count("diverged")
    require(
        n_status == recorder.n_diverged - before,
        f"{stage}: {n_status} files scored diverged but {recorder.n_diverged - before} "
        f"divergence exceptions seen (error raised outside run_fxlms)",
    )
    return tuple(values), dict(trial.user_attrs)


def select_trial(trials, limit):
    """Exactly the rule in optuna_tuner.run_optimization()."""
    import optuna

    valid = [t for t in trials if t.state == optuna.trial.TrialState.COMPLETE]
    require(bool(valid), "no completed trials")
    constrained = [t for t in valid if t.user_attrs.get("convergence_time_ms", 1000) <= limit]
    if constrained:
        return max(constrained, key=lambda t: t.values[0]), len(constrained)
    return min(valid, key=lambda t: t.values[1]), 0


def make_plot(study, best, limit):
    import matplotlib.pyplot as plt
    import optuna

    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    front = sorted(study.best_trials, key=lambda t: t.values[1])
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    ax.scatter([t.values[1] for t in done], [t.values[0] for t in done],
               s=30, c="#2a78d6", alpha=0.65, linewidths=0, label=f"All trials (n={len(done)})")
    ax.plot([t.values[1] for t in front], [t.values[0] for t in front], "-s", color="#eb6834",
            lw=2, ms=6, label=f"Pareto front (n={len(front)})")
    ax.axvline(limit, color="#52514e", ls="--", lw=1, label=f"Convergence limit ({limit:g} ms)")
    ax.scatter(best.values[1], best.values[0], marker="D", s=130, facecolors="none",
               edgecolors="#0b0b0b", linewidths=2, zorder=5,
               label=f"Selected μ={best.params['mu']:.5f} (trial {best.number})")
    ax.set_title("Global μ, 50 tuning files (not a test result)")
    ax.set_xlabel("Search-time batch convergence (ms), lower is better")
    ax.set_ylabel("Search-time batch attenuation (dB), higher is better")
    ax.grid(True, color="#e4e3df", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(PARETO_PNG, dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------------
def run(gate_only):
    # Project imports happen only after the protected hashes exist.
    import matplotlib

    matplotlib.use("Agg")
    import librosa
    import numpy as np
    import optuna
    import pandas as pd

    sys.path.insert(0, ROOT)
    import optuna_tuner as ot

    categories = ot.TARGET_CATEGORIES
    expected = {
        "N_TRIALS": 100,
        "SEED": 42,
        "MAX_MU_CEILING": 0.50,
        "FIXED_FILTER_LENGTH": 128,
        "MAX_ACCEPTABLE_CONVERGENCE_MS": 200.0,
    }
    for name, value in expected.items():
        require(getattr(ot, name) == value, f"constant {name}={getattr(ot, name)}, expected {value}")
    log(f"Constants verified: {expected}")
    limit = ot.MAX_ACCEPTABLE_CONVERGENCE_MS

    with open("results/optuna/study_stats.json", "r", encoding="utf-8") as f:
        stats = json.load(f)
    with open("results/optuna/optimal_params.json", "r", encoding="utf-8") as f:
        table = json.load(f)

    # ---------- STEP 1: the 50 files ----------
    df = pd.read_csv(ot.CSV_PATH)
    paths, names, meta = {}, {}, []
    for c in categories:
        sample = df[df["class"] == c].sample(n=10, random_state=ot.SEED)
        names[c] = list(sample["slice_file_name"])
        require(names[c] == stats[c]["train_files"], f"train_files mismatch for {c}")
        paths[c] = [
            os.path.join("data", "UrbanSound8K", "audio", f"fold{row['fold']}", row["slice_file_name"])
            for _, row in sample.iterrows()
        ]
        for (_, row), path in zip(sample.iterrows(), paths[c]):
            meta.append((c, row["slice_file_name"], int(row["fold"]), path))
    all_paths = [m[3] for m in meta]
    require(len(all_paths) == 50, f"expected 50 files, got {len(all_paths)}")
    require(len({m[1] for m in meta}) == 50 and len(set(all_paths)) == 50, "files are not unique")
    for path in all_paths:
        require(os.path.isfile(path), f"missing file: {path}")
        x, _ = librosa.load(path, sr=16000, duration=2.0)
        require(len(x) > 0 and bool(np.all(np.isfinite(x))), f"empty or non-finite audio: {path}")
    log("Step 1 PASS: 50 unique files match train_files (names and order); all load, non-empty, finite")
    log(f"Folds of the 50 files: {sorted({m[2] for m in meta})}")

    recorder = Recorder(ot.run_fxlms)
    ot.run_fxlms = recorder

    # ---------- STEP 2: reproduction gate ----------
    log("Step 2: reproduction gate")
    start = time.time()
    gate = {}
    gate_ok = True
    print(f"{'class':<17}{'table mu':>12}{'att dB':>12}{'stored':>12}{'conv ms':>12}{'stored':>12}"
          f"{'|d att|':>10}{'|d conv|':>10}  result")
    for c in categories:
        mu = table[c]["optimal_mu"]
        _, attrs = evaluate(ot, recorder, mu, paths[c], f"gate/{c}")
        gate[c] = attrs
        att, conv = attrs["post_hoc_attenuation_db"], attrs["post_hoc_convergence_ms"]
        s_att = table[c]["batch_avg_attenuation_db"]
        s_conv = table[c]["batch_avg_convergence_ms"]
        ok = abs(att - s_att) <= GATE_TOL and abs(conv - s_conv) <= GATE_TOL
        gate_ok = gate_ok and ok
        log(f"{c:<17}{mu:>12.8f}{att:>12.6f}{s_att:>12.6f}{conv:>12.5f}{s_conv:>12.5f}"
            f"{abs(att - s_att):>10.1e}{abs(conv - s_conv):>10.1e}  {'PASS' if ok else 'FAIL'}")
    gate_seconds = time.time() - start
    recorder.stop_if_unexpected("gate stage")
    require(gate_ok, "reproduction gate failed")
    estimate = gate_seconds * (ot.N_TRIALS + 3)  # study + gate + two 50-file re-evaluations
    log(f"Gate PASS (5/5) in {gate_seconds:.1f} s; estimated full run ~ {estimate / 60:.1f} min")
    if gate_only:
        return

    # ---------- STEP 3: tuning (one study only) ----------
    require(not os.path.exists(GLOBAL_JSON), "global_mu.json already exists")
    log(f"{STUDY_MARKER}: {ot.N_TRIALS} trials x {len(all_paths)} files, seed {ot.SEED}")
    sampler = optuna.samplers.TPESampler(seed=ot.SEED)
    study = optuna.create_study(directions=["maximize", "minimize"], sampler=sampler)
    start = time.time()

    def progress(study_, trial):
        done = trial.number + 1
        if done % 10 == 0:
            elapsed = time.time() - start
            log(f"trial {done}/{ot.N_TRIALS} done, {elapsed:.0f} s elapsed, "
                f"{recorder.n_diverged} divergences so far, {len(recorder.unexpected)} unexpected")

    study.optimize(lambda t: ot.objective(t, all_paths), n_trials=ot.N_TRIALS, callbacks=[progress])
    study_seconds = time.time() - start
    log(f"Study finished in {study_seconds:.1f} s")
    recorder.stop_if_unexpected("tuning stage")
    require(len(study.trials) == ot.N_TRIALS, f"{len(study.trials)} trials, expected {ot.N_TRIALS}")
    dist = study.trials[0].distributions["mu"]
    require(dist.low == 1e-5 and dist.high == ot.MAX_MU_CEILING and dist.log, f"unexpected mu range {dist}")

    best, n_meeting = select_trial(study.trials, limit)
    fallback = n_meeting == 0
    mu = best.params["mu"]
    n_trials_diverged = sum(
        1 for t in study.trials if "diverged" in t.user_attrs.get("per_file_status", [])
    )
    n_status_total = sum(t.user_attrs.get("per_file_status", []).count("diverged") for t in study.trials)
    gate_divergences = sum(gate[c]["per_file_status"].count("diverged") for c in categories)
    require(
        n_status_total == recorder.n_diverged - gate_divergences,
        "diverged statuses in the study do not match recorded divergence exceptions",
    )

    # ---------- STEP 4: outputs ----------
    pd.DataFrame(
        [
            {
                "trial_number": t.number,
                "mu": t.params["mu"],
                "search_attenuation_db": t.values[0] if t.values else None,
                "search_convergence_ms": t.user_attrs.get("convergence_time_ms"),
                "meets_constraint": bool(
                    t.state == optuna.trial.TrialState.COMPLETE
                    and t.user_attrs.get("convergence_time_ms", 1000) <= limit
                ),
                "state": t.state.name,
                "n_diverged_files": t.user_attrs.get("per_file_status", []).count("diverged"),
            }
            for t in study.trials
        ]
    ).to_csv(TRIALS_CSV, index=False)

    result = {
        "optimal_mu": float(mu),
        "filter_length": ot.FIXED_FILTER_LENGTH,
        "selection_criterion": SELECTION_FALLBACK if fallback else SELECTION_OK.format(limit),
        "fallback_used": fallback,
        "selected_trial_number": best.number,
        "n_trials_meeting_constraint": n_meeting,
        "n_trials_with_diverged_file": n_trials_diverged,
        "search_time_batch_attenuation_db": float(best.user_attrs["active_attenuation_db"]),
        "search_time_batch_convergence_ms": float(best.user_attrs["convergence_time_ms"]),
        "post_hoc_batch_attenuation_db": float(best.user_attrs["post_hoc_attenuation_db"]),
        "post_hoc_batch_convergence_ms": float(best.user_attrs["post_hoc_convergence_ms"]),
        "pareto_front_size": len(study.best_trials),
        "seed": ot.SEED,
        "n_trials": ot.N_TRIALS,
        "sampler": study.sampler.__class__.__name__,
        "mu_floor": dist.low,
        "mu_ceiling": dist.high,
        "n_files": len(all_paths),
        "train_files": names,
        "study_runtime_seconds": round(study_seconds, 2),
        "timestamp": datetime.now().isoformat(),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "optuna": optuna.__version__,
            "librosa": librosa.__version__,
            "pandas": pd.__version__,
        },
        "sha256": {
            "optuna_tuner.py": sha256_of("optuna_tuner.py"),
            "baseline_fxlms.py": sha256_of("baseline_fxlms.py"),
        },
    }
    with open(GLOBAL_JSON, "x", encoding="utf-8") as f:
        json.dump(result, f, indent=4)
    make_plot(study, best, limit)
    log(f"Selected trial {best.number}: mu={mu!r}, fallback={fallback}, meeting constraint={n_meeting}")

    # Per class at the selected global mu (also gives the per-file rows)
    glob, rows = {}, []
    for c in categories:
        _, attrs = evaluate(ot, recorder, mu, paths[c], f"per-class/{c}")
        glob[c] = attrs
        for i, path in enumerate(paths[c]):
            status = attrs["per_file_status"][i]
            rows.append(
                {
                    "class": c,
                    "file": names[c][i],
                    "fold": next(m[2] for m in meta if m[3] == path),
                    "raw_attenuation_db": attrs["per_file_raw_attenuation"][i],
                    "raw_convergence_ms": attrs["per_file_raw_convergence"][i],
                    "status": status,
                    "exception_message": recorder.last_message.get(path, "") if status == "diverged" else "",
                }
            )
    pd.DataFrame(rows).to_csv(PER_FILE_CSV, index=False)

    report = [
        "TUNING FILES ONLY — NOT A TEST RESULT",
        "",
        f"Global mu = {mu!r} (one value for all classes); table mu = per-class values from "
        "results/optuna/optimal_params.json",
        "Attenuation (dB) and convergence (ms) are post-hoc batch means over 10 files per class; "
        "failed files count as 0 dB and, if diverged or non-positive, 1000 ms.",
        "",
        f"{'class':<17}{'mu set':<8}{'mu':>12}{'converged':>11}{'att dB':>9}{'conv ms':>10}{'diverged':>10}",
    ]
    for c in categories:
        for label, m, a in (("table", table[c]["optimal_mu"], gate[c]), ("global", mu, glob[c])):
            status = a["per_file_status"]
            report.append(
                f"{c:<17}{label:<8}{m:>12.8f}{status.count('converged'):>8}/10"
                f"{a['post_hoc_attenuation_db']:>9.3f}{a['post_hoc_convergence_ms']:>10.2f}"
                f"{status.count('diverged'):>10}"
            )
    for label, source in (("table", gate), ("global", glob)):
        statuses = [s for c in categories for s in source[c]["per_file_status"]]
        att = np.mean([source[c]["post_hoc_attenuation_db"] for c in categories])
        conv = np.mean([source[c]["post_hoc_convergence_ms"] for c in categories])
        report.append(
            f"{'ALL (50 files)':<17}{label:<8}{'':>12}{statuses.count('converged'):>8}/50"
            f"{att:>9.3f}{conv:>10.2f}{statuses.count('diverged'):>10}"
        )
    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")
    print("\n".join(report), flush=True)
    recorder.stop_if_unexpected("per-class stage")

    # ---------- STEP 5a: exact re-evaluation ----------
    values, attrs = evaluate(ot, recorder, mu, all_paths, "check 5a")
    diff = [k for k in set(attrs) | set(best.user_attrs) if attrs.get(k) != best.user_attrs.get(k)]
    require(
        list(values) == list(best.values) and not diff,
        f"check 5a FAIL: values {values} vs {best.values}; differing user_attrs {diff}",
    )
    log(f"Check 5a PASS: objective values {values} and all {len(attrs)} user_attrs equal trial {best.number}")

    # ---------- STEP 5b: independent selection from the CSV ----------
    table_csv = pd.read_csv(TRIALS_CSV, float_precision="round_trip")
    done = table_csv[table_csv["state"] == "COMPLETE"].sort_values("trial_number")
    ok_rows = done[done["search_convergence_ms"] <= limit]
    if len(ok_rows):
        pick = ok_rows.loc[ok_rows["search_attenuation_db"].idxmax()]
    else:
        pick = done.loc[done["search_convergence_ms"].idxmin()]
    require(
        int(pick["trial_number"]) == best.number and float(pick["mu"]) == mu and len(ok_rows) == n_meeting,
        f"check 5b FAIL: CSV picks trial {int(pick['trial_number'])}, study picked {best.number}",
    )
    log(f"Check 5b PASS: CSV rule picks trial {int(pick['trial_number'])}; {len(ok_rows)} rows meet constraint")
    log(f"mu / floor = {mu / dist.low:.1f}x; ceiling / mu = {dist.high / mu:.2f}x")
    log(f"Search-time: {result['search_time_batch_attenuation_db']:.4f} dB, "
        f"{result['search_time_batch_convergence_ms']:.4f} ms")
    log(f"Post-hoc   : {result['post_hoc_batch_attenuation_db']:.4f} dB, "
        f"{result['post_hoc_batch_convergence_ms']:.4f} ms")
    log(f"Trials with >=1 diverged file: {n_trials_diverged}/{ot.N_TRIALS}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate-only", action="store_true", help="stop after the reproduction gate")
    args = parser.parse_args()
    mode = "gate-only" if args.gate_only else "full"
    os.chdir(ROOT)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    # Refusals come first so that nothing is written for a disallowed run.
    if not args.gate_only:
        if os.path.exists(GLOBAL_JSON):
            print("STOP: global_mu.json already exists; refusing to run.")
            return 1
        if os.path.exists(RUN_LOG):
            with open(RUN_LOG, "r", encoding="utf-8") as f:
                if STUDY_MARKER in f.read():
                    print("STOP: a study was already started (see run_log.txt); refusing to run again.")
                    return 1

    os.makedirs(OUT_DIR, exist_ok=True)
    log(f"=== run start, mode: {mode} ===")
    code = 0
    try:
        ensure_baseline_hashes()
        run(args.gate_only)
    except StopTask as err:
        log(f"STOP: {err}")
        code = 1
    except BaseException:
        log("STOP: unhandled error\n" + traceback.format_exc())
        code = 1
    finally:
        # Step 5c: always runs, even after a failure or STOP.
        if os.path.exists(HASH_BEFORE):
            if not check_hashes(mode):
                code = 1
        else:
            log("Hash check not possible: no baseline hash file")
            code = 1
        log(f"=== run end, mode: {mode}, exit code {code} ===")
    return code


if __name__ == "__main__":
    sys.exit(main())
