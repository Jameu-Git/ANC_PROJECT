"""P10a: paths feasibility check. Does the best (Wiener) filter depend on noise type?

DESCRIPTIVE ONLY. No FxLMS runs, no classifier, no test streams.

For each path setup (current / bandpass / causal_limited), fit the optimal 128-tap
filter by least squares (d on the filtered-reference delay-line matrix X') per class on
the FIT set (the 50 calibration source clips, folds 1-8, first 4.0 s) and on all 50 FIT
clips pooled, then evaluate NR = 10*log10(sum d^2 / sum (d - X'W)^2) per eval class on
the EVAL set (the 50 Optuna tuning files, first 2.0 s).

Judgment call (memory): the pooled 50-clip fit would need a ~3.1 GiB stacked matrix plus
lstsq's copy. W_all is therefore computed from the same least-squares problem reduced by
QR (per-clip R of [X'|d], stacked and re-factored; lstsq on the 129x129 R with rcond set to
the full problem's default eps*max(M, N)). The per-class fits use direct lstsq on the
stacked matrix as specified; the reduced method is also run for every class fit and
compared against the direct fit (max |dW| and NR difference printed).

Outputs: results/pipeline/p10a_paths_check/
"""
import csv
import json
import os
import sys
import time

import librosa
import numpy as np
import pandas as pd
from scipy.signal import firwin

from pipeline import P as P_CUR, S as S_CUR
from build_streams import CSV_PATH, STATS_PATH, clip_path

SR = 16000
N_TAPS = 128
SEG = 64000
CLASSES = ["air_conditioner", "engine_idling", "jackhammer", "siren", "street_music"]
CALIB_MANIFEST = os.path.join("streams_calib", "manifest.json")
OUT_DIR = os.path.join("results", "pipeline", "p10a_paths_check")

LOG = []


def log(msg=""):
    print(msg, flush=True)
    LOG.append(msg)


def stop(msg):
    log(f"STOP: {msg}")
    sys.exit(1)


# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
def build_paths():
    p_bp = np.concatenate([np.zeros(12), firwin(51, [100, 2500], pass_zero=False, fs=SR)])
    s_bp = np.concatenate([np.zeros(5), firwin(27, [200, 4000], pass_zero=False, fs=SR)])
    p_c = np.zeros(64)
    p_c[3], p_c[4], p_c[5] = 1.0, 0.5, 0.2
    return {
        "current": (np.asarray(P_CUR, dtype=np.float64), np.asarray(S_CUR, dtype=np.float64)),
        "bandpass": (p_bp, s_bp),
        "causal_limited": (p_c, np.asarray(S_CUR, dtype=np.float64).copy()),
    }


# -----------------------------------------------------------------------------
# Audio
# -----------------------------------------------------------------------------
def load_fit_set():
    with open(CALIB_MANIFEST, "r", encoding="utf-8") as f:
        man = json.load(f)
    segs = {}
    for st in man["streams"]:
        for g in st["segments"]:
            segs[g["file"]] = g
    out = {c: [] for c in CLASSES}
    peak_ok = 0
    for name in sorted(segs):
        g = segs[name]
        y, _ = librosa.load(clip_path(g["fold"], name), sr=SR)
        if y.dtype != np.float32 or len(y) < SEG:
            stop(f"FIT clip {name}: dtype {y.dtype}, length {len(y)}")
        y = y[:SEG].copy()
        if np.isclose(float(np.max(np.abs(y))), g["peak_abs"], rtol=0, atol=1e-7):
            peak_ok += 1
        out[g["class"]].append((name, g["fold"], g["fsID"], y))
    return out, peak_ok, len(segs)


def load_eval_set():
    df = pd.read_csv(CSV_PATH)
    with open(STATS_PATH, "r", encoding="utf-8") as f:
        stats = json.load(f)
    out = {c: [] for c in CLASSES}
    for c in CLASSES:
        for name in stats[c]["train_files"]:
            row = df[df["slice_file_name"] == name]
            if len(row) != 1:
                stop(f"EVAL file {name}: {len(row)} metadata rows")
            row = row.iloc[0]
            if row["class"] != c:
                stop(f"EVAL file {name}: metadata class {row['class']} != {c}")
            y, _ = librosa.load(clip_path(row["fold"], name), sr=SR, duration=2.0)
            out[c].append((name, int(row["fold"]), int(row["fsID"]), y))
    return out


# -----------------------------------------------------------------------------
# Regression
# -----------------------------------------------------------------------------
def clip_system(x, P, S):
    """Returns (X', d) for one clip with the first N_TAPS rows dropped (float64)."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    d = np.convolve(x, P)[:n]
    xf = np.convolve(x, S)[:n]
    xp = np.concatenate([np.zeros(N_TAPS - 1), xf])
    win = np.lib.stride_tricks.sliding_window_view(xp, N_TAPS)  # row n: x'(n-127..n)
    X = win[:, ::-1]                                            # row n: x'(n..n-127)
    return np.ascontiguousarray(X[N_TAPS:]), d[N_TAPS:].copy()


def fit_direct(clips, P, S):
    systems = [clip_system(x, P, S) for x in clips]
    X = np.vstack([s[0] for s in systems])
    d = np.concatenate([s[1] for s in systems])
    W, _, rank, sv = np.linalg.lstsq(X, d, rcond=None)
    return W, int(rank), float(sv[0] / sv[-1]), X.shape[0]


def fit_reduced(clips, P, S):
    """Same LS problem via stacked per-clip QR; rcond matched to the full problem."""
    Rs, m_total = [], 0
    for x in clips:
        X, d = clip_system(x, P, S)
        Rs.append(np.linalg.qr(np.column_stack([X, d]), mode="r"))
        m_total += X.shape[0]
    R = np.linalg.qr(np.vstack(Rs), mode="r")
    rcond = np.finfo(np.float64).eps * max(m_total, N_TAPS)
    W, _, rank, sv = np.linalg.lstsq(R[:, :N_TAPS], R[:, N_TAPS], rcond=rcond)
    return W, int(rank), float(sv[0] / sv[-1]), m_total


def nr_db(W, clips, P, S):
    num = den = 0.0
    for x in clips:
        X, d = clip_system(x, P, S)
        e = d - X @ W
        num += float(np.dot(d, d))
        den += float(np.dot(e, e))
    return 10.0 * np.log10(num / den) if den > 0 else float("inf")


# -----------------------------------------------------------------------------
def main():
    t0 = time.perf_counter()
    if os.path.exists(OUT_DIR):
        print(f"REFUSE: {OUT_DIR} already exists")
        sys.exit(1)

    log("=== P10a paths feasibility check (descriptive only) ===")
    paths = build_paths()
    log("--- paths (taps rounded to 4 decimals; nonzero taps listed as index:value) ---")
    for name, (P, S) in paths.items():
        for lab, h in (("P", P), ("S", S)):
            nz = [f"{i}:{v:.4f}" for i, v in enumerate(np.round(h, 4)) if v != 0]
            log(f"{name:<15}{lab} len={len(h):>3}  {' '.join(nz)}")

    fit, peak_ok, n_fit = load_fit_set()
    ev = load_eval_set()
    fit_files = {t[0] for c in CLASSES for t in fit[c]}
    ev_files = {t[0] for c in CLASSES for t in ev[c]}
    fit_ids = {t[2] for c in CLASSES for t in fit[c]}
    ev_ids = {t[2] for c in CLASSES for t in ev[c]}
    log("--- audio ---")
    log(f"FIT clips: {n_fit} ({', '.join(f'{c}={len(fit[c])}' for c in CLASSES)}); "
        f"folds {sorted({t[1] for c in CLASSES for t in fit[c]})}; "
        f"peak_abs matches manifest: {peak_ok}/{n_fit}")
    ev_lens = [len(t[3]) for c in CLASSES for t in ev[c]]
    log(f"EVAL clips: {len(ev_files)} ({', '.join(f'{c}={len(ev[c])}' for c in CLASSES)}); "
        f"folds {sorted({t[1] for c in CLASSES for t in ev[c]})}; "
        f"lengths min {min(ev_lens)} max {max(ev_lens)} samples; "
        f"clips < 32000: {sum(l < 32000 for l in ev_lens)}")
    log(f"FIT/EVAL overlap: files {len(fit_files & ev_files)}, fsIDs {len(fit_ids & ev_ids)}")
    if n_fit != 50 or len(ev_files) != 50 or any(len(fit[c]) != 10 or len(ev[c]) != 10 for c in CLASSES):
        stop("expected 10 FIT and 10 EVAL clips per class")

    fit_x = {c: [t[3] for t in fit[c]] for c in CLASSES}
    fit_all = [x for c in CLASSES for x in fit_x[c]]
    ev_x = {c: [t[3] for t in ev[c]] for c in CLASSES}

    results, nr_values, equiv_rows = {}, [], []
    for setup, (P, S) in paths.items():
        log(f"\n=== setup: {setup} ===")
        Ws, info = {}, {}
        for c in CLASSES:
            W, rank, cond, m = fit_direct(fit_x[c], P, S)
            W_r, rank_r, _, _ = fit_reduced(fit_x[c], P, S)
            Ws[c] = W
            info[c] = (rank, cond, m)
            equiv_rows.append((setup, c, float(np.max(np.abs(W - W_r))), rank, rank_r, W, W_r))
        W_all, rank_all, cond_all, m_all = fit_reduced(fit_all, P, S)
        for c in CLASSES:
            r, cnd, m = info[c]
            log(f"fit {c:<16} rows={m} rank={r} cond={cnd:.3e}")
        log(f"fit {'ALL (reduced)':<16} rows={m_all} rank={rank_all} cond={cond_all:.3e}")

        M = np.zeros((5, 5))
        for i, cf in enumerate(CLASSES):
            for j, ce in enumerate(CLASSES):
                M[i, j] = nr_db(Ws[cf], ev_x[ce], P, S)
        pooled = np.array([nr_db(W_all, ev_x[ce], P, S) for ce in CLASSES])
        nr_values += list(M.ravel()) + list(pooled)

        log("NR matrix (dB); rows = filter fitted on, columns = eval class")
        log(f"{'':<17}" + "".join(f"{c[:12]:>13}" for c in CLASSES))
        for i, cf in enumerate(CLASSES):
            log(f"{cf:<17}" + "".join(f"{M[i, j]:>13.2f}" for j in range(5)))

        rows = []
        for j, ce in enumerate(CLASSES):
            others = [M[i, j] for i in range(5) if i != j]
            own, best_o, worst_o = M[j, j], max(others), min(others)
            rows.append(dict(setup=setup, cls=ce, own=own, pooled=pooled[j],
                             best_other=best_o, worst_other=worst_o,
                             loss_global=own - pooled[j], loss_worst=own - worst_o))
        log(f"{'eval class':<17}{'own':>9}{'pooled':>9}{'best_oth':>10}{'worst_oth':>10}"
            f"{'loss_glob':>11}{'loss_worst':>11}")
        for r in rows:
            log(f"{r['cls']:<17}{r['own']:>9.2f}{r['pooled']:>9.2f}{r['best_other']:>10.2f}"
                f"{r['worst_other']:>10.2f}{r['loss_global']:>11.3f}{r['loss_worst']:>11.3f}")
        mlg = float(np.mean([r["loss_global"] for r in rows]))
        mlw = float(np.mean([r["loss_worst"] for r in rows]))
        log(f"{'MEAN (5 classes)':<55}{mlg:>11.3f}{mlw:>11.3f}")
        results[setup] = dict(M=M, rows=rows, mean_lg=mlg, mean_lw=mlw)

    # --- reduced-vs-direct equivalence (judgment call check) ---
    log("\n--- check: QR-reduced fit vs direct lstsq (5 class fits x 3 setups) ---")
    max_dw, max_dnr, rank_eq = 0.0, 0.0, 0
    for setup, c, dw, r, rr, W, W_r in equiv_rows:
        P, S = paths[setup]
        dnr = abs(nr_db(W, ev_x[c], P, S) - nr_db(W_r, ev_x[c], P, S))
        max_dw, max_dnr = max(max_dw, dw), max(max_dnr, dnr)
        rank_eq += int(r == rr)
    log(f"compared: {len(equiv_rows)}; equal rank: {rank_eq}/{len(equiv_rows)}; "
        f"max |W_direct - W_reduced| = {max_dw:.3e}; max |NR diff| on own eval class = {max_dnr:.3e} dB")

    # --- sanity checks ---
    log("\n--- sanity checks ---")
    n_fin = sum(np.isfinite(v) for v in nr_values)
    log(f"finite NR values: {n_fin}/{len(nr_values)}")
    Mc = results["current"]["M"]
    n_ge = int(np.sum(Mc >= 100.0))
    log(f"'current' cells >= 100 dB: {n_ge}/{Mc.size} (min {Mc.min():.2f} dB)")

    os.makedirs(OUT_DIR)
    for setup, r in results.items():
        with open(os.path.join(OUT_DIR, f"matrix_{setup}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["fitted_on\\eval"] + CLASSES)
            for i, cf in enumerate(CLASSES):
                w.writerow([cf] + [f"{v:.6f}" for v in r["M"][i]])
    with open(os.path.join(OUT_DIR, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["setup", "class", "own", "pooled", "best_other", "worst_other",
                    "loss_global", "loss_worst"])
        for setup, r in results.items():
            for row in r["rows"]:
                w.writerow([setup, row["cls"]] + [f"{row[k]:.6f}" for k in
                           ("own", "pooled", "best_other", "worst_other", "loss_global", "loss_worst")])
            w.writerow([setup, "MEAN", "", "", "", "", f"{r['mean_lg']:.6f}", f"{r['mean_lw']:.6f}"])
    with open(os.path.join(OUT_DIR, "paths.json"), "w", encoding="utf-8") as f:
        json.dump({s: {"P": P.tolist(), "S": S.tolist(), "S_hat": "= S",
                       "len_P": len(P), "len_S": len(S)} for s, (P, S) in paths.items()}, f, indent=2)

    fail = n_fin != len(nr_values) or n_ge != Mc.size
    log(f"\nrun time: {time.perf_counter() - t0:.1f} s")
    if fail:
        log("STOP: a sanity check failed (see above)")
    with open(os.path.join(OUT_DIR, "report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
