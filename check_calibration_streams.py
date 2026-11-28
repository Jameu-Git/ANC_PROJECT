"""
check_calibration_streams.py
----------------------------
P06: protection hashes and validation of the calibration streams. Run from the
project root.

    python check_calibration_streams.py --snapshot   # Step 0, before building
    python check_calibration_streams.py              # Steps 4 and 5

Expected values are declared here independently of the builder. Imported: report
and sha_of (check_streams.py), load_stream (stream_utils.py). The determinism
rebuild goes to a new temporary folder, which this script deletes afterwards.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

import librosa
import numpy as np
import pandas as pd

from check_streams import report, sha_of
from stream_utils import load_stream

OUT_DIR = "streams_calib"
BEFORE_PATH = os.path.join(OUT_DIR, "hashes_before.json")
PROTECTED_DIRS = ["streams", os.path.join("models", "final"),
                  os.path.join("results", "optuna"), os.path.join("results", "optuna_global")]
PROTECTED_FILES = ["build_streams.py", "check_streams.py", "stream_utils.py",
                   "pipeline.py", "stream_metrics.py"]

CSV_PATH = os.path.join("data", "UrbanSound8K", "metadata", "UrbanSound8K.csv")
AUDIO_DIR = os.path.join("data", "UrbanSound8K", "audio")
STATS_PATH = os.path.join("results", "optuna", "study_stats.json")
CLASSES = ["air_conditioner", "engine_idling", "jackhammer", "siren", "street_music"]
SR, SEG, XF, STEP = 16000, 64000, 800, 63200
LENGTH = 316800
BOUNDARIES = [63600, 126800, 190000, 253200]
NAMES = [f"CAL_{i:02d}" for i in range(10)]
ORDERS = [[0, 1, 2, 3, 4], [1, 2, 3, 4, 0], [2, 3, 4, 0, 1], [3, 4, 0, 1, 2], [4, 0, 1, 2, 3],
          [0, 2, 4, 1, 3], [1, 3, 0, 2, 4], [2, 4, 1, 3, 0], [3, 0, 2, 4, 1], [4, 1, 3, 0, 2]]

_LOG = []


def log(msg=""):
    print(msg, flush=True)
    _LOG.append(msg)


def check(letter, problems, count, note):
    """report() plus a log line; zero checked items is a failure."""
    problems = list(problems)
    if count == 0:
        problems.append("zero items checked")
    ok = report(letter, problems, f"{note} [checked: {count}]")
    _LOG.append(f"[{'PASS' if ok else 'FAIL'}] ({letter}) {note} [checked: {count}]")
    _LOG.extend(f"       {p}" for p in problems)
    return ok


def protected_hashes():
    paths = list(PROTECTED_FILES)
    for d in PROTECTED_DIRS:
        for root, _, files in os.walk(d):
            paths.extend(os.path.join(root, f) for f in files)
    return {p.replace(os.sep, "/"): sha_of(p) for p in sorted(paths)}


def snapshot():
    if os.path.exists(BEFORE_PATH):
        print(f"STOP: {BEFORE_PATH} already exists; not overwriting")
        sys.exit(1)
    os.makedirs(OUT_DIR, exist_ok=True)
    hashes = protected_hashes()
    with open(BEFORE_PATH, "w", encoding="utf-8") as f:
        json.dump(hashes, f, indent=2)
    print(f"STEP 0: SHA-256 of {len(hashes)} protected files written to {BEFORE_PATH}")
    for d in PROTECTED_DIRS:
        prefix = d.replace(os.sep, "/") + "/"
        print(f"  {prefix}: {sum(p.startswith(prefix) for p in hashes)}")
    print(f"  single files: {len(PROTECTED_FILES)}")


def hash_check():
    with open(BEFORE_PATH, "r", encoding="utf-8") as f:
        before = json.load(f)
    after = protected_hashes()
    changed = sorted(p for p in before if p in after and before[p] != after[p])
    missing = sorted(set(before) - set(after))
    added = sorted(set(after) - set(before))
    matched = sum(after.get(p) == h for p, h in before.items())
    ok = bool(before) and not (changed or missing or added)
    lines = [f"[{'PASS' if ok else 'FAIL'}] protected files: {matched}/{len(before)} SHA-256 match; "
             f"changed {len(changed)}, missing {len(missing)}, added {len(added)}"]
    lines += [f"  changed: {p}" for p in changed]
    lines += [f"  missing: {p}" for p in missing]
    lines += [f"  added: {p}" for p in added]
    with open(os.path.join(OUT_DIR, "hash_check.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    for line in lines:
        log(line)
    return ok


def validate():
    with open(os.path.join(OUT_DIR, "manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)
    entries = {s["name"]: s for s in manifest["streams"]}
    names = [s["name"] for s in manifest["streams"]]
    streams = {n: load_stream(n, OUT_DIR) for n in names}

    df = pd.read_csv(CSV_PATH)
    meta = df.set_index("slice_file_name")
    with open(STATS_PATH, "r", encoding="utf-8") as f:
        stats = json.load(f)
    tuning = {n for c in stats for n in stats[c]["train_files"]}
    tuning_ids = set(df[df["slice_file_name"].isin(tuning)]["fsID"])
    test_ids = set(df[df["fold"].isin([9, 10])]["fsID"])
    segs = [(n, g) for n in names for g in streams[n]["segments"]]

    # (a) source clips (against the metadata CSV) and fixed class order
    bad = []
    if len(tuning) != 50:
        bad.append(f"tuning files {len(tuning)} != 50")
    if names != NAMES:
        bad.append(f"stream names {names}")
    for n, g in segs:
        m = meta.loc[g["file"]]
        tag = f"{n} {g['file']}"
        if (int(m["fold"]), m["class"], int(m["fsID"])) != (g["fold"], g["class"], g["fsID"]):
            bad.append(f"{tag}: segment table disagrees with metadata")
        if m["fold"] not in range(1, 9):
            bad.append(f"{tag}: fold {m['fold']}")
        if m["class"] not in CLASSES:
            bad.append(f"{tag}: class {m['class']}")
        if g["file"] in tuning:
            bad.append(f"{tag}: tuning file")
        if m["fsID"] in tuning_ids:
            bad.append(f"{tag}: shares fsID with a tuning file")
        if m["fsID"] in test_ids:
            bad.append(f"{tag}: fsID also in folds 9-10")
    files = [g["file"] for _, g in segs]
    if len(files) != len(set(files)):
        bad.append(f"clips used twice: {len(files) - len(set(files))}")
    if len(files) != 50:
        bad.append(f"segments {len(files)} != 50")
    for n, order in zip(NAMES, ORDERS):
        got = [meta.loc[g["file"]]["class"] for g in streams[n]["segments"]] if n in streams else []
        if got != [CLASSES[j] for j in order] or sorted(order) != list(range(5)):
            bad.append(f"{n}: class order {got}")
    ok = [check("a", bad, len(files), f"source clips ({len(set(files))} distinct files) and "
                                      f"class order of {len(names)} streams")]

    # fresh source audio for (b) and (d)
    src = {}
    for _, g in segs:
        p = os.path.join(AUDIO_DIR, f"fold{int(meta.loc[g['file']]['fold'])}", g["file"])
        src[g["file"]], _ = librosa.load(p, sr=SR)

    # (b) pure regions bit-identical to the source
    bad, n_regions, n_samples = [], 0, 0
    for n, g in segs:
        s, e, off = g["pure_start"], g["pure_end"], g["stream_start"]
        a = streams[n]["audio"][s:e]
        b = src[g["file"]][s - off:e - off]
        n_regions += 1
        n_samples += len(a)
        if len(a) == 0 or a.dtype != b.dtype or not np.array_equal(a, b):
            bad.append(f"{n} {g['file']}: pure region differs (dtype {a.dtype}/{b.dtype})")
    ok.append(check("b", bad, n_regions, f"pure regions bit-identical, {n_samples} samples compared"))

    # (c) lengths, boundaries, positions, npz format, npz vs manifest
    bad, n_bound = [], 0
    ref = load_npz_format(os.path.join("streams", "A_00.npz"))
    for n in names:
        st, g, m = streams[n], streams[n]["segments"], entries[n]
        b = [int(x) for x in st["boundaries_samples"]]
        n_bound += len(b)
        if len(st["audio"]) != LENGTH or m["length_samples"] != LENGTH:
            bad.append(f"{n}: length {len(st['audio'])} (manifest {m['length_samples']})")
        if b != BOUNDARIES or m["boundaries_samples"] != BOUNDARIES:
            bad.append(f"{n}: boundaries {b} (manifest {m['boundaries_samples']})")
        want_s = np.array(BOUNDARIES) / SR
        if not (np.array_equal(st["boundaries_s"], want_s)
                and np.array_equal(m["boundaries_s"], want_s)):
            bad.append(f"{n}: boundaries_s")
        if len(g) != 5 or len(m["segments"]) != 5:
            bad.append(f"{n}: segment count")
        for i, seg in enumerate(g):
            want = (i * STEP, i * STEP + SEG, 0 if i == 0 else i * STEP + XF,
                    LENGTH if i == 4 else i * STEP + SEG - XF)
            if (seg["stream_start"], seg["stream_end"], seg["pure_start"], seg["pure_end"]) != want:
                bad.append(f"{n}: segment {i} positions")
        if [{**seg, "source_start": 0, "source_end": SEG} for seg in g] != m["segments"]:
            bad.append(f"{n}: npz segment table differs from manifest")
        if load_npz_format(os.path.join(OUT_DIR, f"{n}.npz")) != ref:
            bad.append(f"{n}: npz keys/dtypes/shapes differ from streams/A_00.npz")
        if st["audio"].dtype != np.float32 or st["sr"] != SR or st["class_names"] != CLASSES:
            bad.append(f"{n}: dtype, sr or class_names")
    if n_bound != 40:
        bad.append(f"boundary count {n_bound}")
    ok.append(check("c", bad, len(names), f"lengths, {n_bound} boundaries, positions, npz format "
                                          f"(vs streams/A_00.npz) and manifest agreement"))

    # (d) crossfades
    bad, worst, n_xf = [], 0.0, 0
    theta = np.linspace(0.0, np.pi / 2, XF)
    for n in names:
        g = streams[n]["segments"]
        for i in range(1, len(g)):
            s = g[i]["stream_start"]
            mix = (src[g[i - 1]["file"]][SEG - XF:SEG].astype(np.float64) * np.cos(theta)
                   + src[g[i]["file"]][:XF].astype(np.float64) * np.sin(theta))
            d = float(np.max(np.abs(streams[n]["audio"][s:s + XF].astype(np.float64) - mix)))
            n_xf += 1
            worst = max(worst, d)
            if not d <= 1e-6:
                bad.append(f"{n} crossfade {i}: max diff {d:.3e}")
    ok.append(check("d", bad, n_xf, f"crossfades equal the cos/sin mix, max diff {worst:.3e} (tol 1e-6)"))

    # (e) determinism: rebuild in a separate process
    tmp = tempfile.mkdtemp(prefix="streams_calib_rebuild_")
    bad, n_same = [], 0
    try:
        run = subprocess.run([sys.executable, "build_calibration_streams.py", "--out", tmp],
                             capture_output=True, text=True)
        if run.returncode != 0:
            bad.append(f"rebuild exited {run.returncode}: {run.stdout[-500:]} {run.stderr[-500:]}")
        else:
            rebuilt = sorted(f[:-4] for f in os.listdir(tmp) if f.endswith(".npz"))
            if rebuilt != NAMES:
                bad.append(f"rebuilt stream names differ: {rebuilt}")
            for n in names:
                h_disk = sha_of(os.path.join(OUT_DIR, f"{n}.npz"))
                h_new = sha_of(os.path.join(tmp, f"{n}.npz"))
                if h_disk == h_new == entries[n]["npz_sha256"]:
                    n_same += 1
                else:
                    bad.append(f"{n}: SHA-256 differs (disk/manifest/rebuild)")
    finally:
        shutil.rmtree(tmp)
    if os.path.exists(tmp):
        bad.append(f"temporary folder not deleted: {tmp}")
    ok.append(check("e", bad, n_same, f"npz SHA-256 identical (disk, manifest, separate-process "
                                      f"rebuild); temporary folder deleted: {not os.path.exists(tmp)}"))

    # (f) finite values
    bad = [f"{n}: non-finite values" for n in names if not np.isfinite(streams[n]["audio"]).all()]
    n_vals = sum(streams[n]["audio"].size for n in names)
    ok.append(check("f", bad, len(names), f"no NaN/inf in {n_vals} samples"))

    # levels (descriptive)
    log("\nlevels (descriptive)")
    items = [f"{n}={float(np.max(np.abs(streams[n]['audio']))):.6f}" for n in names]
    for i in range(0, len(items), 5):
        log("  peak |x|: " + "  ".join(items[i:i + 5]))
    over = {n: int((np.abs(streams[n]["audio"]) > 1.0).sum()) for n in names}
    log(f"  samples with |x| > 1: total {sum(over.values())}; "
        f"per stream (non-zero only): { {n: c for n, c in over.items() if c} }")
    rms = [(float(np.sqrt(np.mean(src[g['file']][:SEG].astype(np.float64) ** 2))), n, g) for n, g in segs]
    lo, hi = min(rms, key=lambda r: r[0]), max(rms, key=lambda r: r[0])
    for label, (v, n, g) in (("min", lo), ("max", hi)):
        log(f"  segment RMS {label} {v:.6f}  ({n} {g['class']} {g['file']})")
    log(f"  max/min ratio over {len(rms)} segments: {20 * np.log10(hi[0] / lo[0]):.2f} dB")
    log(f"\nRESULT: {sum(ok)}/{len(ok)} checks passed")
    return all(ok)


def load_npz_format(path):
    """{key: (dtype kind or dtype, shape)}; string widths depend on content and are ignored."""
    with np.load(path, allow_pickle=False) as z:
        return {k: ("U" if z[k].dtype.kind == "U" else z[k].dtype.str, z[k].shape) for k in z.files}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", action="store_true")
    if parser.parse_args().snapshot:
        snapshot()
        return
    checks_ok = validate()
    log("\n=== STEP 5: protection check ===")
    hashes_ok = hash_check()
    with open(os.path.join(OUT_DIR, "check_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(_LOG) + "\n")
    if not (checks_ok and hashes_ok):
        sys.exit(1)


if __name__ == "__main__":
    main()
