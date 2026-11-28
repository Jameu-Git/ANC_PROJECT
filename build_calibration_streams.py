"""
build_calibration_streams.py
----------------------------
P06: build the 10 calibration streams (folds 1-8) in streams_calib/. These are
not test data and the classifier is never run on them. Run from the project root.

    python build_calibration_streams.py                 # writes to streams_calib/
    python build_calibration_streams.py --out <folder>  # used by the determinism check

Refuses to write into a folder that already holds a manifest.json.

Imported unchanged from build_streams.py: the paths, signal constants,
clip_path, round_robin_queue and assemble. Reimplemented here: the eligibility
filter (build_streams.candidate_clips is fixed to folds 9-10) and the npz /
manifest writing (inside build_streams.build).
"""

import argparse
import hashlib
import json
import os
import sys

import librosa
import numpy as np
import pandas as pd

from build_streams import (CSV_PATH, STATS_PATH, CLASSES, SR, SEG, XF, FRAME, RMS_MIN,
                           MAX_SILENT, SEED, clip_path, round_robin_queue, assemble)

OUT_DIR = "streams_calib"
FOLDS = list(range(1, 9))
TEST_FOLDS = [9, 10]
N_STREAMS = 10
MIN_CLIPS, MIN_FSIDS = 10, 4

_LOG = []


def log(msg=""):
    print(msg, flush=True)
    _LOG.append(msg)


def stop(msg):
    log(f"STOP: {msg}")
    sys.exit(1)


def class_order(i):
    """Class indices of stream i (fixed, not random)."""
    step = 1 if i < 5 else 2
    return [(i % 5 + step * k) % 5 for k in range(5)]


def candidate_clips():
    """Returns {class: [clip dict without audio, ...]} of eligible clips, sorted by filename."""
    df = pd.read_csv(CSV_PATH)
    with open(STATS_PATH, "r", encoding="utf-8") as f:
        stats = json.load(f)
    tuning = {n for c in stats for n in stats[c]["train_files"]}
    tuning_rows = df[df["slice_file_name"].isin(tuning)]
    if len(tuning) != 50 or len(tuning_rows) != 50:
        stop(f"expected 50 unique tuning files with metadata, got {len(tuning)} / {len(tuning_rows)}")
    tuning_ids = set(int(x) for x in tuning_rows["fsID"])
    test_ids = set(int(x) for x in df[df["fold"].isin(TEST_FOLDS)]["fsID"])

    log("=== STEP 2: candidate clips (folds 1-8) ===")
    log(f"tuning files: {len(tuning)}; distinct tuning fsIDs: {len(tuning_ids)}")
    log(f"{'class':<17}{'total':>6}{'(1)tuning':>11}{'(2)sameID':>11}{'(3)in9-10':>11}"
        f"{'(4)length':>11}{'(5)silence':>12}{'eligible':>10}{'fsIDs':>7}")

    eligible = {}
    failures = []
    for cls in CLASSES:
        rows = df[(df["class"] == cls) & df["fold"].isin(FOLDS)].sort_values("slice_file_name")
        n_tune = n_id = n_test = n_len = n_sil = 0
        ok = []
        for _, r in rows.iterrows():
            name = r["slice_file_name"]
            if name in tuning:
                n_tune += 1
                continue
            if int(r["fsID"]) in tuning_ids:
                n_id += 1
                continue
            if int(r["fsID"]) in test_ids:
                n_test += 1
                continue
            y, _ = librosa.load(clip_path(r["fold"], name), sr=SR)
            if len(y) < SEG:
                n_len += 1
                continue
            frames = y[:SEG].astype(np.float64).reshape(SEG // FRAME, FRAME)
            if int((np.sqrt(np.mean(frames ** 2, axis=1)) < RMS_MIN).sum()) > MAX_SILENT:
                n_sil += 1
                continue
            ok.append({"class": cls, "file": name, "fold": int(r["fold"]), "fsID": int(r["fsID"])})
        eligible[cls] = ok
        n_ids = len({c["fsID"] for c in ok})
        log(f"{cls:<17}{len(rows):>6}{n_tune:>11}{n_id:>11}{n_test:>11}{n_len:>11}{n_sil:>12}"
            f"{len(ok):>10}{n_ids:>7}")
        if len(ok) < MIN_CLIPS or n_ids < MIN_FSIDS:
            failures.append(f"{cls}: {len(ok)} clips, {n_ids} fsIDs")
    if failures:
        stop(f"fewer than {MIN_CLIPS} clips or {MIN_FSIDS} fsIDs -> " + "; ".join(failures))
    return eligible


def build(out_dir):
    if os.path.exists(os.path.join(out_dir, "manifest.json")):
        stop(f"{out_dir} already holds a manifest.json; not overwriting")
    eligible = candidate_clips()

    rng = np.random.default_rng(SEED)
    # rng use: per-class queues in label order, nothing else (class orders are fixed).
    queues = {cls: round_robin_queue(eligible[cls], rng) for cls in CLASSES}
    plan = [(f"CAL_{i:02d}", [CLASSES[j] for j in class_order(i)]) for i in range(N_STREAMS)]

    log("\n=== STEP 3: build ===")
    new_class = {c: 0 for c in CLASSES}
    for name, seq in plan:
        log(f"{name}  {class_order(int(name[-2:]))}  " + " -> ".join(seq))
        for cls in seq[1:]:
            new_class[cls] += 1
    log("new-class boundaries per class: " + ", ".join(f"{c}={n}" for c, n in new_class.items())
        + f"; total {sum(new_class.values())}")

    os.makedirs(out_dir, exist_ok=True)
    used = {cls: 0 for cls in CLASSES}
    chosen = {cls: [] for cls in CLASSES}
    manifest = {"sr": SR, "segment_samples": SEG, "crossfade_samples": XF, "seed": SEED,
                "class_names": CLASSES, "streams": []}
    for name, seq in plan:
        clips = []
        for cls in seq:
            c = dict(queues[cls][used[cls]])
            used[cls] += 1
            chosen[cls].append(c)
            y, _ = librosa.load(clip_path(c["fold"], c["file"]), sr=SR)
            c["audio"] = y[:SEG].copy()
            clips.append(c)
        audio, boundaries, segments = assemble(clips)
        npz_path = os.path.join(out_dir, f"{name}.npz")
        np.savez(npz_path,
                 audio=audio,
                 sr=np.int64(SR),
                 boundaries_samples=boundaries,
                 boundaries_s=boundaries / SR,
                 segments_json=np.array(json.dumps(segments)),
                 class_names=np.array(CLASSES))
        with open(npz_path, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        manifest["streams"].append({
            "name": name, "family": "calib_all5", "length_samples": int(len(audio)),
            "length_s": len(audio) / SR,
            "boundaries_samples": [int(b) for b in boundaries],
            "boundaries_s": [int(b) / SR for b in boundaries],
            "npz_sha256": sha,
            "segments": [{**g, "source_start": 0, "source_end": SEG} for g in segments]})
        log(f"{name}  {len(audio)} samples  boundaries {[int(b) for b in boundaries]}  sha256 {sha[:16]}...")

    log("\nclips used per class (segments / distinct fsIDs / segments per fold 1-8)")
    for cls in CLASSES:
        folds = [sum(c["fold"] == k for c in chosen[cls]) for k in FOLDS]
        log(f"{cls:<17}{len(chosen[cls]):>3} /{len({c['fsID'] for c in chosen[cls]}):>3} / "
            + " ".join(f"f{k}={n}" for k, n in zip(FOLDS, folds)))

    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    with open(os.path.join(out_dir, "README.txt"), "w", encoding="utf-8") as f:
        f.write(
            "Calibration streams CAL_00..CAL_09 built by build_calibration_streams.py (P06).\n"
            "Purpose: calibrate the speed threshold and check stability with the tuned global mu\n"
            "(V10 Section 15.11, decision 8). Load with stream_utils.load_stream(name, 'streams_calib').\n"
            "not test data; the classifier is never run on these streams\n"
            "Source: UrbanSound8K folds 1-8, first 4.0 s, 16 kHz float32, no duration cap, no\n"
            "normalization, level matching, clipping or added noise.\n"
            "Exclusions, in order: the 50 mu-tuning files; clips sharing an fsID with a tuning file;\n"
            "clips whose fsID also occurs in folds 9-10; shorter than 64,000 samples; more than 4 of\n"
            "40 non-overlapping 100 ms frames with RMS < 1e-3.\n"
            "Seed: 42 (numpy default_rng; clip selection round-robin across recordings).\n"
            "Class orders are fixed: CAL_0i = (i+k) mod 5, CAL_0(5+i) = (i+2k) mod 5, k = 0..4.\n"
            "50 ms equal-power crossfades; ground-truth boundary = crossfade midpoint; see manifest.json.\n")
    n_bound = sum(len(s["segments"]) - 1 for s in manifest["streams"])
    n_files = len({g["file"] for s in manifest["streams"] for g in s["segments"]})
    log(f"streams: {len(manifest['streams'])}; boundaries: {n_bound}; distinct clips used: {n_files}")
    log(f"written to {os.path.abspath(out_dir)}")
    with open(os.path.join(out_dir, "build_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(_LOG) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=OUT_DIR)
    build(parser.parse_args().out)
