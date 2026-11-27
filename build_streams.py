"""
build_streams.py
----------------
Step 1 (candidate clips, with STOP conditions) and Step 2 (deterministic build)
of the non-stationary test streams. Run from the project root.

    python build_streams.py                 # writes to streams/
    python build_streams.py --out <folder>  # used by check_streams.py (determinism)

Refuses to write into a folder that already holds a manifest.json.
"""

import argparse
import hashlib
import json
import os
import sys

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

CSV_PATH = os.path.join("data", "UrbanSound8K", "metadata", "UrbanSound8K.csv")
AUDIO_DIR = os.path.join("data", "UrbanSound8K", "audio")
STATS_PATH = os.path.join("results", "optuna", "study_stats.json")

CLASSES = ["air_conditioner", "engine_idling", "jackhammer", "siren", "street_music"]
FOLDS = [9, 10]
SR = 16000
SEG = 64000            # T_SEG = 4.0 s
XF = 800               # 50 ms equal-power crossfade
STEP = SEG - XF        # 63,200: segment i starts at i * STEP
FRAME = 1600           # 100 ms
RMS_MIN = 1e-3
MAX_SILENT = 4         # of 40 frames
MIN_CLIPS, MIN_FSIDS = 6, 4
SEED = 42

TRIPLET = ["engine_idling", "siren", "jackhammer"]
CONFUSION = [
    ["air_conditioner", "jackhammer"],
    ["jackhammer", "air_conditioner"],
    ["air_conditioner", "street_music"],
    ["siren", "street_music"],
]
N_A, N_B = 10, 5
WAV_STREAMS = ["A_00", "B_00", "C_00"]


def stop(msg):
    print(f"STOP: {msg}")
    sys.exit(1)


def clip_path(fold, name):
    return os.path.join(AUDIO_DIR, f"fold{int(fold)}", name)


def candidate_clips():
    """Step 1. Returns {class: [clip dict, ...]} of eligible clips, sorted by filename."""
    df = pd.read_csv(CSV_PATH)
    with open(STATS_PATH, "r", encoding="utf-8") as f:
        stats = json.load(f)
    tuning = {n for c in stats for n in stats[c]["train_files"]}
    tuning_rows = df[df["slice_file_name"].isin(tuning)]
    if len(tuning) != 50 or len(tuning_rows) != 50:
        stop(f"expected 50 unique tuning files with metadata, got {len(tuning)} / {len(tuning_rows)}")
    tuning_ids = set(int(x) for x in tuning_rows["fsID"])

    print("=== STEP 1: candidate clips (folds 9-10) ===")
    print(f"tuning files: {len(tuning)}; distinct tuning fsIDs: {len(tuning_ids)}")
    print(f"{'class':<17}{'total':>6}{'tuning':>8}{'sameID':>8}{'length':>8}{'silence':>9}"
          f"{'eligible':>10}{'fsIDs':>7}")

    eligible = {}
    failures = []
    for cls in CLASSES:
        rows = df[(df["class"] == cls) & df["fold"].isin(FOLDS)].sort_values("slice_file_name")
        n_tune = n_id = n_len = n_sil = 0
        ok = []
        for _, r in rows.iterrows():
            name = r["slice_file_name"]
            if name in tuning:
                n_tune += 1
                continue
            if int(r["fsID"]) in tuning_ids:
                n_id += 1
                continue
            y, _ = librosa.load(clip_path(r["fold"], name), sr=SR)
            if len(y) < SEG:
                n_len += 1
                continue
            seg = y[:SEG]
            frames = seg.astype(np.float64).reshape(SEG // FRAME, FRAME)
            if int((np.sqrt(np.mean(frames ** 2, axis=1)) < RMS_MIN).sum()) > MAX_SILENT:
                n_sil += 1
                continue
            ok.append({"class": cls, "file": name, "fold": int(r["fold"]),
                       "fsID": int(r["fsID"]), "audio": seg.copy()})
        eligible[cls] = ok
        n_ids = len({c["fsID"] for c in ok})
        print(f"{cls:<17}{len(rows):>6}{n_tune:>8}{n_id:>8}{n_len:>8}{n_sil:>9}{len(ok):>10}{n_ids:>7}")
        if len(ok) < MIN_CLIPS or n_ids < MIN_FSIDS:
            failures.append(f"{cls}: {len(ok)} clips, {n_ids} fsIDs")
    if failures:
        stop(f"fewer than {MIN_CLIPS} clips or {MIN_FSIDS} fsIDs -> " + "; ".join(failures))
    return eligible


def round_robin_queue(clips, rng):
    """Shuffle fsIDs and the clips inside each fsID, then interleave across fsIDs."""
    groups = {}
    for c in clips:                       # clips arrive sorted by filename
        groups.setdefault(c["fsID"], []).append(c)
    ids = list(groups)
    ids = [ids[i] for i in rng.permutation(len(ids))]
    shuffled = {i: [groups[i][j] for j in rng.permutation(len(groups[i]))] for i in ids}
    queue = []
    depth = 0
    while len(queue) < len(clips):
        queue.extend(shuffled[i][depth] for i in ids if depth < len(shuffled[i]))
        depth += 1
    return queue


def assemble(clips):
    n = len(clips)
    length = n * SEG - (n - 1) * XF
    out = np.zeros(length, dtype=np.float32)
    theta = np.linspace(0.0, np.pi / 2, XF)
    fade_out, fade_in = np.cos(theta), np.sin(theta)
    segments = []
    for i, c in enumerate(clips):
        start = i * STEP
        y = c["audio"]
        if i == 0:
            out[:SEG] = y
        else:
            mix = out[start:start + XF].astype(np.float64) * fade_out \
                + y[:XF].astype(np.float64) * fade_in
            out[start:start + XF] = mix.astype(np.float32)
            out[start + XF:start + SEG] = y[XF:]
        y64 = y.astype(np.float64)
        segments.append({
            "class": c["class"], "file": c["file"], "fold": c["fold"], "fsID": c["fsID"],
            "stream_start": start, "stream_end": start + SEG,
            "pure_start": 0 if i == 0 else start + XF,
            "pure_end": length if i == n - 1 else start + SEG - XF,
            "peak_abs": float(np.max(np.abs(y))),
            "rms_0_2s": float(np.sqrt(np.mean(y64[:2 * SR] ** 2))),
            "rms_2_4s": float(np.sqrt(np.mean(y64[2 * SR:SEG] ** 2))),
        })
    boundaries = np.array([i * STEP + XF // 2 for i in range(1, n)], dtype=np.int64)
    return out, boundaries, segments


def build(out_dir):
    if os.path.exists(os.path.join(out_dir, "manifest.json")):
        stop(f"{out_dir} already holds a manifest.json; not overwriting")
    eligible = candidate_clips()

    rng = np.random.default_rng(SEED)
    # rng order: per-class queues (label order), then the family-A permutations.
    queues = {cls: round_robin_queue(eligible[cls], rng) for cls in CLASSES}
    plan = [(f"A_{i:02d}", "all5", [CLASSES[j] for j in rng.permutation(len(CLASSES))])
            for i in range(N_A)]
    plan += [(f"B_{i:02d}", "triplet", list(TRIPLET)) for i in range(N_B)]
    plan += [(f"C_{i:02d}", "confusion", list(p)) for i, p in enumerate(CONFUSION)]

    need = {cls: sum(seq.count(cls) for _, _, seq in plan) for cls in CLASSES}
    short = {c: (need[c], len(queues[c])) for c in CLASSES if need[c] > len(queues[c])}
    if short:
        stop(f"clip reuse would be needed (needed, available): {short}")

    print("\n=== STEP 2: build ===")
    print("segments needed per class: " + ", ".join(f"{c}={need[c]}" for c in CLASSES)
          + f"; total {sum(need.values())}")

    os.makedirs(out_dir, exist_ok=True)
    used = {cls: 0 for cls in CLASSES}
    manifest = {"sr": SR, "segment_samples": SEG, "crossfade_samples": XF, "seed": SEED,
                "class_names": CLASSES, "streams": []}
    for name, family, seq in plan:
        clips = []
        for cls in seq:
            clips.append(queues[cls][used[cls]])
            used[cls] += 1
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
        if name in WAV_STREAMS:
            sf.write(os.path.join(out_dir, f"{name}.wav"), audio, SR, subtype="FLOAT")
        manifest["streams"].append({
            "name": name, "family": family, "length_samples": int(len(audio)),
            "length_s": len(audio) / SR, "npz_sha256": sha, "segments": segments})
        print(f"{name}  {family:<9} {len(audio):>7} samples  " + " -> ".join(seq))

    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    with open(os.path.join(out_dir, "README.txt"), "w", encoding="utf-8") as f:
        f.write(
            "Non-stationary test streams built by build_streams.py (seed 42); load with stream_utils.py.\n"
            "A_xx = all 5 classes, B_xx = engine_idling->siren->jackhammer, C_xx = confusion pairs.\n"
            "Clips: UrbanSound8K folds 9-10, first 4.0 s, 16 kHz float32, no normalization or noise;\n"
            "recordings used for mu tuning excluded; clips with >4 of 40 silent 100 ms frames excluded.\n"
            "50 ms equal-power crossfades; ground-truth boundary = crossfade midpoint; see manifest.json.\n")
    n_bound = sum(len(s["segments"]) - 1 for s in manifest["streams"])
    n_files = len({g["file"] for s in manifest["streams"] for g in s["segments"]})
    print(f"streams: {len(manifest['streams'])}; boundaries: {n_bound}; distinct clips used: {n_files}")
    print(f"written to {os.path.abspath(out_dir)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="streams")
    build(parser.parse_args().out)
