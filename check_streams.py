"""
check_streams.py
----------------
Step 3: validate the streams in streams/. Prints PASS/FAIL for checks a-f and
exits non-zero if any fails. Expected values are declared here independently of
the builder. The determinism rebuild goes to a new system temp folder (left in place).
"""

import hashlib
import json
import os
import subprocess
import sys
import tempfile

import librosa
import numpy as np
import pandas as pd

from stream_utils import STREAMS_DIR, load_stream

CSV_PATH = os.path.join("data", "UrbanSound8K", "metadata", "UrbanSound8K.csv")
AUDIO_DIR = os.path.join("data", "UrbanSound8K", "audio")
STATS_PATH = os.path.join("results", "optuna", "study_stats.json")
CLASSES = ["air_conditioner", "engine_idling", "jackhammer", "siren", "street_music"]
SR, SEG, XF, STEP = 16000, 64000, 800, 63200
EXPECTED_LEN = {"A": 316800, "B": 190400, "C": 127200}
EXPECTED_COUNT = {"A": 10, "B": 5, "C": 4}
EXPECTED_STREAMS, EXPECTED_BOUNDARIES, EXPECTED_SEGMENTS = 19, 54, 73


def report(letter, problems, note):
    ok = not problems
    print(f"[{'PASS' if ok else 'FAIL'}] ({letter}) {note}")
    for p in problems[:20]:
        print(f"       {p}")
    if len(problems) > 20:
        print(f"       ... {len(problems) - 20} more")
    return ok


def sha_of(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    with open(os.path.join(STREAMS_DIR, "manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)
    names = [s["name"] for s in manifest["streams"]]
    streams = {n: load_stream(n) for n in names}

    df = pd.read_csv(CSV_PATH)
    meta = df.set_index("slice_file_name")
    with open(STATS_PATH, "r", encoding="utf-8") as f:
        stats = json.load(f)
    tuning = {n for c in stats for n in stats[c]["train_files"]}
    tuning_ids = set(df[df["slice_file_name"].isin(tuning)]["fsID"])
    train_ids = set(df[df["fold"].isin(range(1, 9))]["fsID"])
    segs = [(n, g) for n in names for g in streams[n]["segments"]]

    # (a) source clips, verified against the metadata CSV
    bad = []
    for n, g in segs:
        m = meta.loc[g["file"]]
        tag = f"{n} {g['file']}"
        if (int(m["fold"]), m["class"], int(m["fsID"])) != (g["fold"], g["class"], g["fsID"]):
            bad.append(f"{tag}: segment table disagrees with metadata")
        if m["fold"] not in (9, 10):
            bad.append(f"{tag}: fold {m['fold']}")
        if m["class"] not in CLASSES:
            bad.append(f"{tag}: class {m['class']}")
        if g["file"] in tuning:
            bad.append(f"{tag}: tuning file")
        if m["fsID"] in tuning_ids:
            bad.append(f"{tag}: shares fsID with a tuning file")
        if m["fsID"] in train_ids:
            bad.append(f"{tag}: fsID also in folds 1-8")
    files = [g["file"] for _, g in segs]
    if len(files) != len(set(files)):
        bad.append(f"clips used twice: {len(files) - len(set(files))}")
    if len(files) != EXPECTED_SEGMENTS:
        bad.append(f"segments {len(files)} != {EXPECTED_SEGMENTS}")
    ok = [report("a", bad, f"source clips: {len(files)} segments, {len(set(files))} distinct files")]

    # fresh source audio for (b) and (d)
    src = {}
    for _, g in segs:
        p = os.path.join(AUDIO_DIR, f"fold{int(meta.loc[g['file']]['fold'])}", g["file"])
        src[g["file"]], _ = librosa.load(p, sr=SR)

    # (b) pure regions bit-identical to the source
    bad, n_samples = [], 0
    for n, g in segs:
        s, e, off = g["pure_start"], g["pure_end"], g["stream_start"]
        a = streams[n]["audio"][s:e]
        b = src[g["file"]][s - off:e - off]
        n_samples += len(a)
        if a.dtype != b.dtype or not np.array_equal(a, b):
            bad.append(f"{n} {g['file']}: pure region differs (dtype {a.dtype}/{b.dtype})")
    ok.append(report("b", bad, f"pure-region parity: {len(segs)} regions, {n_samples} samples compared"))

    # (c) lengths, counts, boundaries
    bad, n_bound = [], 0
    if len(names) != EXPECTED_STREAMS:
        bad.append(f"stream count {len(names)}")
    for fam, c in EXPECTED_COUNT.items():
        got = sum(n.startswith(fam) for n in names)
        if got != c:
            bad.append(f"family {fam}: {got} streams, expected {c}")
    for n in names:
        st = streams[n]
        g = st["segments"]
        b = [int(x) for x in st["boundaries_samples"]]
        n_bound += len(b)
        length = len(st["audio"])
        if length != EXPECTED_LEN[n[0]] or length != len(g) * SEG - (len(g) - 1) * XF:
            bad.append(f"{n}: length {length}")
        if len(b) != len(g) - 1 or any(x >= y for x, y in zip(b, b[1:])):
            bad.append(f"{n}: boundary count/order {b}")
        if b != [i * STEP + XF // 2 for i in range(1, len(g))]:
            bad.append(f"{n}: boundaries {b} not at expected positions")
        for i, x in enumerate(b):
            if 2 * x != g[i + 1]["stream_start"] + g[i]["stream_end"]:
                bad.append(f"{n}: boundary {x} not the crossfade midpoint")
        for i, seg in enumerate(g):
            want = (i * STEP, i * STEP + SEG, 0 if i == 0 else i * STEP + XF,
                    length if i == len(g) - 1 else i * STEP + SEG - XF)
            if (seg["stream_start"], seg["stream_end"], seg["pure_start"], seg["pure_end"]) != want:
                bad.append(f"{n}: segment {i} positions")
        if not np.allclose(st["boundaries_s"], np.array(b) / SR, rtol=0, atol=1e-12):
            bad.append(f"{n}: boundaries_s")
    if n_bound != EXPECTED_BOUNDARIES:
        bad.append(f"boundary count {n_bound}")
    ok.append(report("c", bad, f"{len(names)} streams, {n_bound} boundaries, lengths and midpoints"))

    # (d) RMS around a boundary, peak per stream, crossfade = unclipped cos/sin mix
    print("\n(d) RMS in 25 ms steps around the first boundary (offset = bin start, ms)")
    for n in ["A_00", "B_00", "C_00"]:
        st = streams[n]
        b = int(st["boundaries_samples"][0])
        g = st["segments"]
        print(f"  {n}: {g[0]['class']} -> {g[1]['class']}, boundary sample {b}")
        cells = []
        for off in range(-3200, 3200, 400):
            x = st["audio"][b + off:b + off + 400].astype(np.float64)
            cells.append(f"{off / 16:+.0f}:{np.sqrt(np.mean(x ** 2)):.4f}")
        for i in range(0, len(cells), 8):
            print("    " + "  ".join(cells[i:i + 8]))
    print("  max |x| per stream:")
    peaks = {n: float(np.max(np.abs(streams[n]["audio"]))) for n in names}
    items = [f"{n}={v:.6f}" for n, v in peaks.items()]
    for i in range(0, len(items), 5):
        print("    " + "  ".join(items[i:i + 5]))
    over = {n: int((np.abs(streams[n]["audio"]) > 1.0).sum()) for n in names if peaks[n] > 1.0}
    print(f"  streams with max |x| > 1.0: {len(over)}; samples > 1.0 per stream: {over}")
    bad, worst = [], 0.0
    theta = np.linspace(0.0, np.pi / 2, XF)
    for n in names:
        g = streams[n]["segments"]
        for i in range(1, len(g)):
            s = g[i]["stream_start"]
            mix = (src[g[i - 1]["file"]][SEG - XF:SEG].astype(np.float64) * np.cos(theta)
                   + src[g[i]["file"]][:XF].astype(np.float64) * np.sin(theta))
            d = float(np.max(np.abs(streams[n]["audio"][s:s + XF].astype(np.float64) - mix)))
            worst = max(worst, d)
            if d > 1e-6:
                bad.append(f"{n} crossfade {i}: max diff {d:.3e}")
    ok.append(report("d", bad, f"all crossfades equal the unclipped cos/sin mix (max diff {worst:.3e}, "
                               f"tol 1e-6); overall max |x| = {max(peaks.values()):.6f}"))

    # (e) determinism: rebuild in a separate process
    tmp = tempfile.mkdtemp(prefix="streams_rebuild_")
    run = subprocess.run([sys.executable, "build_streams.py", "--out", tmp],
                         capture_output=True, text=True)
    bad = []
    if run.returncode != 0:
        bad.append(f"rebuild exited {run.returncode}: {run.stdout[-500:]} {run.stderr[-500:]}")
    else:
        recorded = {s["name"]: s["npz_sha256"] for s in manifest["streams"]}
        rebuilt = sorted(f[:-4] for f in os.listdir(tmp) if f.endswith(".npz"))
        if rebuilt != sorted(names):
            bad.append(f"rebuilt stream names differ: {rebuilt}")
        for n in names:
            h_disk = sha_of(os.path.join(STREAMS_DIR, f"{n}.npz"))
            h_new = sha_of(os.path.join(tmp, f"{n}.npz"))
            if not (h_disk == h_new == recorded[n]):
                other = load_stream(n, tmp)
                same = (np.array_equal(other["audio"], streams[n]["audio"])
                        and np.array_equal(other["boundaries_samples"], streams[n]["boundaries_samples"])
                        and other["segments"] == streams[n]["segments"])
                bad.append(f"{n}: SHA-256 differs (disk/manifest/rebuild); array contents match = {same}")
    ok.append(report("e", bad, f"rebuild SHA-256 equals disk and manifest for {len(names)} npz ({tmp})"))

    # (f) finite values
    bad = [f"{n}: non-finite values" for n in names if not np.isfinite(streams[n]["audio"]).all()]
    ok.append(report("f", bad, f"no NaN/inf in {len(names)} streams"))

    print(f"\nRESULT: {sum(ok)}/{len(ok)} checks passed")
    if not all(ok):
        sys.exit(1)


if __name__ == "__main__":
    main()
