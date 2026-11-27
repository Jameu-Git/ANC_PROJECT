"""
stream_utils.py
---------------
Loading and ground-truth helpers for the non-stationary test streams.
"""

import json
import os

import numpy as np

STREAMS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "streams")


def load_stream(name, streams_dir=STREAMS_DIR):
    """Load <streams_dir>/<name>.npz into a dict (no pickle)."""
    with np.load(os.path.join(streams_dir, f"{name}.npz"), allow_pickle=False) as z:
        return {
            "name": name,
            "audio": z["audio"],
            "sr": int(z["sr"]),
            "boundaries_samples": z["boundaries_samples"],
            "boundaries_s": z["boundaries_s"],
            "segments": json.loads(str(z["segments_json"])),
            "class_names": [str(c) for c in z["class_names"]],
        }


def true_class_at(stream, sample_idx):
    """Class name at sample_idx; samples >= a boundary belong to the new class."""
    if not 0 <= sample_idx < len(stream["audio"]):
        raise IndexError(f"sample_idx {sample_idx} outside stream of length {len(stream['audio'])}")
    i = int(np.searchsorted(stream["boundaries_samples"], sample_idx, side="right"))
    return stream["segments"][i]["class"]


def window_label(stream, end_sample, window_samples):
    """
    (label, is_pure) for the window audio[end_sample - window_samples : end_sample].
    label is the class at end_sample - 1; is_pure only if the whole window lies
    inside one segment's pure region (half-open).
    """
    start = end_sample - window_samples
    if window_samples <= 0 or start < 0 or end_sample > len(stream["audio"]):
        raise ValueError(f"window [{start}, {end_sample}) outside stream")
    label = true_class_at(stream, end_sample - 1)
    is_pure = any(g["pure_start"] <= start and end_sample <= g["pure_end"]
                  for g in stream["segments"])
    return label, is_pure
