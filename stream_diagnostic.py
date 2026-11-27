"""
stream_diagnostic.py
--------------------
Step 4: report-only classifier diagnostic on the built streams (nothing tuned).
Writes streams/diagnostic_windows.csv, streams/diagnostic_lags.csv and
streams/diagnostic.txt.
"""

import json
import os

import numpy as np
import pandas as pd
import threadpoolctl

from classifier_runtime import FrozenClassifier
from stream_utils import STREAMS_DIR, load_stream, true_class_at, window_label

WIN = 16000
HOP = 1600
SPLIT = 32000          # source second 2.0
RUN = 3
GROUPS = ["0-2s", "2-4s", "straddle"]


def source_group(stream, end):
    """Source-time group of a pure window."""
    start = end - WIN
    for g in stream["segments"]:
        if g["pure_start"] <= start and end <= g["pure_end"]:
            a, b = start - g["stream_start"], end - g["stream_start"]
            if b <= SPLIT:
                return "0-2s"
            return "2-4s" if a >= SPLIT else "straddle"
    raise ValueError(f"window ending {end} is not pure")


def acc(frame):
    if len(frame) == 0:
        return "  n/a  (n=0)"
    k = int((frame["predicted"] == frame["true_label"]).sum())
    return f"{k / len(frame):.4f} ({k}/{len(frame)})"


def lag_line(frame):
    det = frame[frame["detected"]]
    head = f"boundaries {len(frame)}; detected {len(det)}; never {len(frame) - len(det)}"
    if len(det) == 0:
        return head
    v = det["lag_ms"]
    return head + f"; lag ms median {v.median():.1f}, min {v.min():.1f}, max {v.max():.1f}"


def main():
    with open(os.path.join(STREAMS_DIR, "manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)

    clf = FrozenClassifier()
    classes = clf.class_order
    rows, lags = [], []

    with threadpoolctl.threadpool_limits(limits=1):
        for entry in manifest["streams"]:
            st = load_stream(entry["name"])
            length = len(st["audio"])
            ends = list(range(WIN, length + 1, HOP))
            preds = []
            for end in ends:
                probs, pred = clf.predict_proba(st["audio"][end - WIN:end])
                label, pure = window_label(st, end, WIN)
                preds.append(pred)
                row = {"stream": st["name"], "family": entry["family"], "end_sample": end,
                       "true_label": label, "is_pure": pure,
                       "source_group": source_group(st, end) if pure else "mixed",
                       "predicted": pred}
                row.update({f"p_{c}": probs[c] for c in classes})
                rows.append(row)

            bounds = [int(b) for b in st["boundaries_samples"]]
            for i, b in enumerate(bounds):
                new = true_class_at(st, b)
                old = true_class_at(st, b - 1)
                nxt = bounds[i + 1] if i + 1 < len(bounds) else None
                after = [k for k, e in enumerate(ends)
                         if e >= b and (nxt is None or e < nxt)]
                first = None
                for j in range(len(after) - RUN + 1):
                    if all(preds[k] == new for k in after[j:j + RUN]):
                        first = ends[after[j]]
                        break
                pre = max(k for k, e in enumerate(ends) if e < b)
                lags.append({"stream": st["name"], "family": entry["family"],
                             "boundary_index": i + 1, "boundary_sample": b,
                             "old_class": old, "new_class": new,
                             "detected": first is not None,
                             "detect_end_sample": first,
                             "lag_ms": None if first is None else (first - b) * 1000.0 / st["sr"],
                             "pre_end_sample": ends[pre], "pre_predicted": preds[pre],
                             "already_new_before": preds[pre] == new})
            print(f"done {st['name']}: {len(ends)} windows", flush=True)

    w = pd.DataFrame(rows)
    lg = pd.DataFrame(lags)
    lg["detect_end_sample"] = lg["detect_end_sample"].astype("Int64")
    w.drop(columns="family").to_csv(os.path.join(STREAMS_DIR, "diagnostic_windows.csv"), index=False)
    lg.to_csv(os.path.join(STREAMS_DIR, "diagnostic_lags.csv"), index=False)

    out = []
    pure = w[w["is_pure"]]
    out.append("STREAM CLASSIFIER DIAGNOSTIC (report only)")
    out.append("window 16000 samples, hop 1600, window-level accuracy, threadpool_limits(1)")
    out.append(f"\nwindows: {len(w)}; pure {len(pure)}; mixed {len(w) - len(pure)}")
    out.append(f"\npure-window accuracy overall: {acc(pure)}")
    out.append("per class (true label):")
    for c in classes:
        out.append(f"  {c:<17}{acc(pure[pure['true_label'] == c])}")
    out.append("per family:")
    for fam in ["all5", "triplet", "confusion"]:
        out.append(f"  {fam:<17}{acc(pure[pure['family'] == fam])}")

    cm = pd.crosstab(pure["true_label"], pure["predicted"]).reindex(
        index=classes, columns=classes, fill_value=0)
    out.append("\nconfusion matrix, pure windows (rows = true, columns = predicted, counts)")
    out.append(f"  {'':<17}" + "".join(f"{c[:12]:>14}" for c in classes))
    for c in classes:
        out.append(f"  {c:<17}" + "".join(f"{int(v):>14}" for v in cm.loc[c]))

    out.append("\npure-window accuracy by source time of the window")
    for g in GROUPS:
        out.append(f"  {g:<9} overall      {acc(pure[pure['source_group'] == g])}")
        for c in classes:
            sel = pure[(pure["source_group"] == g) & (pure["true_label"] == c)]
            out.append(f"            {c:<17}{acc(sel)}")

    out.append(f"\ndetection lag (first of >= {RUN} consecutive new-class windows; "
               "end_sample - boundary; excludes decision latency)")
    out.append(f"  all boundaries              : {lag_line(lg)}")
    already = lg[lg["already_new_before"]]
    out.append(f"  already new before boundary : {len(already)} of {len(lg)}")
    out.append(f"  without those               : {lag_line(lg[~lg['already_new_before']])}")
    out.append(f"  only those                  : {lag_line(already)}")

    text = "\n".join(out)
    with open(os.path.join(STREAMS_DIR, "diagnostic.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
