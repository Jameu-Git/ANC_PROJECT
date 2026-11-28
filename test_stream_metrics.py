"""
test_stream_metrics.py
----------------------
P05 tests for stream_metrics.py on hand-constructed signals whose answers are
computed on paper. Floats: np.isclose(rtol=1e-12, atol=0); integer sample
results exact. Writes results/pipeline/p05_tests/test_report.txt.

Run: D:\\Anaconda3\\envs\\anc_env\\python.exe test_stream_metrics.py
"""

import json
import math
import os
import sys

import numpy as np

import stream_metrics as sm

OUT_DIR = os.path.join("results", "pipeline", "p05_tests")


class Case:
    def __init__(self, name):
        self.name = name
        self.n = 0
        self.failures = []

    def check(self, label, ok):
        self.n += 1
        if not ok:
            self.failures.append(label)

    def close(self, label, got, want):
        ok = got is not None and bool(np.isclose(got, want, rtol=1e-12, atol=0))
        self.check(f"{label}: got {got!r}, want {want!r}", ok)

    def exact(self, label, got, want):
        self.check(f"{label}: got {got!r}, want {want!r}", got == want)

    def raises(self, label, fn):
        try:
            fn()
        except ValueError:
            self.check(label, True)
        else:
            self.check(f"{label}: no ValueError", False)


def gain(db):
    """Amplitude factor for an attenuation of db dB."""
    return 10.0 ** (-db / 20.0)


# -----------------------------------------------------------------------------
def m1():
    c = Case("M1 nr_db")
    d = np.full(1000, 0.1)
    c.close("0.1 vs 0.01", sm.nr_db(d, np.full(1000, 0.01), 0, 1000), 20.0)
    c.close("sub-span", sm.nr_db(d, np.full(1000, 0.01), 100, 300), 20.0)
    c.exact("e = 0 -> inf", sm.nr_db(d, np.zeros(1000), 0, 1000), float("inf"))
    c.check("d = 0 -> nan", math.isnan(sm.nr_db(np.zeros(1000), np.full(1000, 0.01), 0, 1000)))
    c.check("d = 0, e = 0 -> nan", math.isnan(sm.nr_db(np.zeros(1000), np.zeros(1000), 0, 1000)))
    e_short = np.full(500, 0.01)
    c.close("span ending at n_done ok", sm.nr_db(d, e_short, 0, 500), 20.0)
    c.raises("span beyond n_done rejected", lambda: sm.nr_db(d, e_short, 0, 501))
    c.raises("empty span rejected", lambda: sm.nr_db(d, d, 10, 10))
    c.raises("span beyond len(d) rejected", lambda: sm.nr_db(d, d, 0, 1001))
    return c


# -----------------------------------------------------------------------------
BND = [63600, 126800]
N = 190400


def m2():
    c = Case("M2 segment_spans / segment_nr")
    c.exact("startup_span", sm.startup_span(), (0, 16240))
    c.exact("spans", sm.segment_spans(BND, N), [(16240, 63600), (63600, 126800), (126800, 190400)])
    c.exact("no boundaries", sm.segment_spans([], N), [(16240, 190400)])
    c.raises("boundary before START", lambda: sm.segment_spans([10000], N))
    c.raises("boundary at n", lambda: sm.segment_spans([N], N))
    c.raises("non-increasing", lambda: sm.segment_spans([70000, 70000], N))

    d = np.full(N, 0.1)
    e = d.copy()
    e[63600:126800] *= gain(6)
    e[126800:] *= gain(12)
    got = sm.segment_nr(d, e, BND, N)
    c.exact("segment 0 (0 dB, exact)", got[0], 0.0)
    c.close("segment 1", got[1], 6.0)
    c.close("segment 2", got[2], 12.0)
    c.exact("length", len(got), 3)

    part = sm.segment_nr(d, e[:100000], BND, N)
    c.exact("partial e -> [value, None, None]", [part[0], part[1], part[2]], [0.0, None, None])
    part2 = sm.segment_nr(d, e[:126800], BND, N)
    c.close("e ending exactly at b1: segment 1 complete", part2[1], 6.0)
    c.exact("e ending exactly at b1: segment 2 None", part2[2], None)
    return c


# -----------------------------------------------------------------------------
def m3():
    c = Case("M3 transition_settled")
    d = np.full(N, 0.1)
    e = d.copy()
    e[63600:71600] *= gain(10)       # first 8000 samples of segment 1: 10 dB
    e[71600:126800] *= gain(20)      # rest of segment 1: 20 dB
    e[126800:] *= gain(12)
    # transition [63600, 79600): energy ratio (8000*0.1 + 8000*0.01)/16000 = 0.055
    want_tr = -10.0 * math.log10(0.055)
    got = sm.transition_settled(d, e, BND, N)
    c.exact("n pairs (segments starting at a boundary)", len(got), 2)
    c.close("seg 1 transition", got[0][0], want_tr)
    c.close("seg 1 settled", got[0][1], 20.0)
    c.close("seg 2 transition", got[1][0], 12.0)
    c.close("seg 2 settled", got[1][1], 12.0)

    tr = sm.transition_settled(d, e[:120000], BND, N)
    c.close("truncated: seg 1 transition", tr[0][0], want_tr)
    c.exact("truncated: seg 1 settled None", tr[0][1], None)
    c.exact("truncated: seg 2 both None", tr[1], (None, None))
    tr2 = sm.transition_settled(d, e[:79600], BND, N)
    c.close("e ending at b+TRANSITION: transition complete", tr2[0][0], want_tr)

    c.raises("segment shorter than TRANSITION", lambda: sm.transition_settled(d, e, [63600, 70000], N))
    c.raises("segment exactly TRANSITION (empty settled)",
             lambda: sm.transition_settled(d, e, [63600, 79600], N))
    return c


# -----------------------------------------------------------------------------
def m4():
    c = Case("M4 worse_than_off")
    S, B = sm.START, sm.BLOCK
    n = S + 10 * B + 800             # trailing partial block is not counted
    d = np.full(n, 0.1)
    e = d.copy()
    blk = lambda i: slice(S + i * B, S + (i + 1) * B)
    e[blk(0)] = 2 * d[blk(0)]        # -6.02 dB
    e[blk(1)] = 2 * d[blk(1)]        # -6.02 dB
    e[blk(2)] = 4 * d[blk(2)]        # -12.04 dB (worst)
    for i in (3, 4, 5, 6, 9):
        e[blk(i)] = d[blk(i)] / 10   # 20 dB
    for i in (7, 8):
        d[blk(i)] = 1e-5             # near-silent d: skipped
        e[blk(i)] = 0.0              # would be +inf if not skipped
    r = sm.worse_than_off(d, e, n)
    c.exact("n_blocks_used", r["n_blocks_used"], 8)
    c.exact("n_skipped", r["n_skipped"], 2)
    c.exact("n_negative", r["n_negative"], 3)
    c.close("share_negative", r["share_negative"], 3 / 8)
    c.close("worst_block_nr", r["worst_block_nr"], -20 * math.log10(4))
    c.exact("worst_block_start", r["worst_block_start"], S + 2 * B)

    r2 = sm.worse_than_off(d, e[:S + 3 * B + 100], n)
    c.exact("truncated: n_blocks_used", r2["n_blocks_used"], 3)
    c.exact("truncated: n_negative", r2["n_negative"], 3)
    c.close("truncated: share_negative", r2["share_negative"], 1.0)
    c.exact("truncated: worst_block_start", r2["worst_block_start"], S + 2 * B)

    r3 = sm.worse_than_off(d, e[:S + B - 1], n)
    c.exact("no full block: used", r3["n_blocks_used"], 0)
    c.exact("no full block: share None", r3["share_negative"], None)
    c.exact("no full block: worst None", r3["worst_block_nr"], None)

    d2 = np.full(S + 2 * B, 0.1)
    e2 = d2 / 2                                  # 6.02 dB everywhere
    r4 = sm.worse_than_off(d2, e2, len(d2))
    c.exact("all positive: n_negative", r4["n_negative"], 0)
    c.close("all positive: worst", r4["worst_block_nr"], 20 * math.log10(2))
    c.exact("all positive: worst start (first of equals)", r4["worst_block_start"], S)
    return c


# -----------------------------------------------------------------------------
def m5():
    c = Case("M5 time_to_threshold")
    b = 63600
    seg_end = b + 16000
    nlen = 100000
    d = np.full(nlen, 0.1)
    e = d.copy()
    e[b + 4800:] *= gain(12)

    r = sm.time_to_threshold(d, e, b, seg_end, 10)
    c.exact("10 dB: time", r.time_samples, 6400)
    c.close("10 dB: time in ms", r.time_samples * 1000.0 / sm.SR, 400.0)
    c.exact("10 dB: n_checks (stops at 10th pass, j=39)", r.n_checks, 40)
    c.exact("10 dB: stopped_by_divergence", r.stopped_by_divergence, False)

    r = sm.time_to_threshold(d, e, b, b + 7840, 10)
    c.exact("seg_end at 10th check: time", r.time_samples, 6400)
    r = sm.time_to_threshold(d, e, b, b + 7839, 10)
    c.exact("seg_end one short: None", r.time_samples, None)
    c.exact("seg_end one short: n_checks", r.n_checks, 39)
    c.exact("seg_end one short: stopped False", r.stopped_by_divergence, False)

    # (a) dip: per-160-sample-block energy ratio r_k = 0.05, r_14 = 0.58, r_16 = 0.
    # Window j = blocks j..j+9, passes if sum <= 1.0 (10 dB):
    # j=0..4: 0.50 pass; j=5,6: 1.03 fail; j=7..14: 0.98 pass; j>=15: <=0.50 pass.
    # Reached at j=7..16 -> t_first = b + 1600 + 7*160 -> 2720 samples, 17 checks.
    ea = d.copy()
    ratio = np.full(100, 0.05)
    ratio[14] = 0.58
    ratio[16] = 0.0
    for k in range(100):
        s = b + 160 * k
        ea[s:s + 160] = d[s:s + 160] * math.sqrt(ratio[k])
    r = sm.time_to_threshold(d, ea, b, seg_end, 10)
    c.exact("(a) dip: time", r.time_samples, 2720)
    c.exact("(a) dip: n_checks", r.n_checks, 17)
    c.close("(a) window 5 NR = 10log10(10/1.03)", sm.nr_db(d, ea, b + 800, b + 2400), 10 * math.log10(10 / 1.03))
    c.close("(a) window 7 NR = 10log10(10/0.98)", sm.nr_db(d, ea, b + 1120, b + 2720), 10 * math.log10(10 / 0.98))
    eb_ = d.copy()
    eb_[b:] = d[b:] * math.sqrt(0.05)
    r = sm.time_to_threshold(d, eb_, b, seg_end, 10)
    c.exact("(a) control without dip: time", r.time_samples, 1600)
    c.exact("(a) control without dip: n_checks", r.n_checks, 10)

    # (b) near-silent d on blocks 5..14 = [b+800, b+2400): only window j=5 is fully
    # near-silent (RMS 1e-5); e = d * gain(12) so every other window passes.
    # Passes j=0..4, break at j=5, run restarts j=6 -> 1600 + 960 = 2560, 16 checks.
    ds = d.copy()
    ds[b + 800:b + 2400] = 1e-5
    es = ds * gain(12)
    r = sm.time_to_threshold(ds, es, b, seg_end, 10)
    c.exact("(b) near-silent: time", r.time_samples, 2560)
    c.exact("(b) near-silent: n_checks", r.n_checks, 16)
    c.check("(b) window 4 above RMS_MIN", sm._rms(ds, b + 640, b + 2240) >= sm.RMS_MIN)
    c.check("(b) window 5 below RMS_MIN", sm._rms(ds, b + 800, b + 2400) < sm.RMS_MIN)

    # (c) e truncated before the reach point
    r = sm.time_to_threshold(d, e[:b + 5000], b, seg_end, 10)
    c.exact("(c) cut at b+5000: None", r.time_samples, None)
    c.exact("(c) cut at b+5000: stopped True", r.stopped_by_divergence, True)
    c.exact("(c) cut at b+5000: n_checks (j=0..21)", r.n_checks, 22)
    r = sm.time_to_threshold(d, e[:b + 7000], b, seg_end, 10)
    c.exact("(c) cut mid-run at b+7000: None", r.time_samples, None)
    c.exact("(c) cut mid-run: stopped True", r.stopped_by_divergence, True)
    c.exact("(c) cut mid-run: n_checks (j=0..33)", r.n_checks, 34)
    r = sm.time_to_threshold(d, e[:b + 7840], b, seg_end, 10)
    c.exact("(c) cut exactly at 10th check: reached", r.time_samples, 6400)
    c.exact("(c) cut exactly at 10th check: stopped False", r.stopped_by_divergence, False)

    # (d) 15 dB never reached
    r = sm.time_to_threshold(d, e, b, seg_end, 15)
    c.exact("(d) 15 dB: None", r.time_samples, None)
    c.exact("(d) 15 dB: n_checks (all, (16000-1600)/160+1)", r.n_checks, 91)
    c.exact("(d) 15 dB: stopped False", r.stopped_by_divergence, False)
    return c


# -----------------------------------------------------------------------------
def m6():
    c = Case("M6 early_nr")
    b = 63600
    d = np.full(100000, 0.1)
    e = d.copy()
    e[b:] *= gain(8)
    c.close("constant 8 dB", sm.early_nr(d, e, b, b + 16000), 8.0)
    c.close("e ending exactly at b+EARLY", sm.early_nr(d, e[:b + 8000], b, b + 16000), 8.0)
    c.exact("e too short -> None", sm.early_nr(d, e[:b + 7999], b, b + 16000), None)
    c.close("seg_end exactly b+EARLY", sm.early_nr(d, e, b, b + 8000), 8.0)
    c.exact("segment too short -> None", sm.early_nr(d, e, b, b + 7999), None)
    return c


# -----------------------------------------------------------------------------
def m7():
    c = Case("M7 compare_times / compare_early")
    c.exact("t (None, None)", sm.compare_times(None, None), "neither")
    c.exact("t (None, 5000)", sm.compare_times(None, 5000), "b")
    c.exact("t (5000, None)", sm.compare_times(5000, None), "a")
    c.exact("t 800 apart", sm.compare_times(5000, 5800), "tie")
    c.exact("t 800 apart reversed", sm.compare_times(5800, 5000), "tie")
    c.exact("t equal", sm.compare_times(5000, 5000), "tie")
    c.exact("t 801 apart, a smaller", sm.compare_times(5000, 5801), "a")
    c.exact("t 801 apart, b smaller", sm.compare_times(5801, 5000), "b")
    c.exact("e (None, None)", sm.compare_early(None, None), "neither")
    c.exact("e (None, 3.0)", sm.compare_early(None, 3.0), "b")
    c.exact("e (3.0, None)", sm.compare_early(3.0, None), "a")
    c.exact("e 0.5 apart", sm.compare_early(10.5, 10.0), "tie")
    c.exact("e 0.5 apart reversed", sm.compare_early(10.0, 10.5), "tie")
    c.exact("e 0.51 apart, a larger", sm.compare_early(10.51, 10.0), "a")
    c.exact("e 0.51 apart, b larger", sm.compare_early(10.0, 10.51), "b")
    c.raises("e nan rejected", lambda: sm.compare_early(float("nan"), 1.0))
    return c


# -----------------------------------------------------------------------------
def m8():
    c = Case("M8 class_verdicts")
    rows = (
        [("siren", o) for o in ("a", "a", "b", "tie", "neither")]          # 2-1 won
        + [("jackhammer", o) for o in ("a", "b", "tie")]                    # 1-1 not won
        + [("engine_idling", o) for o in ("a", "neither")]                  # 1-0 won
        + [("air_conditioner", o) for o in ("b", "b", "a")]                 # 1-2 not won
        + [("street_music", o) for o in ("a", "a", "a", "b")]               # 3-1 won
    )
    v = sm.class_verdicts(rows)
    p = v["per_class"]
    c.exact("siren", p["siren"], {"wins": 2, "losses": 1, "ties": 1, "neither": 1, "n": 5, "won": True})
    c.exact("jackhammer (wins == losses)", p["jackhammer"],
            {"wins": 1, "losses": 1, "ties": 1, "neither": 0, "n": 3, "won": False})
    c.exact("engine_idling", p["engine_idling"],
            {"wins": 1, "losses": 0, "ties": 0, "neither": 1, "n": 2, "won": True})
    c.exact("air_conditioner", p["air_conditioner"],
            {"wins": 1, "losses": 2, "ties": 0, "neither": 0, "n": 3, "won": False})
    c.exact("street_music", p["street_music"],
            {"wins": 3, "losses": 1, "ties": 0, "neither": 0, "n": 4, "won": True})
    c.exact("n_classes_won", v["n_classes_won"], 3)
    c.exact("target_met (3 won)", v["target_met"], True)
    rows2 = [r for r in rows if r != ("street_music", "a")]                 # 0-1 -> not won
    v2 = sm.class_verdicts(rows2)
    c.exact("2 won: n_classes_won", v2["n_classes_won"], 2)
    c.exact("2 won: target_met", v2["target_met"], False)
    c.raises("unknown outcome", lambda: sm.class_verdicts([("siren", "win")]))
    return c


# -----------------------------------------------------------------------------
def m9():
    c = Case("M9 choose_threshold")
    base = {3: 1.0, 5: 0.9, 8: 0.8, 10: 0.79, 12: 0.5, 15: 0.1}
    c.exact("-> 8 (0.80 exactly counts)", sm.choose_threshold(base), ("threshold", 8))
    c.exact("32/40 counts", sm.choose_threshold({**base, 8: 32 / 40}), ("threshold", 8))
    c.exact("31/40 does not", sm.choose_threshold({**base, 8: 31 / 40}), ("threshold", 5))
    c.exact("3 dB at 0.7 -> early_nr", sm.choose_threshold({**base, 3: 0.7}), ("early_nr", None))
    c.exact("only 3 dB", sm.choose_threshold({3: 0.8, 5: 0.79, 8: 0.5, 10: 0.2, 12: 0.0, 15: 0.0}),
            ("threshold", 3))
    c.exact("all 1.0 -> 15", sm.choose_threshold({k: 1.0 for k in sm.CANDIDATES_DB}), ("threshold", 15))
    c.raises("missing candidate", lambda: sm.choose_threshold({3: 1.0, 5: 1.0}))
    return c


# -----------------------------------------------------------------------------
def m10():
    c = Case("M10 segment_differences")
    a = [10.0, 5.0, None, 7.0, 3.0, 2.0]
    b = [9.0, 5.5, 4.0, None, 3.6, 0.0]
    # pairs: 1.0, -0.5 (within), -0.6 (worse), 2.0 -> mean 0.475, median 0.25
    r = sm.segment_differences(a, b)
    c.exact("n_pairs", r["n_pairs"], 4)
    c.exact("n_skipped", r["n_skipped"], 2)
    c.close("mean", r["mean_diff"], 0.475)
    c.close("median", r["median_diff"], 0.25)
    c.exact("n_better (> +0.5)", r["n_better"], 2)
    c.exact("n_within (|diff| <= 0.5)", r["n_within"], 1)
    c.exact("n_worse (< -0.5)", r["n_worse"], 1)
    r0 = sm.segment_differences([None, 1.0], [2.0, None])
    c.exact("no pairs: n_pairs", r0["n_pairs"], 0)
    c.exact("no pairs: mean None", r0["mean_diff"], None)
    c.raises("length mismatch", lambda: sm.segment_differences([1.0], [1.0, 2.0]))
    c.raises("inf rejected", lambda: sm.segment_differences([float("inf")], [1.0]))
    return c


# -----------------------------------------------------------------------------
def m11():
    c = Case("M11 evaluate_run")
    rng = np.random.default_rng(5)
    d = rng.normal(0.0, 0.1, N)
    # attenuation that ramps 0 -> 15 dB over 0.5 s after the start and each boundary
    g_db = np.zeros(N)
    for s in [0] + BND:
        idx = np.arange(s, N)
        g_db[s:] = np.minimum(15.0, 15.0 * (idx - s) / 8000.0)
    e = d * 10.0 ** (-g_db / 20.0) + rng.normal(0.0, 1e-3, N)
    classes = ["siren", "jackhammer", "engine_idling"]

    # truncation at 130000 lies inside b1's early span [126800, 134800)
    for tag, ee in (("full", e), ("truncated 130000", e[:130000])):
        r = sm.evaluate_run(d, ee, BND, N, classes)
        s = json.dumps(r)
        c.check(f"{tag}: json.dumps succeeds", isinstance(s, str))
        c.check(f"{tag}: json round-trip equal", json.loads(s) == r)
        c.check(f"{tag}: strict JSON (no inf/nan)", isinstance(json.dumps(r, allow_nan=False), str))
        c.exact(f"{tag}: n_done", r["n_done"], len(ee))
        c.exact(f"{tag}: completed", r["completed"], len(ee) == N)
        c.exact(f"{tag}: startup_nr", r["startup_nr"], sm.nr_db(d, ee, 0, sm.START))
        c.exact(f"{tag}: segment_nr", r["segment_nr"], sm.segment_nr(d, ee, BND, N))
        c.exact(f"{tag}: transition_settled", r["transition_settled"],
                [list(p) for p in sm.transition_settled(d, ee, BND, N)])
        c.exact(f"{tag}: worse_than_off", r["worse_than_off"], sm.worse_than_off(d, ee, N))
        spans = sm.segment_spans(BND, N)
        c.exact(f"{tag}: n boundaries", len(r["boundaries"]), 2)
        for i, (bnd, end) in enumerate(spans[1:]):
            rb = r["boundaries"][i]
            c.exact(f"{tag}: b{i} new_class", rb["new_class"], classes[i + 1])
            c.exact(f"{tag}: b{i} early_nr", rb["early_nr"], sm.early_nr(d, ee, bnd, end))
            c.exact(f"{tag}: b{i} thresholds", [t["thr_db"] for t in rb["time_to_threshold"]],
                    list(sm.CANDIDATES_DB))
            for t in rb["time_to_threshold"]:
                ref = sm.time_to_threshold(d, ee, bnd, end, t["thr_db"])
                c.exact(f"{tag}: b{i} {t['thr_db']} dB",
                        (t["time_samples"], t["n_checks"], t["stopped_by_divergence"]), tuple(ref))
                want_ms = None if ref.time_samples is None else ref.time_samples / 16.0
                c.exact(f"{tag}: b{i} {t['thr_db']} dB ms", t["time_ms"], want_ms)
        if tag == "full":
            c.check("full: all segments scored", all(v is not None for v in r["segment_nr"]))
            reached = [t["time_samples"] is not None for rb in r["boundaries"] for t in rb["time_to_threshold"]]
            c.check("full: some thresholds reached (non-trivial)", any(reached))
        else:
            c.exact("truncated: segment 2 None", r["segment_nr"][2], None)
            c.exact("truncated: b1 early_nr None", r["boundaries"][1]["early_nr"], None)
    c.raises("wrong number of classes", lambda: sm.evaluate_run(d, e, BND, N, classes[:2]))
    return c


# -----------------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    lines = []
    total = fails = 0
    for fn in (m1, m2, m3, m4, m5, m6, m7, m8, m9, m10, m11):
        c = fn()
        n_pass = c.n - len(c.failures)
        status = "PASS" if not c.failures and c.n > 0 else "FAIL"
        lines.append(f"{status}  {c.name}: {n_pass}/{c.n} cases")
        for f in c.failures:
            lines.append(f"      FAILED: {f}")
        total += c.n
        fails += len(c.failures) + (c.n == 0)
    lines.append(f"TOTAL: {total - fails}/{total} cases pass; "
                 f"{'ALL PASS' if fails == 0 else 'FAILURES PRESENT'}")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUT_DIR, "test_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
