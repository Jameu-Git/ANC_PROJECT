# Captions

**Table T1 (run_summary).** The 12 runs on the 19 test streams: 5 main and 4 supporting runs of the normalized engine and 3 plain-engine references. Whole-stream NR is the mean ± SD (n−1) over the streams each run completed, measured from 1.015 s; plain-engine runs diverged on 3, 6 and 12 streams, so their averages cover fewer streams. μ changes are counted in the planned schedule over the whole stream (mean 5.95 per stream for periodic).

**Table T2 (comparisons).** Main result: periodic − tuned_fixed is +0.14 dB mean per-segment NR (median +0.16 dB; 11 segments better by more than 0.5 dB, 59 within ±0.5 dB, 3 worse; 73 segments, 19 streams). The 95% intervals are cluster bootstrap over streams (10,000 resamples) and are descriptive only; the true-class (oracle) run gives +0.26 dB, the ceiling observed for this schedule family (a diagnostic, not guaranteed to be the best possible). periodic − fixed_0.0059 (+30.4 dB, 16 streams) is an engine (normalization) effect, not ML; the plain-engine pair covers 7 streams only, plain_periodic diverged on 12 of 19 against 6 of 19, and it is not claimed better.

**Table T3 (per_class).** Mean segment NR by true class for tuned_fixed, periodic and true_class, and the differences against tuned_fixed (73 segments, 19 streams); the per-class periodic − tuned_fixed means range from +0.07 to +0.21 dB (siren highest). The true-μ share is the fraction of samples from 1.015 s on which the periodic schedule uses the true class's μ̃, rebuilt from predictions.csv and matching the saved pooled value (0.688).

**Table T4 (threshold_sweep).** Time to reach each NR threshold after a boundary, periodic vs tuned_fixed, 54 boundaries. At 15 dB all 54 boundaries tied, 51 of them with both runs at the 100 ms measurement floor, so periodic won 0 of 5 classes and the Phase 6 target (at least 3 of 5 classes faster to 15 dB) was not met; at 3–12 dB all 54 boundaries sit at the floor for both runs.

**Table T5 (divergences).** Streams on which each run diverged (|e| > 10); the 9 normalized runs diverged on none. Of the 12 plain_periodic divergences, 5 occurred with the jackhammer μ in use (4 of them in a non-jackhammer segment) and 2 before any μ change; 4 occurred with the in-use class equal to the true class.

**Table T6 (classifier_timing).** Per-call time of FrozenClassifier.predict_proba (features + inference): median 10.29 ms, p95 12.74 ms, p99 14.72 ms, max 71.58 ms over 9,510 calls (0.9% above 15 ms). Desktop CPU, one thread; not an embedded figure.

**Figure F1 (segment_diffs).** Per-segment NR difference against tuned_fixed for periodic (73 segments, mean +0.14 dB) and the true-class oracle (73 segments, mean +0.26 dB). Dots are segments, boxes show quartiles and median, diamonds the mean, and the grey band is ±0.5 dB.

**Figure F2 (per_class).** Mean per-segment NR difference against tuned_fixed by true class for periodic and for the true-class run; n is the number of segments in the class.

**Figure F3 (sensitivity).** Mean per-segment NR difference against tuned_fixed with 95% cluster-bootstrap intervals. (a) Hop 50 / 100 / 200 ms: +0.168 / +0.142 / +0.106 dB; hop 50 ms had the highest mean, 0.026 dB above 100 ms, on the test streams, and was not chosen in advance (the three intervals overlap; no test was made). (b) Decision delay 0 / 15 / 100 ms: +0.144 / +0.142 / +0.131 dB. The square marks the pre-specified setting (hop 100 ms, delay 15 ms).

**Figure F4 (classifier_timeline).** Stream A_06, chosen by a fixed rule (the stream whose periodic true-μ share, 0.773, is the median of the 19): true class of each segment, the class whose μ̃ the periodic run uses, and the raw prediction for each 100 ms window; dashed lines are the true boundaries.

**Figure F5 (engine_stability).** Streams diverged out of 19: fixed_0.0059 3, plain_tuned_fixed 6, plain_periodic 12 (plain engine, references) and 0 for tuned_fixed and periodic (normalized engine, the main engine).

**Figure F6 (timing_hist).** Classifier call time at each hop and over all 9,510 calls: median, 95th and 99th percentile and maximum against the 15 ms budget. Individual call times were not saved, so percentiles are shown instead of a histogram; nothing was re-timed.

**Figure F7 (paths_check).** Own-class NR minus pooled-filter NR (dB; positive = pooled filter worse) for each class, from the P10a least-squares filters, for the band-pass and causality-limited path setups. Mean over classes: -0.90 dB band-pass, -1.40 dB causality-limited; largest positive +1.85 dB (street_music, causal-limited); negative values mean the pooled filter had the higher NR (lowest -8.89 dB, siren, causality-limited). The current-paths setup is not plotted: its NR values are about 280–293 dB, so its differences are not meaningful as noise reduction.
