Calibration streams CAL_00..CAL_09 built by build_calibration_streams.py (P06).
Purpose: calibrate the speed threshold and check stability with the tuned global mu
(V10 Section 15.11, decision 8). Load with stream_utils.load_stream(name, 'streams_calib').
not test data; the classifier is never run on these streams
Source: UrbanSound8K folds 1-8, first 4.0 s, 16 kHz float32, no duration cap, no
normalization, level matching, clipping or added noise.
Exclusions, in order: the 50 mu-tuning files; clips sharing an fsID with a tuning file;
clips whose fsID also occurs in folds 9-10; shorter than 64,000 samples; more than 4 of
40 non-overlapping 100 ms frames with RMS < 1e-3.
Seed: 42 (numpy default_rng; clip selection round-robin across recordings).
Class orders are fixed: CAL_0i = (i+k) mod 5, CAL_0(5+i) = (i+2k) mod 5, k = 0..4.
50 ms equal-power crossfades; ground-truth boundary = crossfade midpoint; see manifest.json.
