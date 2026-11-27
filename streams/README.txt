Non-stationary test streams built by build_streams.py (seed 42); load with stream_utils.py.
A_xx = all 5 classes, B_xx = engine_idling->siren->jackhammer, C_xx = confusion pairs.
Clips: UrbanSound8K folds 9-10, first 4.0 s, 16 kHz float32, no normalization or noise;
recordings used for mu tuning excluded; clips with >4 of 40 silent 100 ms frames excluded.
50 ms equal-power crossfades; ground-truth boundary = crossfade midpoint; see manifest.json.
