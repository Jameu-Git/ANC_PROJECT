# CLAUDE.md — FYDP: ML-assisted step-size (μ) tuning for adaptive FxLMS active noise control

Project root: `F:\Code\Python\anc_project` (Windows). Student project (thesis). Simulation-based; no hardware.

## Read first
- `FYDP_Thesis_Reference_Document_V10.md` (project root) is the source of truth for results, decisions and corrected claims. It is large (~180 KB): do **not** read it whole every session. Search it and read only the sections the task needs:
  - 15.4–15.7: Phase 4b results, classifier freeze, original stream spec, retracted claims
  - 15.9: test streams as built (overrides 15.6)
  - 15.10: tuned global μ baseline (P03)
  - **15.11: pipeline design, settled decisions (the spec for `pipeline.py` and the stream metrics)**
  - 16: environment, repo state, μ values
- Work done after V10 (P04–P06) is summarized under "Since V10" below until V11 replaces it.
- If this file and V10 disagree, stop and ask.

## What the project does (one paragraph)
Fast loop: per-sample FxLMS (N = 128 taps) cancels noise. Slow loop: every 100 ms a classifier looks at the last 1.0 s of the **reference signal x(n)** (80-dim MFCC mean+std features), picks one of 5 noise classes (air_conditioner, engine_idling, jackhammer, siren, street_music) and hot-swaps the FxLMS step size μ from a per-class table found by Optuna. Filter weights are never reset on a swap. Final classifier: HistGradientBoostingClassifier, 1.0 s context, 100 ms hop, frozen in `models/final/`.

## Environment (strict)
- Always run Python as `D:\Anaconda3\envs\anc_env\python.exe`. For pip: `D:\Anaconda3\envs\anc_env\python.exe -m pip`. Never use bare `python`/`pip` (they resolve to base). Never install anything into base.
- Windows: multiprocessing code needs the `if __name__ == "__main__":` guard.
- Scripts import each other from the project root (e.g. `from baseline_fxlms import run_fxlms`). Do not move scripts into subfolders.
- Do not set `ANTHROPIC_API_KEY`.

## Hard rules
1. **Do not modify, move or delete existing files** unless the task explicitly says so. Write new files instead. Never touch `models/classifier.pkl`, `models/label_encoder.pkl`, anything in `results/optuna/`, `results/optuna_global/`, `models/final/`, `streams/` or `streams_calib/` unless told to. Validated code (`pipeline.py`, `stream_metrics.py`, `build_streams.py`, `build_calibration_streams.py`, `classifier_runtime.py`, `baseline_fxlms.py`) is used as is: import it, never edit or copy-and-modify it.
2. **Do not retrain or re-tune** anything (classifier, μ table, global μ) unless explicitly asked. **Never run `optuna_tuner.py` or `run_optimization()`** (they overwrite `optimal_params.json`, `study_stats.json`, `trials_history.csv` and the plots), and do not re-run `tune_global_mu.py`.
3. **Classifier access only via `FrozenClassifier`** in `classifier_runtime.py` (project root; it loads the model and config from `models/final/`). Never hand-build feature vectors. Reason: the old Phase 4 model expects interleaved columns (mean_0, std_0, mean_1, …), while all windowed models expect means-first order; a wrong order silently drops accuracy (0.80 → 0.24). Call inference inside `threadpoolctl.threadpool_limits(1)`.
4. Audio is a float array at 16 kHz on librosa's nominal [-1, 1] scale. Do not clip or rescale; a few loud clips exceed 1.
5. **Folds 1–8 are for training/selection; folds 9–10 are for reporting only.** The 50 μ-tuning files (listed in `results/optuna/study_stats.json`, `train_files`) and every clip from their recordings (fsID) must not appear in test or calibration streams. Calibration streams (`streams_calib/`, folds 1–8) are never run with the classifier: only the tuned global μ (threshold calibration), the true-class run and fixed-μ runs (stability check).
6. **Settings in V10 Section 15.11 are fixed before results.** Never change a threshold, smoothing k, delay, hop, metric definition or the set of streams/runs after seeing test-stream results. The speed threshold is chosen once from the calibration run (P07) with `stream_metrics.choose_threshold` and then frozen. Never tune anything on the 19 test streams. If something looks wrong, stop and report.
7. **Never commit** `models/windowed/*.joblib` (about 661 MB; two files exceed GitHub's 100 MB limit), `streams/*.npz`, `streams/*.wav` or `streams_calib/*.npz`. `models/windowed/feature_columns.json` is tracked on purpose. Do not run `git commit` or `git push` unless I ask. Before any commit, show me `git status` and the file list.
8. Do not delete files. If something should be removed, tell me and I will do it.

## Reporting rules
- Report **printed output**, not descriptions of what you think happened. Quote the relevant lines.
- Distinguish a measured number from an explanation. Don't present hypotheses as findings.
- State units and conventions with every size and timing: MB = bytes/1024²; latencies are desktop CPU, single window, median of ≥ 200 calls; accuracy is window-level unless stated clip-level; noise reduction NR = 10·log10(Σd²/Σe²) in dB.
- Report mean ± std over seeds where seeds are used. No claim of "significant" or "best" without a test.
- In stream results, report divergence counts first, and say which streams each average covers.
- A check that passes on zero items is not a pass: always print the count checked.
- List inconsistencies you notice, but **do not fix them**.
- Before finishing, list every file you created or changed and confirm each exists.
- Final report: under ~35 lines. If a step fails or is ambiguous, stop and report instead of guessing.

## Key reference values (full detail in V10 Sections 15.10 and 16.5)
- μ table: `results/optuna/optimal_params.json` (per-class optimal μ). Classes in label order 0..4: air_conditioner, engine_idling, jackhammer, siren, street_music.
- Tuned global μ (main baseline and start-up μ): **0.016242004498666092**, read from `results/optuna_global/global_mu.json` (never hard-code it). Secondary reference: μ = 0.0059.
- Classifier: HGBC, window-level test accuracy ≈ 79.6% (1.89 MB; ≈ 5 ms feature extraction + ≈ 9 ms inference; ≈ 11 ms through the wrapper with one thread). Known weakness: air_conditioner recall ≈ 48% (confused with jackhammer and street_music).
- Data: UrbanSound8K; 4,929 clips in the 5 classes; ANC simulation and classifier features load clips with `librosa.load(sr=16000, duration=2.0)`; the test streams use the first 4.0 s (no duration cap, same scaling); fold split 1–8 train / 9–10 test.
- Divergence trigger (from `baseline_fxlms.py`): |e| > 10, or a non-finite error or weight.

## Current phase and what comes next
- Done: baseline FxLMS, Optuna μ table, clip-level classifier, windowed classifier + freeze (HGBC, 1.0 s / 100 ms), 19 non-stationary test streams (V10 15.9; do not rebuild or modify `streams/`), tuned global μ (P03, V10 15.10), pipeline design (V10 15.11), P04 `pipeline.py` + tests, P05 `stream_metrics.py` + tests, P06 calibration streams (`streams_calib/`).
- Next, in order: (1) P07: calibration run on `streams_calib/` (tuned global μ → threshold via `choose_threshold`, then frozen; stability check: true-class run and each of the five table μ fixed over the whole stream); (2) safeguard decision if divergence is common; (3) P08: main runs on the 19 test streams; (4) supporting experiments (delay 0/100 ms, hop 50/200 ms last); (5) `evaluate.py` and plots.
- `pipeline.py` essentials (full spec in V10 15.11; the task prompt gives the details):
  - Its own array-based loop; on 2.0 s input at constant μ it must reproduce `run_fxlms` exactly (assert). Weights unchanged by a μ swap (assert).
  - Classifier input is x(n). Fixed decision delay 15 ms = 240 samples: the window ending at sample t uses [t − 16000, t) and its μ applies from sample t + 240.
  - Start-up μ = tuned global μ; all runs that start with it must give an identical error signal before sample 16240.
  - Runs: fixed 0.0059; tuned fixed; one-shot; periodic (smoothed: μ changes after 3 identical predictions in a row; no low-confidence fallback); true-class (diagnostic); periodic unsmoothed (supporting).
  - Divergence: only the FxLMS divergence error stops a run and is logged; any other exception stops the script. No substitute scores.

## Since V10 (until V11)
- **P04** (commit 41aee60): `pipeline.py`, `test_pipeline.py`, 8/8 tests pass (outputs in `results/pipeline/p04_tests/`). Public API: `FxLMSDiverged(.sample, .abs_e, .reason, .e_partial)`; `simulate(x, mu_arr, d_all=None, state=None)`; `load_mu_global()`; `load_mu_table(clf)`; `compute_predictions(x, clf, hop=HOP)`; `schedule_fixed/one_shot/periodic/true_class`; `default_runs()`; `run_all(x, runs, preds, mu_table, mu_global, boundaries=None, seg_classes=None, delay=DELAY)`. A diverged run returns e up to and including the failing sample. The error first changes 6 samples after a μ change (1 + the secondary path's 5-sample delay).
- **Start-up under smoothing (user decision):** the smoothed periodic run also needs 3 identical predictions for its first switch (earliest swap at 1.215 s); the unsmoothed run can swap at 1.015 s; one-shot uses the 1.0 s prediction from 1.015 s.
- **P05** (commit b3f83f8): `stream_metrics.py`, `test_stream_metrics.py`, 212/212 cases pass (outputs in `results/pipeline/p05_tests/`). It holds every stream metric (V10 15.11 decisions 6–8) and its fixed constants; use its functions, never reimplement a metric. In comparisons, `a` is always the run being judged (periodic). Whole-stream NR from 1.015 s = `nr_db(d, e, START, n)`, completed runs only. Partial metrics from a diverged run are logged, never put in result tables.
- **P06:** 10 calibration streams CAL_00–CAL_09 in `streams_calib/` (folds 1–8; the 50 tuning files, their fsIDs and any fsID in folds 9–10 excluded; 4.0 s segments, 40 boundaries, 8 per new class from two fixed Latin-square class orders). Load with `stream_utils.load_stream(name, "streams_calib")`.
- **Stability check (user decision):** P07 runs, on the calibration streams only, the tuned global μ, the true-class run and each table μ fixed over the whole stream, and counts divergences. If divergence is common, a safeguard (e.g. a μ cap) is chosen before any test-stream run, fixed and disclosed.
- **Finding (P04 mechanics test, tuning clips, not a result):** a jackhammer μ (0.0625) swapped into a filter adapted on air_conditioner audio diverged within 47–300 ms.

## How we work
- A separate chat (the planner/auditor) writes the task prompts (each has an ID such as P04) and checks your reports against raw files. Follow the prompt you are given step by step; stop at any "STOP" condition.
- Prefer small bounded tasks. One task per session. Don't start the next phase on your own.
- If a task would require changing validated code, stop and ask first.
- Plan before editing code: for any task that edits existing files, show the plan and wait.
