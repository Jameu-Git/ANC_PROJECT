# CLAUDE.md — FYDP: ML-assisted step-size (μ) tuning for adaptive FxLMS active noise control

Project root: `F:\Code\Python\anc_project` (Windows). Student project (thesis). Simulation-based; no hardware.

## Read first
- `FYDP_Thesis_Reference_Document_V9.md` (project root) is the source of truth for results, decisions and corrected claims. It is large (~160 KB): do **not** read it whole every session. Search it and read only the sections the task needs (Section 15.4–15.7 = Phase 4b results, classifier freeze, original stream spec, retracted claims; 15.9 = test streams as built, which overrides 15.6; Section 16 = environment, repo state, μ table).
- If this file and V9 disagree, stop and ask.

## What the project does (one paragraph)
Fast loop: per-sample FxLMS (N = 128 taps) cancels noise. Slow loop: every ~100 ms a classifier looks at the last 1.0 s of audio (80-dim MFCC mean+std features), picks one of 5 noise classes (air_conditioner, engine_idling, jackhammer, siren, street_music) and hot-swaps the FxLMS step size μ from a per-class table found by Optuna. Filter weights are never reset on a swap. Final classifier: HistGradientBoostingClassifier, 1.0 s context, 100 ms hop, frozen in `models/final/`.

## Environment (strict)
- Always run Python as `D:\Anaconda3\envs\anc_env\python.exe`. For pip: `D:\Anaconda3\envs\anc_env\python.exe -m pip`. Never use bare `python`/`pip` (they resolve to base). Never install anything into base.
- Windows: multiprocessing code needs the `if __name__ == "__main__":` guard.
- Scripts import each other from the project root (e.g. `from baseline_fxlms import run_fxlms`). Do not move scripts into subfolders.

## Hard rules
1. **Do not modify, move or delete existing files** unless the task explicitly says so. Write new files instead. Never touch `models/classifier.pkl`, `models/label_encoder.pkl`, `results/optuna/optimal_params.json`, or anything in `models/final/` unless told to.
2. **Do not retrain or re-tune** anything (classifier, Optuna μ table) unless explicitly asked.
3. **Classifier access only via `FrozenClassifier`** in `classifier_runtime.py` (project root; it loads the model and config from `models/final/`). Never hand-build feature vectors. Reason: the old Phase 4 model expects interleaved columns (mean_0, std_0, mean_1, …), while all windowed models expect means-first order; a wrong order silently drops accuracy (0.80 → 0.24). Call inference inside `threadpoolctl.threadpool_limits(1)`.
4. Audio is a float array at 16 kHz on librosa's nominal [-1, 1] scale. Do not clip or rescale; a few loud clips exceed 1.
5. **Folds 1–8 are for training/selection; folds 9–10 are for reporting only.** The 50 μ-tuning files (listed in `results/optuna/study_stats.json`, `train_files`) must not appear in test streams.
6. **Never commit** `models/windowed/*.joblib` (about 661 MB; two files exceed GitHub's 100 MB limit). `models/windowed/feature_columns.json` is tracked on purpose. Do not run `git commit` or `git push` unless I ask. Before any commit, show me `git status` and the file list.
7. Do not delete files. If something should be removed, tell me and I will do it.

## Reporting rules
- Report **printed output**, not descriptions of what you think happened. Quote the relevant lines.
- Distinguish a measured number from an explanation. Don't present hypotheses as findings.
- State units and conventions with every size and timing: MB = bytes/1024²; latencies are desktop CPU, single window, median of ≥ 200 calls; accuracy is window-level unless stated clip-level.
- Report mean ± std over seeds where seeds are used. No claim of "significant" or "best" without a test.
- List inconsistencies you notice, but **do not fix them**.
- Before finishing, list every file you created or changed and confirm each exists.
- Final report: under ~35 lines. If a step fails or is ambiguous, stop and report instead of guessing.

## Key reference values (full detail in V9 Section 16.5)
- μ table: `results/optuna/optimal_params.json` (per-class optimal μ). Classes in label order 0..4: air_conditioner, engine_idling, jackhammer, siren, street_music.
- Classifier: HGBC, window-level test accuracy ≈ 79.6% (1.89 MB; ≈ 5 ms feature extraction + ≈ 9 ms inference; ≈ 11 ms through the wrapper with one thread). Known weakness: air_conditioner recall ≈ 48% (confused with jackhammer and street_music).
- Data: UrbanSound8K; 4,929 clips in the 5 classes; ANC simulation and classifier features load clips with `librosa.load(sr=16000, duration=2.0)`; the test streams use the first 4.0 s (no duration cap, same scaling); fold split 1–8 train / 9–10 test.

## Current phase and what comes next
- Done: baseline FxLMS, Optuna μ table, clip-level classifier, windowed classifier + freeze (HGBC, 1.0 s / 100 ms), non-stationary test streams (V9 Section 15.9; do not rebuild or modify `streams/`).
- Next: (1) `pipeline.py` (two-timescale loop; currently an empty placeholder), after the design decisions are settled; (2) `evaluate.py` and plots.
- `pipeline.py` requirements: `run_fxlms` takes only a file path (2.0 s), so the pipeline needs its own loop that accepts an array; on 2.0 s input at constant μ it must reproduce the baseline FxLMS output exactly (assert); weights must be unchanged across a μ swap (assert); model the ≈ 11–15 ms decision latency; define a start-up μ for the first 1.0 s. Test each stage before the next. These decisions are made with me, not by you.

## How we work
- A separate chat (the planner/auditor) writes the task prompts and checks your reports against raw files. Follow the prompt you are given step by step; stop at any "STOP" condition.
- Prefer small bounded tasks. One task per session. Don't start the next phase on your own.
- If a task would require changing validated code, stop and ask first.
- Plan before editing code: for any task that edits existing files, show the plan and wait.
