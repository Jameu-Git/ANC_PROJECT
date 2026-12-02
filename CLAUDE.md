# CLAUDE.md — FYDP: ML-assisted step-size (μ) tuning for adaptive FxLMS active noise control

Project root: `F:\Code\Python\anc_project` (Windows). Student project (thesis). Simulation-based; no hardware.

## Read first
- `FYDP_Thesis_Reference_Document_V11.md` (project root) is the source of truth for results, decisions and corrected claims. It is large (~250 KB): do **not** read it whole every session. Search it and read only the sections the task needs:
  - 2, 3: project summary and contribution statement (evaluation framing)
  - 13.0: how results must be worded (overrides older notes)
  - 15.7: retracted or superseded claims (never cite them)
  - 15.9: test streams as built; 15.11: pipeline design and metrics (as revised in 15.16 and 15.19)
  - 15.12–15.22: P04–P12a (pipeline, metrics, calibration streams, stability check, NFxLMS engine, normalized tuning, framing, frozen threshold, paths check, main runs, report assets)
  - 15.23: one-page answer to the research question
  - 16: environment, repo state, reference values
- Known V11 corrections are listed in `report/v11_errata.md` (V11 itself is not edited); the errata win over V11 text.
- If this file and V11 disagree, stop and ask.

## What the project does (one paragraph)
Fast loop: per-sample FxLMS (N = 128 taps) cancels noise; the main engine is **power-normalized FxLMS** (`nfxlms.py`, step μ̃ / (δ + ‖x′‖²), δ = 1.28e-4). Slow loop: every 100 ms a classifier looks at the last 1.0 s of the **reference signal x(n)** (80-dim MFCC mean+std features), picks one of 5 noise classes (air_conditioner, engine_idling, jackhammer, siren, street_music) and hot-swaps the step size from a per-class table found by Optuna. Filter weights are never reset on a swap. Final classifier: HistGradientBoostingClassifier, 1.0 s context, 100 ms hop, frozen in `models/final/`. The thesis is an **evaluation study**: is a noise-aware learning rate worth it for budget ANC? Plain FxLMS is kept as the original-design reference.

## Environment (strict)
- Always run Python as `D:\Anaconda3\envs\anc_env\python.exe`. For pip: `D:\Anaconda3\envs\anc_env\python.exe -m pip`. Never use bare `python`/`pip` (they resolve to base). Never install anything into base.
- Windows: multiprocessing code needs the `if __name__ == "__main__":` guard.
- Scripts import each other from the project root (e.g. `from baseline_fxlms import run_fxlms`). Do not move scripts into subfolders.
- Do not set `ANTHROPIC_API_KEY`.

## Hard rules
1. **Do not modify, move or delete existing files** unless the task explicitly says so. Write new files instead. Never touch `models/classifier.pkl`, `models/label_encoder.pkl`, `models/final/`, `streams/`, `streams_calib/`, or anything in `results/optuna/`, `results/optuna_global/`, `results/optuna_nfxlms/`, `results/pipeline/` or `results/report_assets/` unless told to. Validated code (`pipeline.py`, `nfxlms.py`, `stream_metrics.py`, `build_streams.py`, `build_calibration_streams.py`, `classifier_runtime.py`, `baseline_fxlms.py`, `run_main.py`, `evaluate.py`) is used as is: import it, never edit or copy-and-modify it.
2. **Do not retrain or re-tune** anything (classifier, μ tables, global μ or μ̃) unless explicitly asked. **Never run `optuna_tuner.py` or `run_optimization()`** (they overwrite `optimal_params.json`, `study_stats.json`, `trials_history.csv` and the plots), and do not re-run `tune_global_mu.py` or `tune_nfxlms.py`.
3. **Classifier access only via `FrozenClassifier`** in `classifier_runtime.py` (it loads the model and config from `models/final/`). Never hand-build feature vectors: the old Phase 4 model expects interleaved columns (mean_0, std_0, …), all windowed models expect means-first order, and a wrong order silently drops accuracy (0.80 → 0.24). Call inference inside `threadpoolctl.threadpool_limits(1)`. For the normalized engine, μ̃ values come from `results/optuna_nfxlms/` (never from `FrozenClassifier.mu_for`, which returns the plain table).
4. Audio is a float array at 16 kHz on librosa's nominal [-1, 1] scale. Do not clip or rescale; a few loud clips exceed 1.
5. **Folds 1–8 are for training/selection; folds 9–10 are for reporting only.** The 50 μ-tuning files (`results/optuna/study_stats.json`, `train_files`) and every clip from their recordings (fsID) must not appear in test or calibration streams. Calibration streams (`streams_calib/`) are never run with the classifier.
6. **The evaluation is finished.** All settings were fixed before results (V11 15.11, revised before any test run in 15.16 and 15.19; speed threshold frozen at 15 dB). Do not repeat, add or change any run on the 19 test streams, and never tune anything on them, unless I explicitly ask. If something looks wrong, stop and report.
7. **Never commit** `models/windowed/*.joblib` (about 661 MB; two files exceed GitHub's 100 MB limit), `streams/*.npz`, `streams/*.wav` or `streams_calib/*.npz`. `models/windowed/feature_columns.json` is tracked on purpose. Do not run `git commit` or `git push` unless I ask. Before any commit, show me `git status` and the file list.
8. Do not delete files. If something should be removed, tell me and I will do it.

## Reporting rules
- Report **printed output**, not descriptions of what you think happened. Quote the relevant lines.
- Distinguish a measured number from an explanation. Don't present hypotheses as findings.
- State units and conventions with every size and timing: MB = bytes/1024²; latencies are desktop CPU, single window, one thread; accuracy is window-level unless stated clip-level; noise reduction NR = 10·log10(Σd²/Σe²) in dB.
- No claim of "significant" or "best" without a test. Confidence intervals in the report assets are descriptive (cluster bootstrap over streams).
- In stream results, report divergence counts first, and say which streams each average covers.
- A check that passes on zero items is not a pass: always print the count checked.
- List inconsistencies you notice, but **do not fix them**.
- Before finishing, list every file you created or changed and confirm each exists.
- Final report: under ~35 lines. If a step fails or is ambiguous, stop and report instead of guessing.

## Key reference values (full detail in V11 Sections 15.17, 15.19, 15.21 and 16.5)
- **Main engine (normalized FxLMS, `nfxlms.py`, DELTA = 1.28e-4):** μ̃ table `results/optuna_nfxlms/optimal_params_n.json` (0.166–0.195, max/min 1.18); tuned global μ̃ **0.1788101219120661** (`results/optuna_nfxlms/global_mu_n.json`) = main baseline and start-up μ̃. Read values from the files (never hard-code).
- **Speed threshold: frozen at 15 dB** (`results/pipeline/p10_calibration_n/frozen_threshold.json`).
- Plain-FxLMS values (reference only): μ table `results/optuna/optimal_params.json`; plain global μ 0.016242004498666092 (`results/optuna_global/global_mu.json`); historical μ = 0.0059. Classes in label order 0..4: air_conditioner, engine_idling, jackhammer, siren, street_music.
- Classifier: HGBC, window-level test accuracy ≈ 79.6% (1.89 MB). On the test streams (P11): median 10.29 ms per call, 0.9% of calls over the 15 ms budget, max 71.58 ms; periodic used the true class's μ̃ for 68.8% of samples. Known weakness: air_conditioner recall ≈ 48%.
- Data: UrbanSound8K; 5 classes; 19 test streams (folds 9–10; 54 boundaries, 73 segments); 10 calibration streams (folds 1–8; 40 boundaries).
- Divergence trigger (from `baseline_fxlms.py`): |e| > 10, or a non-finite error or weight.

## Results (P11, P12; do not recompute, quote them)
- **Single source of every number in the report: `results/report_assets/numbers.json`** (356 entries, with units and source files). Tables T1–T6 and figures F1–F7 (PNG + PDF) and `captions.md` are in `results/report_assets/`; raw run outputs in `results/pipeline/p11_main/`.
- Main result (normalized engine, 19/19 streams, 73 segments): periodic − tuned_fixed **+0.142 dB** mean per-segment NR (median +0.162; 11 better / 59 within ±0.5 dB / 3 worse; 95% CI +0.006 to +0.246). Oracle true_class − tuned_fixed +0.257 dB. periodic − one_shot +0.046 dB (CI includes 0).
- Phase 6 target **not met**: 0 of 5 classes; all 54 boundaries tied at 15 dB, 51 at the 100 ms floor.
- Divergences: every normalized run 0/19; plain fixed_0.0059 3/19, plain_tuned_fixed 6/19, plain_periodic 12/19 (not claimed better).
- Hop 50 / 100 / 200 ms: +0.168 / +0.142 / +0.106 dB (hop 50 found on the test streams, not chosen in advance). Delay 0 / 15 / 100 ms: +0.144 / +0.142 / +0.131 dB.
- periodic − fixed_0.0059 (+30.4 dB, 16 streams) is an engine (normalization) effect, not an ML effect.
- Paths check (P10a): the simulated paths are exactly invertible, so the optimal filter is the same for every noise type; realistic paths are future work.

## Code map (APIs; details in V11 15.12, 15.13, 15.16)
- `pipeline.py`: `FxLMSDiverged(.sample, .abs_e, .reason, .e_partial)`; `simulate(x, mu_arr, d_all=None, state=None)`; `load_mu_global()`; `load_mu_table(clf)`; `compute_predictions(x, clf, hop=HOP)`; `schedule_fixed/one_shot/periodic/true_class`; `default_runs()`; `run_all(...)`. Decision delay 240 samples; start-up step until sample 16240; smoothed periodic switches after 3 identical predictions (first switch at 1.215 s at the earliest).
- `nfxlms.py`: `simulate_n`, `run_file_n`, `run_all_n` (`normalize=False` reproduces the plain engine bit for bit).
- `stream_metrics.py`: every stream metric and its fixed constants; use its functions, never reimplement a metric. In comparisons `a` is the run being judged.
- `evaluate.py`: builds `results/report_assets/` from saved results only (`--only F7` regenerates F7).

## Current phase and what comes next
- Done: everything through P12a (pipeline, metrics, calibration streams, stability check, NFxLMS engine, normalized tuning, frozen threshold, paths check, main and supporting runs, report tables and figures). V11 replaces V10 as the reference document.
- Also done: P13/P13a report tooling (`report/`: number filler, number checker, claim ledger, constants, V11 errata).
- Next: writing the FYDP report. Literature first (P14 inventory, then deep-reading notes), then chapters in the order Ch4, Ch3, Ch2, Ch5, Ch1 + Ch6, abstract last. Executor tasks are small and read-only on results. Nothing new is run on the test streams unless I ask.

## Report writing (from P13)
- Report prose lives in `report/front_matter.md`, `abstract.md`, `ch1.md` … `ch6.md`. `report/build/` is generated: never edit it.
- Never type a number by hand. Use `{{n:KEY|FMT}}` (`results/report_assets/numbers.json`), `{{c:KEY|FMT}}` (`report/constants.json`) or `{{lit:TEXT|REFKEY|PAGE}}` (a paper). Never use `gate_*` keys. Insert report tables with `{{include:results/report_assets/...md}}`.
- Cite only with `[@key]` for rows in `report/references.csv`. A reference becomes `verified=yes` only after its note exists in `report/literature/notes/`. Bibliographic data comes from the paper itself, never from memory or V11.
- Mark claims with `<!--C:ID-->` pointing to `report/ledger.csv`.
- Before finishing any writing task, run `report\tools\fill.py` and `report\tools\check.py --draft` and quote the RESULT line.
- Do not edit `report/tools/` unless the task says so. Never commit paper PDFs (`report/literature/*.pdf` and `report/inputs/*.pdf` are ignored).
- No AI-tool disclosure in the report. Supervisor/co-supervisor names, designations and the submission month stay as `[[USER: …]]` fields.

## How we work
- A separate chat (the planner/auditor) writes the task prompts (each has an ID such as P13) and checks your reports against raw files. Follow the prompt you are given step by step; stop at any "STOP" condition.
- Prefer small bounded tasks. One task per session. Don't start the next phase on your own.
- If a task would require changing validated code, stop and ask first.
- Plan before editing code: for any task that edits existing files, show the plan and wait. Exception: the report sources (`report/*.md`, `references.csv`, `ledger.csv`, `constants.json`, `literature/notes/`) may be edited when the task prompt names them; that prompt is the approved plan.
