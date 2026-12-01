# FYDP Thesis Reference Document
**Preserved State — December 2, 2026 (v11)**
**For: Md. Al Jameu Islam (0242310005101499) & Tasmia Islam (0242310005101493)**
**Supervisor: Md. Aynul Hasan Nahid | Daffodil International University, Dept. of CSE**
**Course: CSE499 — Final Year Design Project (FYDP)**

---

## 1. Thesis Title

**Machine Learning–Assisted Parameter Tuning for Adaptive ANC: A Simulation-Based Evaluation**

*v11: the title is unchanged. Since November 29, 2026 the thesis is framed as an evaluation study (Section 15.18): the subtitle "A Simulation-Based Evaluation" now describes the main contribution.*

---

## 2. Project Summary

**Status in one paragraph (v11).** The pipeline is built and the main evaluation is done. The thesis is framed as an **evaluation study** (Section 15.18): it measures whether making the learning rate (step size) of an adaptive FxLMS controller noise-aware is worth it for budget hardware. Plain FxLMS with per-class step sizes proved unstable on louder audio, so before any test-stream run the main engine became **power-normalized FxLMS** (Section 15.16). On the 19 test streams the noise-aware periodic schedule gained **+0.14 dB** mean per-segment noise reduction over one tuned step size (95% interval +0.006 to +0.246 dB; a perfect-classifier diagnostic gained +0.26 dB), and the pre-registered speed target was **not met** (all boundaries tied at the metric's floor). Summary of the answer: Section 15.23.

The implementation:
- **Adaptive engine:** classical FxLMS, N = 128 taps, as the fast loop. **Main engine since v11: power-normalized FxLMS (NFxLMS)**, step g = μ̃ / (δ + ‖x′‖²) with δ = 1.28 × 10⁻⁴ (Section 15.16). Plain FxLMS is kept as the original-design reference. VSS-FxLMS was considered and rejected (Section 4.3).
- **Optuna step-size tuning** on the same 50 tuning files with one method: plain per-class table (Phase 3) and plain global μ = 0.016242 (P03); normalized per-class table (μ̃ 0.166–0.195) and normalized global μ̃ = 0.1788101219120661 (P09, Section 15.17). N stayed fixed at 128 (Gap #1 deferred).
- **Lightweight noise classifier:** HistGradientBoostingClassifier (HGBC) on 80-dim MFCC statistics of 1.0 s windows with a 100 ms hop, frozen in `models/final/` (1.89 MB; ≈ 79.6% window-level test accuracy; Sections 15.4–15.5). The Phase 4 Random Forest remains the clip-level baseline.
- **Two-timescale architecture (Section 4.4):** the classifier hears the reference signal x(n); fixed 15 ms decision delay; μ changes after 3 identical predictions in a row; the filter weights are never reset by a swap.
- **Data:** UrbanSound8K, 5 classes. 19 non-stationary test streams (folds 9–10; 54 boundaries, 73 segments; Section 15.9) and 10 calibration streams (folds 1–8; 40 boundaries; Section 15.14).
- **Metrics fixed before results** (Section 15.11; code in `stream_metrics.py`, Section 15.13): per-segment noise reduction NR = 10·log10(Σd²/Σe²); time to a calibrated NR threshold after each boundary (frozen at 15 dB, Section 15.19); early NR (supporting).
- **Results and report assets:** `results/pipeline/p11_main/` (all runs) and `results/report_assets/` (tables T1–T6, figures F1–F7, captions, and `numbers.json`, the single source of every quoted number; Sections 15.21–15.22).
- **Paths check (Section 15.20):** the simulated primary and secondary paths are exactly invertible, so on this testbed the optimal control filter does not depend on the noise type; realistic paths are future work.

---

## 3. Contribution Statement (v11)

> *"This work evaluates whether the learning rate (step size) of an adaptive FxLMS active noise controller is worth making noise-aware. A lightweight classifier (1.89 MB gradient-boosted trees on MFCC statistics) periodically identifies the noise type from the reference signal and hot-swaps a per-class step size, tuned with Optuna, into a continuously adapting controller. On non-stationary UrbanSound8K streams, with every setting fixed before testing, the noise-aware schedule is compared with a single tuned step size, a one-shot classification and a perfect-classifier diagnostic, under plain and power-normalized FxLMS."*

**Contributions that the numbers support:**
1. **A pre-registered, measured answer to the question.** With a power-normalized engine, the noise-aware step size gains +0.14 dB mean per-segment NR over one tuned step size (oracle +0.26 dB); periodic updating is not distinguishable from choosing once (+0.05 dB). The speed target was not met (Section 15.21).
2. **A stability finding.** Plain FxLMS with tuned per-class step sizes diverges on louder audio (divergence goes with larger μ and louder input, as LMS stability theory predicts); a misclassification that selects a large μ makes it worse, but divergence also happens with the correct μ. Power normalization removed divergence completely (0 of 70 calibration and 0 of 171 test runs). The stability benefit comes from the engine, not from the classifier (Sections 15.15–15.16, 15.21).
3. **A testbed finding, with a check of its limits.** Simple, exactly invertible acoustic paths make the optimal filter identical for every noise type, so on this testbed noise awareness can change only how fast the filter adapts, not what it adapts to. On band-pass and causality-limited paths a single pooled filter came within 1.85 dB of class-specific filters, while the worst wrong-class filter cost 4–10 dB (Section 15.20).
4. **A complete, reproducible lightweight pipeline:** two-timescale design, frozen classifier behind one wrapper, measured latency, non-stationary streams with exact ground truth, test suites that all pass (P04: 8 tests; P05: 212 cases; P08: 7 groups), protected-file hashes and value gates.

**Positioning (details in Sections 4.1–4.2):** commercial devices and SFANC make the *filter or operating mode* noise-aware; VSS-FxLMS changes μ every sample with a fixed formula. Neither tests whether the *learning rate itself* benefits from noise awareness. This thesis does, and finds that once the update is power-normalized it benefits very little, which is consistent with what commercial devices do.

**Superseded V10 statement (kept for history; do not use as the lead claim):**

> *"This work proposes a two-timescale, noise-aware ML parameter selection pipeline that periodically reclassifies the acoustic environment (~50–100ms) and dynamically re-assigns category-optimized FxLMS step-size parameters in real time — preserving continuous sample-level adaptation while tracking non-stationary environments — using a lightweight, interpretable, non-neural approach distinct from both SFANC's frozen-filter lookup and VSS-FxLMS's hand-crafted heuristic adaptation."*

V10 scored this ~3.5–4 / 5 as a novelty claim. Under the evaluation framing the work is judged on the clarity and rigour of its answer rather than on a novelty score, so no new score is given.

---

## 4. Key Conceptual Distinctions

### 4.1 Why This Is Distinct from SFANC

**SFANC (Selective Fixed-Filter ANC)** — the closest existing literature — uses a CNN classifier to select an entire pre-trained control filter for the detected noise type. The filter coefficients are frozen at runtime. Key papers:
- Shi et al. (2021) — CNN-based SFANC, Signal Processing journal
- Luo et al. (2022) — Hybrid SFANC-FxNLMS, IEEE Signal Processing Letters
- Meta-learning SFANC with ResNet classifier (April 2025, arXiv:2504.19173)

**This project's approach is fundamentally different:**

| | SFANC | This Project |
|---|---|---|
| Filter at runtime | Frozen, pre-baked | Actively adapting |
| What classifier selects | Entire filter (hundreds of coefficients) | One scalar value (μ), reselected periodically |
| Handles unseen noise | Poorly — no matching filter | Reasonably — FxLMS still self-adapts |
| Storage requirement | Large filter bank per category | Tiny μ lookup table |
| If classifier is wrong | Catastrophic — wrong filter applied | Recoverable — FxLMS self-corrects, and a wrong classification only persists until the next ~50–100ms reclassification |
| Adaptability within category | None | Continuous via FxLMS update loop |
| Adaptability across a changing file | None | Yes — periodic reclassification tracks a non-stationary environment (Section 4.4) |

**One-line distinction for the paper:**
> "Unlike SFANC, which replaces adaptation with lookup, this method augments an always-active adaptive system by intelligently controlling its learning rate — preserving FxLMS's self-correcting properties while adding environment-awareness that updates continuously, not just once."

**v11 notes on this table:** "If classifier is wrong — recoverable" holds for the normalized engine (no test run diverged; the class step sizes differ by at most 1.18×) but **not for plain FxLMS**, where a wrong large μ can make the filter diverge within tens of milliseconds (Section 15.7 row 30). "Handles unseen noise — reasonably" was not tested (Gap #4 not run). P10a (Section 15.20) suggests that on the simulated paths filter selection itself would gain little over one pooled filter, while a wrong filter costs 4–10 dB.

### 4.2 Why This Is Distinct from VSS-FxLMS

Variable Step-Size FxLMS methods use fixed mathematical heuristics (e.g., error-squared functions) to adjust μ continuously, every sample. They still require manual tuning of the heuristic's own parameters and lack data-driven adaptability. This project uses a data-driven ML optimizer (Optuna) to derive μ from actual acoustic data patterns, rather than a hand-crafted formula.

This project uses **FxLMS, not VSS-FxLMS**, as the underlying engine. See Section 4.3 for why VSS-FxLMS was seriously considered as an upgrade path and rejected.

### 4.3 Architecture Decision: Why FxLMS Was Kept Over VSS-FxLMS

VSS-FxLMS (continuous, per-sample heuristic step-size adaptation) was seriously considered as an upgrade to the ANC engine, since it would remove the "static once picked" criticism of Optuna-only μ tuning. It was rejected for three reasons, given this project's "improved alternative for budget earbuds" framing:

1. **Computational mismatch** — VSS-FxLMS evaluates a heuristic function every audio sample, on top of FxLMS's existing per-sample update. This directly undercuts the "lightweight, interpretable alternative for resource-constrained systems" claim (Section 13).
2. **Doesn't match real premium devices either** — Sony and Apple, the actual premium tier this project is positioned against, do not run continuous per-sample heuristic adaptation. They use periodic reclassification (Sony ~50ms, Apple ~110–130ms; see Section 6.1). VSS-FxLMS chases classical adaptive-filter literature, not what "premium" actually means in this market.
3. **Timeline and defense risk** — a new adaptation law means new stability bounds, a higher-dimensional Optuna search, and more code to defend from scratch at a title defense, for a payoff that isn't clearly worth it given the above.

**Decision:** keep classical FxLMS as the adaptive engine. Use the classifier + Optuna-tuned μ pipeline, made periodic (Section 4.4), to close the adaptivity gap instead.

**v11 addition:** the engine was later changed to power-normalized FxLMS for stability (Section 15.16). This does not reverse the decision above: NFxLMS uses a fixed formula with one fixed regularizer and no heuristic parameters, at the cost of one dot product (or a running-sum update) per sample. See Section 13.0 for how to answer this at the defense.

### 4.4 The Two-Timescale Architecture

The original pipeline design (Phase 5) classified the acoustic environment once, on the opening 0.5–1s window, and held μ fixed for the rest of the file. This is a real limitation: it cannot track a noise environment that changes mid-file, and it makes the ML pipeline's contribution "static once picked" — the same criticism leveled at plain Optuna-on-FxLMS in Section 4.2.

**The fix:** run two loops at different timescales, matching the pattern real premium devices actually use (Section 6.1).

- **Fast loop (unchanged, Phase 2):** FxLMS itself. Primary/secondary path filters, per-sample coefficient update. This is the control, exactly as originally planned.
- **Slow loop (new):** every ~50–100ms, extract MFCC features from the current window, classify, look up the optimal μ for that category, and hot-swap it into the running FxLMS filter. The filter's weight vector is untouched by this — only the step size for future updates changes, so the swap is computationally free and doesn't reset learned state.

**Why ~50–100ms:** this matches Sony's ~50ms and Apple's ~110–130ms context-update cadence (Section 6.1), so it's defensible as approximating what premium tiers actually do. Treat it as a hyperparameter to sweep (e.g., 50 / 100 / 200ms), not a proven-optimal value — see Phase 5/6.

**Computational cost stays low (measured, desktop CPU, Section 15.4.5):** MFCC extraction is the same technique embedded wake-word detectors run continuously on microcontroller-class hardware. Measured per single 1.0 s window (median of 200 calls): feature extraction 5.3 ms; HGBC `predict_proba` 9.4 ms (total ≈14.7 ms with default threading, ≈11 ms with single-thread calls, Section 15.5); Random Forest with `n_jobs=1` 8.5 ms (13.8 ms total). These are desktop figures dominated by per-call overhead, not embedded measurements, and the earlier claim that forest inference takes "microseconds" is withdrawn (Section 15.7). Latency of a forest scales with tree count (≈0.1 ms per tree). Even so, ≈11–15 ms every 100 ms leaves headroom, and it is still far cheaper than evaluating a VSS heuristic on every single audio sample. The frozen HGBC is 1.89 MB (RF: 45.94 MB).

**Framing note:** this strengthens Gap #2 (Section 7) — it is not a second, independent novelty pillar. It's what makes the classifier's output matter continuously through a file, rather than only at t=0.

**Open tension flagged during Phase 3 (see Section 15), partly resolved:** some categories' robust (multi-file-stable) μ values converge slower than this ~50–100ms cadence (batch-average convergence times of 177–298ms for air_conditioner, engine_idling, siren and street_music). The per-file diagnostic (Section 15.2) showed the siren and street_music batch averages are inflated by a single slow outlier file and by the 1000 ms non-convergence penalty respectively; their per-file medians are 146.8 ms and 110.3 ms. Even so, typical convergence is still longer than one 50–100ms reclassification hop for several categories. Whether that is acceptable (FxLMS simply continues adapting across multiple hops rather than fully settling within one) is to be answered empirically in Phase 5/6 — watch for it in the first hop-sweep results. It is not an architectural change.

**Classifier-window question (resolved in Phase 4b, November 2026):** the Phase 4 classifier was trained on clip-level features, while the slow loop must classify every ~50–100ms. A feature vector from a 50–100 ms window would contain only 1–2 MFCC frames (the std half of the features would be meaningless), so the design is a longer sliding **context window that hops every 100 ms**: the *update cadence* stays at 100 ms while the *context* is 1.0 s. This was tested (Section 15.4). Corrected result: the old clip-level Random Forest transfers gracefully (80.22% on clips → 80.11% / 78.00% / 71.89% on 2.0 / 1.0 / 0.5 s windows; the first reported 36–39% was a feature-column-order bug, Section 15.4.2), and retraining on windows recovers part of the loss. **Final: HGBC, C = 1.0 s, H = 100 ms** (≈79.6% window-level test accuracy, 1.89 MB). The earlier "Phase 5 blocker" wording was an overstatement (Section 15.7).

**Detection lag, decision latency and smoothing lag (classifier-only lag measured on the streams, Section 15.9; pipeline effects still to be measured in Phase 5/6):**
- **Detection-lag floor ≈ context length.** A 1.0 s window is only dominated by the new noise type ≈0.5–1.0 s after a boundary, so right after a change μ will lag the true class for roughly that long regardless of the 100 ms hop. This is a limit of the context length, not of the hop; the 50/100/200 ms hop sweep does not remove it. Report it as a measured number on the streams (Section 15.6). *Measured (P02):* median 725 ms over the 50 detected boundaries (775 ms over all 54 with the 4 misses counted as infinite), range 75–2225 ms, excluding decision latency. These are empirical numbers on these streams, so "floor" should be read as a rough scale, not a hard minimum (individual boundaries were detected much sooner).
- **Decision latency ≈ 11–15 ms** (feature extraction + inference) is computed after the window closes; the swap affects only samples after that, so the pipeline must model it (at 16 kHz ≈ 180–240 samples). **Decided (v10):** a fixed 15 ms (240-sample) delay after the window closes (Section 15.11).
- **Smoothing lag.** Causal smoothing over the last k windows adds +0.1–0.6 pts window-level accuracy (Section 15.4.5) but delays switching by up to (k−1) hops; the trade-off is to be decided on the streams. **Decided (v10):** μ changes only after the same new class is predicted 3 times in a row (+200 ms at a 100 ms hop); no low-confidence fallback (Section 15.11).
- **Start-up:** until the first context window is full (the first 1.0 s), no classification exists, so a start-up μ (conservative/fallback) must be defined. **Decided (v10):** the tuned global μ is used until the first decision can take effect at 1.015 s (Section 15.11).
- **Weights untouched** across a swap stays the rule (Gap #2); a wrong μ then costs adaptation speed and dB, which is what Plot 4 quantifies.

**Measured on the test streams (v11, Sections 15.21–15.22):**
- **Switching lag:** after each boundary the class in use changes about 1 s late (F4: the 1.0 s window must fill with the new sound, then 3 identical predictions are needed). After start-up, periodic used the true class's μ̃ for 68.9% of samples (per class 0.50–0.78).
- **Decision latency:** median 10.29 ms per classifier call (desktop CPU, one thread, after warm-up), 0.9% of 9,510 calls over the 15 ms budget, max 71.58 ms. The simulation always applies exactly 15 ms.
- **Hop sweep:** 50 / 100 / 200 ms gave +0.168 / +0.142 / +0.106 dB against tuned_fixed (μ changes per stream 7.21 / 5.95 / 4.74); intervals overlap. Delay 0 / 15 / 100 ms: +0.144 / +0.142 / +0.131 dB.
- **The "open tension" above** (convergence slower than a hop) no longer matters in practice: with NFxLMS the tuning-file convergence times are 25–129 ms and the stream NR per segment is 37–59 dB by class.

---

## 5. Gap Analysis Table (Updated)

| Existing Approach | Identified Gap | This Project's Solution |
|---|---|---|
| Traditional Fixed-Step FxLMS | Static μ fails under changing noise environments | Replaces static μ with a dynamically assigned, category-optimized μ |
| End-to-End Deep Learning ANC (e.g., Deep ANC 2021) | Heavy neural networks, computationally expensive, not suitable for embedded systems | Lightweight approach: FxLMS DSP loop preserved, external ML optimizer for μ only |
| Mathematical VSS-FxLMS (MDPI 2025) | Still requires manual tuning of heuristic boundaries, not data-driven; and even where data-driven, evaluates a heuristic every audio sample | Data-driven Optuna framework finds optimal μ from actual noise data, updated periodically (~50–100ms) rather than continuously — see Section 4.3 |
| SFANC / CNN-based selective filter (Shi et al. 2021) | Selects entire frozen filter banks — no runtime adaptation, poor on unseen noise | Selects only μ, keeping FxLMS fully adaptive; graceful degradation on unseen noise |
| This project's own original design (one-shot classification) | Classified once at file start, froze μ for the whole file — could not track non-stationary acoustic environments within a stream | Periodic reclassification (~50–100ms hop) hot-swaps μ throughout playback — mirrors Sony/Apple's real-world cadence (Section 4.4, Section 6.1) |

### 5.1 What the evaluation found for each row (v11)

| Row above | What was measured | Result |
|---|---|---|
| Fixed-step FxLMS | One tuned step size (plain μ_global; normalized μ̃_global) | Plain: diverged on 6/19 test streams. Normalized: 0/19, and only 0.14 dB behind the noise-aware schedule |
| End-to-end deep ANC | Not compared experimentally | Lightweight claim rests on size/latency (1.89 MB, ≈ 10 ms per 100 ms) |
| VSS-FxLMS | Not compared experimentally | Engine revised to NFxLMS (fixed formula, no heuristic), Section 15.16 |
| SFANC | Not compared experimentally | P10a: on band-pass/causality-limited paths a pooled filter is within 1.85 dB of class filters; a wrong filter costs 4–10 dB (least-squares check, not SFANC itself) |
| One-shot classification | periodic − one_shot | +0.05 dB, interval includes zero: periodic updating adds nothing measurable on these streams |

---

## 6. Real-World Motivation

### What Budget Earbuds (~2,000–3,000 BDT) Actually Use

**Typical budget ANC earbuds in this price range** (e.g., QCY HT15, T13, and similar models commonly available in the Bangladesh market):
- Hybrid ANC (feedforward + feedback microphones)
- Marketed "adaptive" ANC (e.g., "45dB adaptive ANC") — but the actual mechanism is typically a small number of fixed preset modes (commonly 4): indoor, public transportation/transit, crowd, anti-wind
- User manually selects a mode, or a simple loudness/signature threshold triggers a preset
- **The ANC engine itself relies on manually-selected or threshold-triggered fixed modes rather than continuous ML-driven environment classification.** Some of these devices do market ML/AI-branded features (e.g., "AI-Enhanced ENC"), but on inspection this is applied to voice-call noise suppression — isolating the wearer's voice from background noise during phone calls — a separate subsystem from ANC parameter selection for ambient listening. No verified evidence exists of ML-driven acoustic *environment classification feeding into ANC parameter selection* at this price tier.

**The gap this fills:** These devices cannot distinguish between "I am near traffic" vs. "I am in a crowd" on their own — the user picks the mode, or a crude loudness threshold does. This project automates that classification — and goes further by optimizing the learning rate, not just the filter profile — and does so continuously as the environment changes, not just once.

**Note on evidentiary caution:** exact DSP/algorithm internals for any specific commercial device (chipset, precise adaptive-filter variant in use, whether call-quality ML architecture is a CNN/DNN/other) are proprietary and not publicly documented in verifiable detail. Claims above are limited to what is confirmed by retail/marketing listings (mode count, mic configuration, "AI-Enhanced ENC" branding for call quality) plus the general, well-documented pattern across the budget-ANC category — not a specific reverse-engineered claim about any one product's internals. Avoid citing unverified internal-architecture specifics (e.g., a named chipset or a specific neural-network type) at defense unless independently confirmed from an official source.

### The Real-World ANC Hierarchy

| Tier | Example | ANC Approach |
|---|---|---|
| Budget (~2–3k BDT) | Typical budget ANC earbuds (e.g., QCY HT15, T13) | Fixed modes, manual selection, static parameters |
| **This Research** | **Simulation** | **Periodic classification + dynamic μ tuning (two-timescale)** |
| Mid-range ($100–200) | SFANC-based systems | CNN selects pre-trained filter bank |
| Premium ($250+) | Apple AirPods Pro 3, Sony WF-1000XM5 | Continuous ML adaptation, real-time environment modelling |

### What Premium Devices Do (for contrast in paper)

- **Apple AirPods Pro 3:** H2 chip processes 6 microphones at 48,000 times/second, classifies context (walking pace, jaw movement, ambient pressure shifts), selectively adjusts ANC parameters within ~110–130ms
- **Sony WF-1000XM5:** AI Noise Mapping trained on 100M+ hours of urban audio, identifies specific sound categories, applies pre-optimized filter profiles every 50ms
- **Bose QC Ultra 2:** CustomTune maps individual ear canal geometry at setup and optimizes cancellation angles per user

### 6.1 Why the Premium-Device Cadence Matters for This Project's Architecture

Neither Sony's AI Noise Mapping nor Apple's H2 pipeline runs continuous per-sample heuristic adaptation — both operate on a **periodic reclassify-and-update cadence** (50ms and 110–130ms respectively). This is the direct real-world precedent for this project's two-timescale design (Section 4.4): classify periodically, hot-swap a parameter into an always-adaptive DSP loop, rather than either (a) freezing a filter after one classification (SFANC) or (b) continuously evaluating an adaptation heuristic every sample (VSS-FxLMS). This project's architecture is best framed as a **lightweight, interpretable approximation of the actual premium-tier pattern** — running the same classify-then-update loop at a coarser cadence and a fraction of the computational cost, suitable for budget hardware.

**v11 caution:** the cadence figures (Sony ~50 ms, Apple ~110–130 ms) and the device descriptions in this section have not been checked against an official source in this document. Verify and cite them before using them in the report, or leave them out (Section 15.8 item 28). Under the evaluation framing they are motivation only; no result depends on them.

---

## 7. Proposed Gaps to Address (From Discussion)

**v11 status of the gaps:** Gap #1 (μ + N tuning) — not done; N = 128 throughout. **Gap #2 (noise-aware μ with periodic reclassification) — evaluated: +0.14 dB over one tuned step size, oracle +0.26 dB, speed target not met (Section 15.21).** Gap #3 (optimizer comparison) — not done. Gap #4 (unseen noise) — not done; future work. Gap #5 (Pareto) — partly: Pareto fronts exist for plain (Phase 3) and normalized (P09) tuning; no μ–N surface.

### Gap #1 — Multi-Parameter Simultaneous Tuning (RECOMMENDED, WITH CAVEAT)
Tune both μ (step-size) AND filter length (N) simultaneously using Optuna's multi-objective search, per noise category, for offline analysis and the Gap #5 Pareto plot.

**Important caveat:** N is structural, not a hot-swappable scalar like μ — changing N mid-stream requires truncating or zero-padding the filter's weight vector, which discards learned state and creates a switching-transient confound in the live pipeline (it becomes impossible to tell whether a post-switch performance dip is from misclassification or from filter resizing). Therefore:
- Optuna searches N per category for **offline reporting/analysis only**.
- The live Phase 5 pipeline uses a **single fixed N** — set to **N_live = max(N across all categories)** — for the entire run. Only μ hot-swaps during live playback.
- Before building the full μ+N joint search, check whether the simulated primary/secondary path is the same across all noise categories (it likely is, since the path represents mic/speaker/room geometry, not the noise signal). If so, expect N to vary little by category — this is a legitimate null result worth stating plainly rather than treating as a failure, and it still feeds the Pareto plot.

**Status: deferred.** As of Phase 3 (see Section 15), N was temporarily set aside (fixed at 128) to prioritize getting a stable, generalizable μ per category first. Revisit once the μ-tuning pipeline (single-file vs. multi-file batch, see Section 15) is finalized.

### Gap #2 — Noise-Type-Aware μ Selection with Periodic Reclassification (CORE NOVELTY)
The primary contribution. Classify incoming noise category on a hopping window (~50–100ms) throughout playback — not just once at file start — and hot-swap the pre-optimized μ from a lookup table into the running FxLMS filter as the environment changes. Distinct from SFANC (Section 4.1) and from VSS-FxLMS (Sections 4.2–4.3). Implementation: 80-dim MFCC features + HGBC classifier (1.0 s context, 100 ms hop; Random Forest kept as the clip-level baseline), re-run periodically + Optuna-derived μ table.

### Gap #3 — Benchmark Comparison of ML Optimizers (EASY ADD-ON)
Compare Optuna TPE sampler vs random search vs grid search on the same FxLMS setup. No existing paper does this head-to-head comparison at this scale.

### Gap #4 — Generalization to Unseen Noise (STRONG ACADEMIC CONTRIBUTION)
Test how ML-tuned μ performs on noise categories it was never optimized for. Run Optuna on 4 categories, test on a 5th held-out category with a conservative fallback μ. Directly addresses a documented gap in SFANC literature.

**Related finding from Phase 3 (see Section 15):** cross-file generalization within a single category turned out to be a real, non-trivial concern even before considering cross-category generalization — a μ tuned on one jackhammer file (0.7474) diverged on 3/3 other unseen jackhammer files. This strengthens the motivation for Gap #4 and is now documented as an empirical finding in its own right, not just a hypothesis.

### Gap #5 — Convergence–Stability Pareto Visualization (VISUAL CONTRIBUTION)
Use Optuna's multi-objective mode to plot the trade-off curve between convergence speed and stability/overshoot. If Gap #1's joint μ+N search is pursued, this can become a genuine μ-vs-N-vs-convergence Pareto surface, using the offline per-category N results (Section 7, Gap #1) rather than the live pipeline's fixed N_live. Rarely visualized cleanly in undergraduate-level ANC work.

**Status: partially realized ahead of schedule.** The Phase 3 multi-objective Optuna study (attenuation ↑, convergence ↓) already produces a genuine 2D Pareto front per category (see Section 15), independent of the N dimension. This can be extended to 3D (μ, N, convergence) later if Gap #1's offline N search is revisited.

---

## 8. Tools and Stack

| Component | Tool |
|---|---|
| Programming Language | Python 3.10+ |
| Array/Signal Processing | NumPy, SciPy |
| Visualization | Matplotlib |
| Audio Processing | librosa, soundfile |
| ML Classifier | scikit-learn: final HistGradientBoostingClassifier (HGBC); Random Forest, ExtraTrees, SVM-RBF and logistic regression as comparisons; joblib for model files; threadpoolctl for single-thread inference timing |
| Hyperparameter Optimization | Optuna |
| Dataset | UrbanSound8K (free, pre-labeled, 10 noise categories) |
| ANC Algorithm | FxLMS (custom: `baseline_fxlms.py`, array-based `pipeline.py`) and power-normalized FxLMS (`nfxlms.py`, main engine since v11) |
| Environment | Conda env `anc_env`; run as `D:\Anaconda3\envs\anc_env\python.exe` (bare `python` resolves to base); versions recorded in `classifier_config.json`: python 3.10.20, numpy 2.2.6, scikit-learn 1.7.2, librosa 0.11.0, joblib 1.5.3, threadpoolctl 3.6.0; also optuna 4.9.0, pandas 2.3.3, matplotlib 3.10.9 (P09/P12 logs) |

---

## 9. Implementation Roadmap (Phase by Phase)

### Phase 1 — Environment Setup (Week 1) — ✅ COMPLETE
- Install: `pip install numpy scipy matplotlib librosa scikit-learn optuna soundfile`
- Download UrbanSound8K from urbansounddataset.weebly.com
- Create project folder structure: `/data`, `/features`, `/models`, `/results`

### Phase 2 — Baseline FxLMS (Weeks 1–2) — ✅ COMPLETE
- Implement `baseline_fxlms.py` with primary path filter, secondary path filter, FxLMS update loop, fixed manual μ
- Process WAV files frame-by-frame
- Record: MSE convergence curve, convergence time, noise reduction in dB
- This is the control — everything is compared against it
- **Status: closed out.** See Section 15 for the full debugging history (convergence-time bug, buffer-simplification assertion) and the `sanity_sweep.py` cross-category check that surfaced the jackhammer non-convergence finding.

### Phase 3 — Optuna μ (and Optional N) Tuning Per Category (Weeks 2–3) — ✅ COMPLETE (μ-only; N deferred)
- Write `optuna_tuner.py`: for each noise category, run 100 trials (μ-only) or 200–300 trials (μ+N joint search), minimizing MSE convergence time
- Run for minimum 4–5 categories (siren, engine idling, jackhammer, street music, air conditioner)
- If tuning N jointly: this is an **offline/analysis-only** search — output feeds Section 7 (Gap #1) and the Gap #5 Pareto plot, not the live pipeline directly
- Output: μ lookup table, e.g. `{"siren": 0.0042, "jackhammer": 0.0031, ...}`; if N was jointly tuned, also record N per category for reporting, and separately compute `N_live = max(N across all categories)` for use in Phase 5
- **Status: closed out (November 2026).** Multi-file, multi-objective pipeline finished; the μ lookup table (`results/optuna/optimal_params.json`) is final with N fixed at 128 (`N_live = 128` for now; Gap #1 remains deferred). The siren/street_music convergence-constraint fallbacks were diagnosed with a per-file script (`diagnose_per_file.py`) as artifacts of the batch-mean metric, not as uniformly slow adaptation, so no rerun or metric change was needed. The redundant post-hoc recomputation in `optuna_tuner.py` was also removed (numbers verified identical). Full details in Section 15.2.

### Phase 4 — Noise Classifier (Weeks 3–4) — ✅ COMPLETE
- Write `classifier.py`: extract 40 MFCC coefficients (mean + std = 80-dim feature vector) per file using librosa
- Train Random Forest on 80/20 split
- Target accuracy: >80% on held-out test set (a **minimum checkpoint, not a ceiling** — see Section 15 for full reasoning on why 80% specifically)
- Save model with joblib
- **Recommended internal ordering (see Section 15):** (1) extract MFCC features, (2) train/validate/test RF and confirm ≥80% checkpoint, (3) save the model, (4) only then apply data augmentation and compare before/after accuracy, (5) keep whichever version performs better feeding into Phase 5.
- Data augmentation (pitch shift, time stretch, background noise at low SNR, small time-shift/crop) deliberately deferred to the end of this phase — see Section 15 for reasoning.
- **Status: closed out.** Leak-free fold split (Folds 1–8 train, 9–10 test) confirmed with 80.22% held-out accuracy on the 80-dim MFCC baseline, clearing the Section 10 checkpoint. A confusion matrix surfaced one weak class (air_conditioner); a controlled ablation study (4 configurations: 80-dim baseline, 88-dim + spectral texture, 240-dim + delta/delta-delta, 240-dim + regularized RF) was run to investigate. The 80-dim baseline outperformed every augmented/expanded alternative on overall accuracy (81.41% on the ablation's unaugmented re-split) and was retained as the final Phase 4 model. Full details, numbers, and write-up framing guidance in Section 15.3 and Section 13.
- **Caveats (updated November 2026):** the 80.22% / 81.41% figures are *clip-level*, single-seed, single-split (folds 9–10) numbers; seed-to-seed standard deviation is ≈1.3 pts at that setting, and GroupKFold CV over folds 1–8 gives ≈66–68% for the windowed models (≈12 pts lower than the held-out folds 9–10 for every model, Section 15.4.4). Report both together (Section 13). The transfer to windows was measured in Phase 4b: gracefully (Section 15.4.2).

### Phase 4b — Windowed Classifier (prerequisite for Phase 5) — ✅ COMPLETE (November 26, 2026)
- Extracted 80-dim features from sliding context windows (C = 0.5 / 1.0 / 2.0 s, hop 100 ms, first 2.0 s of each clip, same leak-free split: folds 1–8 train, 9–10 test) and compared model families (RF, ExtraTrees, SVM-RBF, logistic regression, HGBC) on window-level CV (GroupKFold-8 on folds 1–8) and held-out accuracy, size and latency. Full results: Sections 15.4.1–15.4.8.
- **Decision (user):** **HGBC at C = 1.0 s, H = 100 ms.** Window-level test accuracy 79.6% (5-seed mean 79.79 ± 0.34%), CV 0.658, 1.89 MB, ≈9.4 ms inference + 5.3 ms feature extraction. The choice rests on size and latency, **not** on higher accuracy: RF is equal within noise (80.03%, 45.94 MB; a ≈12 MB RF matches it). See Section 13 for how to phrase this.
- **Frozen artifacts:** in `models/final/`: `hgbc_C1.0_H100.joblib`, `classifier_config.json`; in the project root: `classifier_runtime.py` (`FrozenClassifier`) and `test_classifier_runtime.py` (5 tests, all passing). Section 15.5.
- **Still open from Phase 4b:** hop sweep (50/100/200 ms) never run on the classifier; 0.75 s and 1.5 s contexts untested; smoothing k and low-confidence fallback to be decided on the streams (Section 15.8).
- Neural options stayed out of scope (they would blur the distinction from SFANC).

### Phase 5 — Two-Timescale Pipeline Integration (Week 4) — ✅ COMPLETE (P04–P11, November 28 – December 2, 2026)
- **v11 status:** done — P04 `pipeline.py` (15.12), P05 `stream_metrics.py` (15.13), P06 calibration streams (15.14), P07/P07a stability check (15.15), P08 NFxLMS engine (15.16), P09 normalized step-size tuning (15.17), P10 calibration and frozen threshold (15.19), P10a paths check (15.20), P11 main and supporting runs (15.21). The bullets below are the V10 plan, kept as history; where they differ, the Section 15 entries are what was done.
- ✅ **Done (P02, November 27, 2026):** non-stationary test streams built and validated by concatenating UrbanSound8K clips with 50 ms crossfades and known boundaries (19 streams, 54 boundaries, 4.0 s segments, folds 9–10; Section 15.9). They drive Plot 5 and the switching-transient analysis.
- ✅ **Done (P03, November 27, 2026):** tuned single global μ = 0.016242004498666092 for the main fixed-μ baseline (Section 15.10).
- **Use the frozen classifier only via `FrozenClassifier`** (Section 15.5): float input in [−1, 1] at 16 kHz, means-first feature order handled inside, μ lookup from `classifier_config.json`. Never hand-assemble feature columns (Section 15.4.8). Call inference single-threaded (`threadpool_limits(1)`), ≈11 ms versus ≈15 ms.
- **Pipeline design settled (November 28, 2026; full specification in Section 15.11):** the classifier hears the reference signal x(n); fixed 15 ms decision delay; tuned global μ at start-up and as the main baseline; μ changes after 3 identical predictions in a row, with no low-confidence fallback; divergence stops a run and is logged; per-segment noise reduction and a calibrated time-to-threshold speed measure, all fixed before any stream result. **Level scaling is settled:** both loaders apply no normalization, and the streams are neither rescaled nor clipped (Section 15.9). Divergence on loud segments is untested and must be checked.
- Write `pipeline.py` implementing the two-loop design:
  - `run_fxlms` accepts only a file path and always loads 2.0 s, so the pipeline needs its own sample loop that accepts an array. It must reproduce `run_fxlms` exactly on 2.0 s input at constant μ. `run_fxlms`'s attenuation, activity-threshold and convergence metrics are computed over the whole signal, so streams need per-segment / per-boundary metrics (designed in Section 15.11).
  - **Fast loop:** FxLMS running continuously at `N_live` (fixed filter length for the whole run)
  - **Slow loop:** every ~50–100ms, extract MFCC from the current window, classify, look up μ, hot-swap μ into the running FxLMS filter (filter weights persist across the swap — only step size changes)
- **Runs per stream (Section 15.11):** fixed μ = 0.0059 (secondary historical reference); tuned global μ (main baseline); one-shot (original design); periodic (the method: smoothed, 100 ms hop); true-class (diagnostic only); periodic without smoothing (supporting).
- **Supporting experiments, after the main results are recorded:** decision delay 0 / 100 ms and hop 50 / 200 ms, each rerunning only the smoothed periodic run; the hop sweep comes last.
- **Order of work:** P04 (`pipeline.py` + tests) → build calibration streams from folds 1–8 and run the tuned global μ only → freeze the speed threshold → main runs on the 19 test streams → supporting experiments.
- Build in stages: fast loop with a settable μ (check it reproduces the baseline output exactly) → hot-swap with an assertion that the weight vector is unchanged across a swap → 15 ms swap-timing tests and the start-up identity test → one-shot vs periodic → hop-size sweep.

### Phase 6 — Evaluation (Week 5) — ✅ RUN (P11–P12, December 2, 2026); target NOT met
- **v11 status (what replaced each planned plot):** Plot 1 (MSE curves) — not produced on streams; per-segment NR is used instead (T1, F1). Plot 2 (convergence time) — speed at 15 dB, all 54 boundaries tied (T4). Plot 3 (NR) — T1, T2, T3, F1, F2. Plot 4 (misclassification cost) — answered in part: oracle vs periodic (+0.26 vs +0.14 dB), the plain-engine divergences with a wrong-class μ (T5), and P10a's wrong-class filter loss (F7); dedicated pair experiments were not run. Plot 5 (μ over time) — F4 (class in use over time, which is the μ̃ schedule). Plot 6 (Pareto μ–N) — not done. Generalization test — not done. N by category — not varied. Periodic vs one-shot — answered: +0.05 dB, interval includes zero. The planned bullets below are kept as history.
- Plot 1: Side-by-side MSE convergence curves per noise category
- Plot 2: Bar chart — convergence time, all methods, all categories
- Plot 3: Bar chart — noise reduction in dB, all methods
- Plot 4: Misclassification cost test — what happens when the wrong μ is assigned; extended to also isolate **switching-transient cost** (the performance dip immediately after a reclassification event, separated from misclassification itself). Priority pairs from the confusion matrices (Section 15.4.5): air_conditioner → jackhammer (≈24–26% of air_conditioner windows; μ ratio 1.84×) and → street_music (≈20–24%; μ ratio 10.6×), siren → street_music (≈13–15%; 8.5×)
- Also report on the streams: window-level accuracy on pure regions vs near boundaries, and the detection lag in ms (Section 15.6)
- Plot 5 (new): μ-over-time trajectory — shows μ hot-swapping live as a file plays through multiple acoustic environments
- Plot 6 (new, if Gap #1 pursued): convergence–stability Pareto front across μ and N (Gap #5)
- Generalization test: tune on N categories, test on unseen category with fallback μ
- State plainly whether N varied meaningfully by category (Section 7, Gap #1) and whether periodic reclassification measurably outperformed one-shot classification, or whether switching overhead offset the gains
- **Stream metrics and the Phase 6 target are defined in Section 15.11** (per-segment noise reduction; time to a calibrated noise-reduction threshold after each boundary; target judged against the tuned global μ). Plots 1–2 on the streams use these definitions, not the Phase 2–3 peak-anchored convergence time.

### Phase 7 — Write-Up (Week 6+) — IN PROGRESS (December 2026)
- **v11 outline (evaluation framing; adjust to the DIU template if one is given):** Introduction (budget ANC motivation; the research question) → Background (FxLMS, NFxLMS, VSS-FxLMS, SFANC, ML for ANC) → Related work with a verified comparison table → Method (engine, Optuna tuning, classifier, two-timescale pipeline, streams, metrics, pre-registration and disclosed revisions) → Results (stability; main result; speed target; supporting comparisons; classifier behaviour on streams; paths check) → Discussion (why the gain is small; what it means for budget devices) → Limitations and future work → Conclusion. Numbers only from `results/report_assets/numbers.json`. The planned bullets below are V10's and still useful for the background and method chapters.
- Introduction: use budget ANC earbuds (e.g., QCY HT15) as real-world motivation; frame the two-timescale design as approximating Sony/Apple's real cadence (Section 6.1)
- Background: FxLMS, VSS-FxLMS, SFANC (position distinctly — Section 4)
- Architecture decision: briefly justify the FxLMS-over-VSS-FxLMS choice (Section 4.3) — committee members may ask about this directly
- Gap Analysis: updated table (Section 5)
- Methodology: Phases 2–5, including the two-loop design and the N_live fixed-filter-length tradeoff (Section 7, Gap #1)
- Results: Phase 6 plots, including the μ-over-time trajectory and switching-transient analysis
- Conclusion: what was proven, future work (real-time, hardware deployment, live filter-length adaptation via a different mechanism)

---

## 10. Validation Checkpoints

| After Phase | Required Before Proceeding | Status |
|---|---|---|
| Phase 2 | FxLMS converges visually on at least one noise file | ✅ Met — confirmed across all 5 target categories via `sanity_sweep.py`; jackhammer's non-convergence documented as a genuine finding, not a bug (Section 15) |
| Phase 3 | Different categories produce meaningfully different optimal μ values; if N was jointly tuned, check (and state plainly) whether N varies meaningfully by category or converges to similar values across categories | ✅ Met — μ values vary meaningfully by category (0.0032–0.0625, Section 15.2); N-tuning deferred (Section 7, Gap #1); siren/street_music fallback selections diagnosed as batch-mean artifacts (Section 15.2) |
| Phase 4 | Classifier accuracy >80% on held-out test set | ✅ Met at clip level — 80.22% (production model), 81.41% (ablation baseline re-split); see Section 15.3. Single-seed (≈1.3 pts seed std). Window-level accuracy was measured in Phase 4b (Section 15.4) |
| Phase 4b | Window-level accuracy reported on sliding context windows with the same leak-free fold split; model-family comparison logged | ✅ Met — HGBC at C=1.0 s / H=100 ms: 79.6% window-level test (CV 0.658); five model families × three contexts logged; classifier frozen (Sections 15.4–15.5) |
| Phase 5 | Periodic pipeline runs end-to-end without errors; μ hot-swaps correctly during playback without resetting filter weights; at least one hop-size value tested | ✅ Met — runs end to end (P11: 228 stream runs, 9 normalized runs with 0 divergences); weights unchanged across swaps (P04 assertion); swap timing and start-up identity tested; hops 50 / 100 / 200 ms tested (Sections 15.12, 15.21) |
| Phase 6 | ML-tuned μ converges faster than fixed μ on at least 3 of 5 categories; periodic reclassification is compared against the original one-shot design, and the result (improvement or null) is stated as it actually came out. *Operational definition (v10, Section 15.11):* periodic vs the tuned global μ, per boundary, time to a calibrated noise-reduction threshold; a class is won with more wins than losses; the target is met if ≥ 3 of 5 classes are won | ❌ **Not met** — periodic won 0 of 5 classes against the tuned fixed μ̃: all 54 boundaries tied, 51 at the 100 ms measurement floor. Periodic vs one-shot: +0.05 dB mean per-segment NR (interval includes zero). Stated as it came out (Section 15.21) |

**Note:** If Phase 3 produces similar μ values across all categories, the core hypothesis is weakened but the null result is itself publishable. The same applies if N doesn't vary meaningfully by category, or if periodic reclassification doesn't measurably beat one-shot classification. State the result as it actually came out, whichever way that is.

---

## 11. Learning Roadmap (For Students Starting from Near Zero)

| Week | Focus | Resource |
|---|---|---|
| 1–2 | Python basics | CS50P (cs50.harvard.edu/python), stop after Week 5 |
| 3 | NumPy + Matplotlib | numpy.org/doc/stable/user/absolute_beginners.html + matplotlib pyplot tutorial |
| 4 | FxLMS concept + first implementation | YouTube: "LMS algorithm explained", "FxLMS active noise control"; then GitHub examples |
| 5–6 | MFCCs, Random Forest, scikit-learn, Optuna | StatQuest YouTube (Random Forest video); scikit-learn.org getting started; optuna.readthedocs.io first tutorial |
| 7 | Baseline FxLMS + Optuna tuning | Begin Phase 2–3 of implementation |
| 8 | Classifier training | Phase 4 |
| 9 | Two-timescale pipeline integration (fast FxLMS loop + slow periodic reclassification loop) | Phase 5 |
| 10 | Evaluation, plots, write-up prep | Phases 6–7 |

---

## 12. Key References (From Proposal + Discussion)

1. Zhang & Wang (2021). Deep ANC: A deep learning approach to active noise control. *Neural Networks.*
2. Luo, Shi & Gan (2022). A Hybrid SFANC-FxNLMS Algorithm for Active Noise Control Based on Deep Learning. *IEEE Signal Processing Letters.* — **Most directly related prior work**
3. Ferrer, de Diego & Gonzalez (2026). Low-Complexity Machine Learning Models for Active Noise Control in Nonlinear Systems. *IEEE Open Journal of Signal Processing.*
4. MDPI (2025). Variable Step-Size FxLMS Algorithm Based on Cooperative Coupling of Double Nonlinear Functions. *Symmetry.*
5. Shi et al. (2021). Selective Fixed-filter Active Noise Control Based on Convolutional Neural Network. *Signal Processing.* — **SFANC baseline to differentiate from**
6. Meta-learning based SFANC System with ResNet Classifier (April 2025). arXiv:2504.19173 — **Most recent SFANC work**

**Literature in the Defense Project (added v8):** the Project holds 18 PDFs (e.g., the Ferrer et al. low-complexity ML-for-ANC paper, SFANC/selective fixed-filter papers, the fuzzy-feedback neural ANC controller, a Journal of Electrical and Computer Engineering 2023 ML-for-ANC investigation, and several arXiv preprints 2504.04450, 2504.19173, 2508.00603, 2601.06981, 2208.08440, 2208.08082, 2603.00508). They have **not** been summarized into this document; read a paper before citing it, and add verified entries to the list above.

**v11:** the Project PDFs are still not summarized here. Before writing related work, read at least Luo et al. 2022 (its hybrid SFANC-FxNLMS already pairs filter selection with a *normalized* FxLMS, which bears directly on the engine revision) and the most recent selective and ML-for-ANC papers in the Project, and add verified entries (Section 15.8 item 27).

---

## 13. Important Framing Notes for the Paper

### 13.0 V11 framing notes (December 2026) — these take precedence over older notes below where they conflict

- **The thesis is an evaluation study (Option A, 15.18).** Lead with the research question: *is it worth making the learning rate of an adaptive FxLMS controller noise-aware, with a lightweight classifier suitable for budget hardware?* The pipeline (classifier → μ̃ table → hot-swap) is the instrument that answers it. Do not present the small gain as a win, and do not hide it.
- **Main result sentence (use these numbers from `numbers.json`):** *"On 19 non-stationary test streams (73 segments), the noise-aware periodic schedule improved mean per-segment noise reduction over a single tuned step size by 0.14 dB (median 0.16 dB; 95% cluster-bootstrap interval 0.006–0.246 dB; 11 segments better by more than 0.5 dB, 59 within ±0.5 dB, 3 worse). A perfect-classifier diagnostic improved it by 0.26 dB."* Then: periodic captures ≈ 55% of a very small ceiling.
- **Phase 6 target: state it plainly as not met.** *"The pre-registered speed target (faster to 15 dB in at least 3 of 5 classes) was not met: all 54 boundaries tied, 51 of them at the 100 ms measurement floor, so this measure could not separate the schedules on this testbed."* Mention early NR (10 wins vs 3, 4/5 classes) only as a supporting observation, in the same paragraph, never as a replacement.
- **Periodic vs one-shot:** +0.05 dB, interval includes zero. Say updating every 100 ms is not distinguishable from choosing once on these streams.
- **Engine effect, not ML effect:** the +30.4 dB of periodic over fixed 0.0059 comes from power normalization. Never present it as a classifier gain. The stability story (plain 6/19 and 12/19 divergences vs 0/171 normalized runs) is a real finding about the engine.
- **Plain-engine pair:** not claimed better (rule 15.11 decision 6.7). Wording: *"With plain FxLMS, noise-aware switching diverged on 12 of 19 streams against 6 of 19 for one fixed step size; six of its divergences happened with a wrong class's step size, four with the correct one and two at start-up."*
- **Why the gain is small (two reasons, both measured):** (1) once normalized, the tuned class step sizes are within 1.18× of each other (P09); (2) on the simulated paths the optimal filter is identical for every noise type (exact inversion, 15.20). State the second as a property of the testbed and a limitation, not as a general law.
- **P10a wording:** descriptive least-squares check, not an adaptive-filter result. *"On band-pass and causality-limited paths, one pooled filter came within 1.85 dB of class-specific filters, while the worst wrong-class filter cost 4–10 dB."* Scope the 1.85 dB to those two setups; mention the siren exception in one clause.
- **Hop reporting rule (user, Nov 28) applies:** report all three hops in one table with equal detail, and in the results and conclusion: *"A 50 ms hop gave the highest mean (+0.17 dB, 0.03 dB above the pre-specified 100 ms); this was found on the test streams and was not chosen in advance; the three intervals overlap."*
- **Classifier lag:** report the true-μ share (68.9%) and the ≈ 1 s switching lag after each boundary (F4); label the "mostly lag, not misclassification" reading as an estimate.
- **Timing:** median 10.29 ms per call on a desktop CPU (one thread, after warm-up), 0.9% of calls over the 15 ms budget, max 71.58 ms; not an embedded figure.
- **NFxLMS vs VSS-FxLMS (expect the question):** NFxLMS normalizes by input power with a fixed formula and one fixed regularizer (δ = 1.28 × 10⁻⁴); it has no heuristic parameters to tune, costs one dot product (or a running-sum update) per sample, and ran ≈ 1.10× slower than plain FxLMS in this simulation. Section 4.3's rejection of VSS-FxLMS still stands; the engine revision is a disclosed, standard stability remedy.
- **Revisions must be visible:** the engine change (15.16), the new baseline (15.19) and the frozen threshold (15.19) were all made before any test-stream run, on tuning and calibration data. Say so in the methodology, and report the plain-engine runs as the original design.
- **Positioning (replaces "lightweight approximation of premium devices" as the lead claim):** commercial devices and SFANC make the *filter or mode* noise-aware; VSS-FxLMS adapts μ with a fixed formula; this thesis measures whether the *learning rate* is worth making noise-aware. The answer, on this testbed, is "very little once normalized", which is consistent with what devices do.
- **Use `numbers.json` and `results/report_assets/` as the only source of numbers in the report**; round in the text, keep full precision in tables.
- **The Phase 2–4 material (convergence-time metric, Phase 3 Pareto fronts, classifier ablations) is now background and method history.** Keep it short in the report; it is no longer the headline.

### 13.1 Earlier framing notes (V10 and before; still valid unless 13.0 says otherwise)

- **Do not claim** this replaces deep learning ANC — claim it is a lightweight, interpretable alternative for resource-constrained systems
- **Position against SFANC explicitly** — same high-level idea (classify then adapt), different mechanism (μ selection vs filter selection), different property (always-adaptive vs lookup-based)
- **Position against VSS-FxLMS explicitly** — considered and rejected as the engine (Section 4.3); data-driven periodic parameter selection instead of a hand-crafted continuous heuristic
- **Frame the architecture as approximating real premium-device behavior** (periodic classify-and-reselect, Section 6.1) rather than as adopting classical VSS-FxLMS-style continuous adaptation
- **Periodic reclassification strengthens Gap #2** — do not present it as a second, independent novelty pillar in the abstract
- **State the N_live = max(N across categories) tradeoff explicitly** in the methodology — it's a deliberate design choice tied to the resource-constrained framing, not an oversight
- **Use budget ANC earbuds (e.g., QCY HT15)** as concrete motivation in the introduction — these devices use manual/threshold-triggered fixed modes for ANC parameter selection; this project automates that classification, continuously, at negligible computational cost. Be precise about scope: any ML branding on these devices (e.g., "AI-Enhanced ENC") applies to voice-call noise suppression, not ANC environment classification — see Section 6 for the exact, defensible phrasing and its evidentiary caveats.
- **The misclassification analysis (Phase 6, Plot 4)** is a contribution in itself — no paper at this level has cleanly quantified the cost of wrong μ assignment on ANC performance; the added switching-transient isolation strengthens this further
- **State plainly** whether filter length varies meaningfully by category, and whether periodic reclassification measurably outperforms one-shot classification — both a positive and a null result are legitimate, publishable findings here
- **Be upfront about μ generalization within a category** (new, from Phase 3) — a single-file-tuned μ is not automatically safe across other files of the same category; the batch/multi-file tuning approach and the jackhammer divergence finding (Section 15) are worth stating explicitly as a methodological lesson, not hidden as a false start
- **Classifier choice (Phase 4 → 4b) — how to phrase it.** Phase 4 used a Random Forest for consistency with the lightweight, non-neural framing; the ablation varied features and RF regularization but not the model family. Phase 4b then compared RF, ExtraTrees, SVM-RBF, logistic regression and HGBC on windows, and the final classifier is **HGBC at C = 1.0 s / H = 100 ms**. Do **not** say HGBC is more accurate: at C=1.0 it is a statistical tie with RF (5-seed means 79.79 ± 0.34% vs 79.35 ± 0.68%; test 79.60% vs 80.03%; CV 0.658 vs 0.684, all inside the ±0.08–0.09 fold spread). Say it was chosen because it matches the forest's accuracy at a fraction of the size (1.89 MB vs 45.94 MB; a Random Forest needs ≈12 MB to match) with comparable latency. Suggested sentence: *\"After comparing five model families on 1.0 s windows, we selected a histogram gradient-boosted classifier: it matched the accuracy of a Random Forest (≈80% window-level) at 1.89 MB versus 45.94 MB.\"* Interpretability caveat: HGBC is less directly interpretable than RF, so decide whether the novelty statement keeps the word \"interpretable\" and what it refers to (Section 15.8, item 17). No significance test was run; do not use \"statistically best\".
- **Clip-level vs window-level accuracy** — state which one is reported. Clip-level: 80.22% (Phase 4 RF, folds 9–10, 925 clips). Window-level (Phase 5 classifier): ≈79.6% for HGBC at C=1.0 s (10,084 test windows from 924 clips); windows from the same clip are strongly correlated (90% overlap), so the effective sample size is closer to the clip count than to the window count. The old clip-level model transfers with only a 2.2-pt drop at C=1.0 (0.1 pts at 2.0 s, 8.3 pts at 0.5 s), so retraining on windows is useful but was not essential — never write that the transfer failed.
- **CV and held-out numbers must be reported together.** GroupKFold-8 CV on folds 1–8 gives ≈66–68% for every windowed model, while folds 9–10 give ≈79–81%; the ≈12-pt gap is the same for all models, so it reflects fold difficulty (folds 9–10 are easier), not a model-specific problem. State both, explain the difference in one sentence, and avoid presenting only the larger number.
- **Noise-level language.** The seed std is ≈1.3 pts for the clip-level model at C=2.0 (12 runs), ≈0.7 pts (RF) and ≈0.3 pts (HGBC) at C=1.0; fold-to-fold std is ≈0.08–0.09. Differences of 1–2 pts between models are within noise. An earlier 84.20% for a retrained clip model was seed luck (mean 81.80%).
- **Latency and size labelling.** Always say: desktop CPU, single window, median of ≥200 calls, MB = bytes/1024². The default `n_jobs=-1` RF figure (27 ms) is a threading artifact on single-row calls; use the controlled figures (RF 8.5 ms, HGBC 9.4 ms, feature extraction 5.3 ms) or the frozen wrapper's 11.0–14.9 ms total. These are not embedded measurements.
- **Feature-order hazard (one sentence for the methodology).** The Phase 4 model expects interleaved (mean_0, std_0, …) columns, while all windowed models were fitted on bare arrays in means-first order; a wrong order silently drops accuracy to chance-like levels (RF 0.81 → 0.36, HGBC 0.80 → 0.24), so inference goes through one wrapper with parity tests (Sections 15.4.8, 15.5).
- **Do not cite the retracted claims** listed in Section 15.7 (36–39% transfer, 549 skipped clips, \"HGBC is faster/outperforms RF\", GB model sizes, \"microseconds\" inference). Use `results/windowed/*.csv/.txt` as the source of truth, not the superseded PDF report.
- **Siren/street_music fallback selections (Phase 3)** — state it in one sentence with numbers: per-file analysis at the selected μ showed the fallback reflects the batch-mean metric rather than uniformly slow adaptation (siren converged on all 10 files, median 147 ms, one 786 ms outlier lifting the mean to 209 ms; street_music median 110 ms among the 8 files that converged, with 2 files not reaching −10 dB settling scored at the 1000 ms penalty, raising the mean to 298 ms). The 2/10 non-convergence on street_music is a real 20% failure rate and should be stated as a number, not omitted.
- **Attenuation definition (Phase 3)** — the Pareto/scatter plots use search-time attenuation (non-converged files count as 0 dB), while `optimal_params.json` reports post-hoc attenuation (raw attenuation kept when positive; e.g., street_music 7.02 dB in the table vs ≈6.84 dB at the plotted point). Pick one definition for the thesis, state it in the methodology, and make table and plots agree or label them differently.
- **μ tuning did not respect the classifier fold split.** The μ-tuning files were sampled from all 10 folds; 7 of the 50 are in folds 9–10 (fold 9: 4, fold 10: 3). Say so in the methodology. Test streams exclude those files and every clip from a source recording (fsID) used in tuning; any per-clip evaluation on folds 9–10 must exclude at least the 7 files.
- **Only the first 2 s of clips were ever used before the streams.** Both μ tuning and classifier training used seconds 0–2; the streams use seconds 0–4. State this. On the streams, classifier accuracy showed no overall drop in seconds 2–4 (descriptive only, Section 15.9); the effect on μ is unmeasured.
- **Stream results are not comparable with the 79.6% test accuracy.** The 82.9% pure-window figure comes from 73 selected clips (dense clips only, tuning recordings excluded). Never present it as an improvement. Jackhammer's 17 stream segments come from only 6 source recordings, so clip count overstates variety.
- **Detection lag — how to phrase it.** Classifier-only, excluding decision latency, measured to the end of the first of three consecutive correct windows (confirming all three adds 200 ms). Always give the 4 never-detected boundaries (of 54) with the median.
- **80% classifier accuracy is a floor, not a ceiling** — be ready to explain why it was set there (Section 15): the classifier is a supporting component feeding into an already error-tolerant, self-correcting FxLMS loop (Section 4.1), not the thesis's core contribution.
- **The Phase 4 feature/augmentation ablation study (Section 15.3)** is worth reporting as evidence of rigor: air_conditioner recall stayed in a narrow 50–54% band across four independent configurations (baseline MFCCs, added spectral-texture features, added delta/delta-delta features, augmented training data), and every added complexity slightly *underperformed* the simple 80-dim baseline. Frame this as a systematic, ruled-out investigation that justified keeping the simpler model — not as a confession that the classifier "can't" distinguish a class. The correct framing verb is "we investigated X, ruled out Y and Z, and retained the simpler model because it performed best and matched the project's lightweight framing" — not "our classifier struggles with X."
- **On transparency vs. how much airtime a finding gets** — this thesis's whole approach (see Section 10's recurring emphasis on stating results as they are, and the μ-generalization lesson in Section 15.2/15.3) is to never hide or misrepresent a real finding, especially anything a committee member could ask to see reproduced. But *disclosing the fact* and *how much emphasis/space it occupies in the write-up* are two different decisions. The underlying numbers and methodology should always be reportable and defensible on request. In the actual write-up, however: lead with the strong, passing numbers and the correct methodology; state a negative/limiting finding in one or two confident, forward-looking sentences (what was investigated, what was ruled out, what it fed into next — e.g., Phase 6's misclassification-cost analysis); then move on. Don't let a single weak class or an unresolved diagnostic question become a subsection of its own or dominate a section's word count. This applies to future findings too (e.g., the now-resolved Phase 3 siren/street_music convergence question, Section 15.2) — resolve them and state the outcome plainly, but keep them proportionate to their actual importance in the overall contribution.
- **Which signal the classifier hears (v10).** The classifier listens to the reference signal x(n). Suggested wording: *"We assume a feedforward (or hybrid) arrangement with an ideal reference signal; the classifier analyses the reference microphone, which the controller does not alter."* Because x(n) does not depend on μ, the predictions are the same in every run.
- **Two fixed-μ baselines.** The main baseline is one global μ tuned with the same files, method and selection rule as the class table (0.016242, Section 15.10); 0.0059 (the Phase 2 hand-picked value) is a secondary historical reference. Neither is adjusted after stream results. Judge the Phase 6 target against the tuned global μ.
- **The table-vs-global comparison on the 50 tuning files is not a test result** (table 12.99 dB / 194 ms / 0 diverged vs global 11.90 dB / 258 ms / 1 diverged): the μ values were tuned on these files and the table was given the true class. Call it in-sample.
- **The true-class run is a diagnostic,** not the method's result and not a guaranteed best case.
- **Larger μ, more divergence (Section 15.10).** On the 50 tuning files the number of diverged files never falls as μ rises (0/50 up to μ ≈ 0.0031; 4/50 at the siren μ; ≈ 11–12/50 at the jackhammer μ). Each table μ was stable on its own class's files; the risk is a large μ applied to another kind of sound. Measured on 2 s clips from an empty filter, not on streams.
- **1000 ms penalty flaw (Phase 3 metric).** Three converged files took 1,192–1,457 ms, longer than the 1000 ms score given to a file that never converges, so the metric can rank failure above slow success. Not changed retroactively; its effect on the selected μ values was not measured; the stream metrics do not use the penalty. State it in one sentence in the limitations.
- **Hop sweep reporting rule (user, November 28).** 100 ms is the pre-specified setting and the main result. If 50 or 200 ms is better (higher average per-segment NR difference against the tuned global μ, or more classes won on the speed target), say so in the results and the conclusion with its numbers, plus one sentence that it was found on the test streams and not chosen beforehand. All three hops go in the same table with equal detail.
- **Divergence recovery is future work.** Suggested sentence: *"A reset-based recovery safeguard was not implemented and is left as future work."*
- **Revisions after seeing results.** Improving the method is allowed: disclose it as a revision, develop it on data other than the test streams, and keep reporting the original pre-specified results. A null result is reportable (Section 10).
- **Do not cite** `verify_all_stability.py` results (its "unseen" files are tuning files, Section 15.7 row 27) or the `opt_history_*` / `slice_*` plots (origin unknown, Section 15.10).

---

## 14. Architecture Decision Log

Record of major design decisions made after the original proposal, kept here for defense preparation and continuity across sessions.

| Decision | Reasoning | Where documented |
|---|---|---|
| Keep FxLMS, reject VSS-FxLMS as the adaptive engine | Computational mismatch with budget-hardware framing; real premium devices (Sony/Apple) don't use continuous per-sample heuristic adaptation either; timeline/defense risk of a new adaptation law | Section 4.3 |
| Adopt two-timescale architecture (periodic reclassification, ~50–100ms) | Closes the "static once picked" gap in the original one-shot classification design, without VSS-FxLMS's cost; mirrors Sony (~50ms) / Apple (~110–130ms) real-world cadence | Section 4.4, Section 6.1 |
| Add filter length (N) to Optuna search, offline only | N is structural, not a hot-swappable scalar — live resizing discards learned filter state and creates a switching-transient confound. N is tuned per category for offline analysis and the Gap #5 Pareto plot; the live pipeline fixes N at `N_live = max(N across categories)` | Section 7 (Gap #1), Phase 3 & 5 |
| Anchor convergence-time metric to peak MSE, not signal onset | Original onset-relative definition produced false 0.0ms "convergence" because the moving-average MSE window was still near-empty right at signal onset. Redefined as time from peak MSE to 10% of peak (−10dB settling), searched strictly after the peak | Section 15, Phase 2 debugging log |
| Move from single-file to multi-file (batch) μ tuning per category in Optuna | A μ tuned against one jackhammer file (0.7474, near the search ceiling) diverged on 3/3 other unseen jackhammer files. Single-file tuning was found to systematically overstate performance by finding fragile, boundary-seeking optima. Batch tuning (K files per trial, averaged loss) trades some peak attenuation for genuine cross-file stability | Section 15, Phase 3 iteration history |
| Move from single-objective (weighted scalar) to multi-objective Optuna (maximize attenuation, minimize convergence, explicit constraint-based selection) | The original scalar loss (`-attenuation + weight*conv_time`) had a convergence-time weighting so small it was effectively negligible, making the optimization implicitly attenuation-only despite the roadmap's stated goal of minimizing convergence time. Multi-objective mode with an explicit, logged selection criterion (`max attenuation with convergence ≤ threshold`, else fallback) makes the tradeoff transparent and defensible | Section 15, Phase 3 iteration history |
| Use Random Forest (not XGBoost or other boosted/neural models) for the Phase 4 classifier — **superseded for the live classifier by the Phase 4b HGBC decision below; RF remains the Phase 4 clip-level baseline** | Consistency with the project's stated "lightweight, interpretable, non-neural" framing (Section 13); RF inference is trivial at the ~50–100ms reclassification cadence claimed in Section 4.4; the 5-class MFCC task is a modest tabular problem unlikely to need a heavier model to hit the accuracy target; RF feature importances are easier to explain at defense than boosted-tree internals | Section 15 |
| Set Phase 4 classifier accuracy checkpoint at >80%, not maximized toward ~100% | Classifier accuracy is a supporting metric, not the thesis's core novelty; FxLMS's self-correcting adaptivity (Section 4.1) makes misclassification recoverable rather than catastrophic (unlike SFANC), so the risk profile of a sub-100% classifier differs from a standalone classification thesis; 80% is meaningfully above chance level (20% for 5 classes) and realistic given acoustic overlap between some categories (e.g., engine_idling vs air_conditioner); time is better spent on Phase 5 integration than marginal classifier gains | Section 15 |
| Defer data augmentation to the end of Phase 4, after baseline classifier training | Augmentation is meant to measurably improve an already-trained classifier, not be built in blind; training the plain-MFCC baseline first gives a clean before/after accuracy comparison and de-risks Phase 5 by getting a working, saved model in place early | Section 15 |
| Retain the original 80-dim MFCC feature set (mean+std) and drop augmentation, spectral-texture features, and delta/delta-delta features for the final Phase 4 classifier | A controlled ablation study (Section 15.3) testing 4 configurations against the same leak-free fold split showed every added feature set and augmentation strategy performed equal to or worse than the simple 80-dim baseline, both overall and specifically for the weakest class (air_conditioner). The 80-dim model was fastest, simplest, best- or tied-best-performing on every class, and most consistent with the project's "lightweight, interpretable" framing (Section 13) | Section 15.3 |
| State negative/limiting findings plainly but proportionately — never hide a real result, but control how much emphasis it receives in the write-up | Undergraduate thesis defenses reward demonstrated rigor (running controlled experiments, ruling out causes systematically) far more than they penalize a plainly stated limitation; but dwelling on a weak result at length can misrepresent its actual importance relative to the project's core contribution. Facts must always be reproducible/defensible on request; emphasis and framing are a separate, legitimate editorial decision | Section 13 |
| Generalize real-world motivation from a single named device (QCY HT15) to the broader "budget ANC earbuds" category, and precisely scope the "no ML" claim | A web-search check surfaced marketing claims of "AI-Enhanced ENC" on the HT15 and similar devices. Investigation clarified this ML branding applies to voice-call noise suppression (isolating the wearer's voice), a separate subsystem from ANC parameter selection — the actual gap this thesis targets. The claim was narrowed accordingly and unverifiable internal-architecture specifics (chipset names, neural-network type) were excluded as non-defensible at title defense | Section 6 |
| Close Phase 3 with no rerun or metric change after the per-file diagnostic | `diagnose_per_file.py` reproduced the JSON batch averages exactly (diff 0.00e+00 on all five categories) and showed siren/street_music fallbacks are batch-mean artifacts (one 786 ms outlier for siren; 1000 ms penalty on 2 non-converged files for street_music). Medians were 146.8 ms and 110.3 ms. The convergence metric, selection rule and 200 ms threshold were left unchanged; the finding is reported with numbers | Section 15.2 |
| Replace post-hoc recomputation in `optuna_tuner.py` with reads from `best_trial.user_attrs` (post-hoc definition) | The recomputation was redundant because `run_fxlms` is deterministic. The new `user_attrs` values deliberately use the post-hoc attenuation definition so reported numbers (street_music 7.0161 dB / 298.18 ms; siren 13.0587 dB / 209.31 ms) are unchanged. Cleanliness fix, not a meaningful speedup (the earlier "34% faster" small-config timing is not citable: the OLD run ran first and paid warmup costs) | Section 15.2 |
| Add Phase 4b: windowed classifier + model-family comparison before Phase 5 — **executed (November 2026)** | The Phase 4 model is trained on whole-clip features but Phase 5 classifies every 50–100 ms. A longer sliding context window with a 100 ms hop keeps the update cadence while giving the features enough frames. Outcome: the clip-level model transferred gracefully (the initially reported collapse was a column-order bug), and retraining on windows recovered ≈2 pts at 1.0 s; the family comparison fills the gap that the ablation never varied the model family | Section 4.4, Phase 4b, Section 15.4 |
| Build multi-category concatenated test streams for Phase 5/6 — **built November 27, 2026** | Single UrbanSound8K clips contain one environment, so periodic reclassification has nothing to track; concatenated streams with known boundaries are needed for the μ-over-time plot and switching-transient analysis. Design: 4.0 s segments, 50 ms equal-power crossfade, folds 9–10 only, μ-tuning recordings excluded, three stream families | Phase 5, Sections 15.6, 15.9 |
| **Final classifier: HGBC at C = 1.0 s, H = 100 ms** (user decision, November 26, 2026) | Accuracy tie with RF within noise (79.6% vs 80.0% test; 5-seed means 79.79 vs 79.35%); HGBC is 1.89 MB vs 45.94 MB (a ≈12 MB RF is needed to match), with comparable single-window latency (9.4 vs 8.5 ms inference). C=1.0 chosen over 0.5 s (≈1.7–1.8 pts lower for HGBC, 62,996 train windows) and 2.0 s (one window per clip, so not a sliding window and clips shorter than 2.0 s are lost). **Not** chosen because it is more accurate | Sections 15.4.9, 15.5 |
| Keep the Phase 4 Random Forest as the clip-level baseline; do not delete or modify `models/classifier.pkl` | It is the Phase 4 deliverable (80.22%) and the comparison for the transfer experiment | Section 15.4.2 |
| Select models by CV on folds 1–8 only; touch test folds 9–10 once for reporting | Prevents test-set selection. The earlier Prompt 4 rule that mixed test accuracy into selection was a mistake and is logged in Section 15.7 | Section 15.4.4, 15.7 |
| Keep the 2.0 s truncation and do not pad or silence-filter clips | Truncation matches the Phase 4 extraction (feature parity verified, 0.00e+00); padding would invent signal; silence is rare at C=1.0 (siren 2.97% low-RMS windows is the maximum) | Section 15.4.1, 15.4.3 |
| Freeze the classifier behind a wrapper (`FrozenClassifier`) with a config file and parity tests | The feature-column-order hazard (silent 0.81 → 0.36 accuracy drop) and the μ table must be shared by every downstream script | Sections 15.4.8, 15.5 |
| Call inference single-threaded (`threadpool_limits(1)`) | Default threading adds ≈4 ms on single-window calls (14.9 vs 11.0 ms) | Section 15.5 |
| Windowed models are fitted on bare arrays in means-first order; the Phase 4 model uses interleaved named columns | Historical difference between the two pipelines; handled only inside the wrapper | Section 15.4.8 |
| Stream design: 4.0 s segments, 50 ms equal-power crossfade, boundary at crossfade midpoint, pure regions, folds 9–10 only excluding the 50 tuning files, families all5/triplet/confusion | Ground truth known exactly; no leakage from classifier training (folds 1–8) or from μ tuning | Section 15.6 |
| Report CV and held-out accuracy together | The ≈12-pt gap is the same for every model (fold difficulty); presenting only one number would mislead | Section 13 |
| Proposed git hygiene: ignore `models/classifier.pkl`, `models/label_encoder.pkl`, `models/windowed/*.joblib`, keep `models/final/` (reported applied by the user on November 27, 2026) | `models/windowed/` is 660.95 MB and two ExtraTrees models exceed GitHub's 100 MB file limit | Section 16.4 |
| Stream segments are 4.0 s, with no 3 s fallback (user, Nov 27) | Every class kept ≥ 129 eligible clips; 3 s added only 0–6 clips per class in the P01 count and gives less time after each switch | Section 15.9 |
| Remove the 2.0 s loading cap for streams only; existing loaders unchanged (user, Nov 27) | `run_fxlms` and the window extractor load 2.0 s; 4.0 s segments need the full clip. Loading is otherwise identical and unnormalized | Section 15.9 |
| Exclude every clip sharing a source recording (fsID) with any of the 50 μ-tuning files (user, Nov 27) | Avoids testing on audio closely related to the tuning data; removed a further 85 clips in folds 9–10 | Section 15.9 |
| Do not clip or rescale stream audio, although three clips exceed \|x\| = 1 (accepted Nov 27) | The peaks are in the loaded source clips (not made by the crossfade); keeping the loader output is consistent with the baseline. `CLAUDE.md` rule 4 reworded | Section 15.9 |
| Keep stream `.npz`/`.wav` files out of Git (accepted Nov 27) | Derived from dataset audio, which the repository already excludes; rebuildable from the scripts plus the dataset and checkable against manifest SHA-256 (same environment) | Section 16.4 |
| Two-places workflow: Claude chat as planner/auditor, Claude Code (VS Code) as executor; Antigravity retired | Google AI Pro subscription ended and Antigravity limits dropped | Section 16.2 |
| Tune one global μ (P03) on the same 50 files, method and selection rule as the class table, with protected-file hashes and a reproduction gate (user, Nov 27) | A fair fixed-μ baseline; the hand-picked 0.0059 alone would be a weak comparison | Section 15.10 |
| Keep μ = 0.016242 (fallback branch) rather than trial 61 (more attenuation, slower, 4 diverged files) | The selection rule was fixed before the run | Section 15.10 |
| The classifier hears the reference signal x(n) (user, Nov 27) | The error signal is changed by the controller being tuned; x(n) does not depend on μ, so predictions are shared by all runs | Section 15.11 |
| Fixed 15 ms (240-sample) decision delay, adjustable; 0/15/100 ms comparison as a supporting result (user, Nov 27) | Covers the measured ≈ 11 ms desktop median with margin; embedded speed untested | Section 15.11 |
| Start-up μ = tuned global μ until 1.015 s (user, Nov 27) | All ML-assisted runs and the main baseline start identically until the first decision | Section 15.11 |
| Main baseline = tuned global μ; 0.0059 secondary; no later adjustment (option C, user, Nov 27) | Fair comparison; the Phase 6 target is judged against the main baseline | Section 15.11 |
| Include a true-class run as a diagnostic (user, Nov 27) | Separates classifier errors from limits of the μ table | Section 15.11 |
| Divergence: stop the run and record it, seven rules; reset-based recovery left as future work (user, Nov 28) | Adds nothing to the algorithm; counts reported first; any other error stops the script | Section 15.11 |
| Noise reduction scored per segment; main result = average per-segment difference, periodic minus tuned fixed (user, Nov 28) | A whole-stream value is dominated by loud segments (43 dB range) | Section 15.11 |
| Speed = time to reach a noise-reduction threshold after each boundary; threshold calibrated on separate folds 1–8 streams with the tuned global μ only; early NR as a pre-set backup and supporting result (user, Nov 28) | The old peak-anchored metric is fooled by level changes; a threshold set without the test streams cannot be chosen to favour the method | Section 15.11 |
| Smoothing: μ changes after 3 identical predictions in a row; no low-confidence fallback; unsmoothed run as a supporting result (user, Nov 28) | k = 3 reuses V9's detection-lag rule instead of being tuned on the test streams; no clean data to set a confidence cut-off | Section 15.11 |
| Hop sweep last; 100 ms is the pre-specified main result; 50/200 ms supporting and reported in full if better (user, Nov 28) | Picking the best hop on the test streams would overstate its gain | Section 15.11 |
| Smoothed periodic run needs 3 identical predictions also for its first switch (earliest swap 1.215 s); unsmoothed may swap at 1.015 s; one-shot uses the 1.0 s prediction (user, Nov 28) | Same rule from start-up as everywhere else; no special case | Section 15.12 |
| Add a stability check to the calibration step: tuned global μ, true-class run and each table μ fixed, on calibration streams only (user, Nov 28) | P04 mechanics tests showed a jackhammer μ swapped into an adapted filter diverging within 47–300 ms | Sections 15.12, 15.15 |
| Treat "identical error signals on the common prefix, both diverging at the same sample" as a start-up identity pass (Nov 28) | P07's check demanded 16,240 samples that never existed when both runs diverged at 1501 (false STOP) | Section 15.15 |
| **Main engine: power-normalized FxLMS** (δ = 1.28 × 10⁻⁴), re-tune the μ̃ table and global μ̃ on the same 50 files; plain design kept as a supporting reference (user, Nov 28) | 42/70 plain calibration runs diverged; divergence follows μ × input power; normalization removes the level dependence. Developed on tuning and calibration data only, before any test-stream run | Sections 15.15–15.17 |
| Zero-power rule: skip the update when δ + E = 0 (accepted, Nov 28) | Only reachable with δ = 0; a definition, not a change of the formula | Section 15.16 |
| **Reframe the thesis as an evaluation study, no new experiments ("Option A")** (user, Nov 29) | Normalized class μ̃ values lie within 1.18× of each other, so a per-class table was unlikely to beat one μ̃; the question "is a noise-aware learning rate worth it?" is distinct from what devices and SFANC do | Section 15.18 |
| Speed threshold frozen at 15 dB by the pre-set rule (P10, Nov 29) | All candidates reached at 40/40 calibration boundaries; the rule picks the highest. The 100 ms floor was visible and was not used to change the metric | Section 15.19 |
| P11 run set: normalized tuned_fixed (μ̃_global) is the main baseline; five normalized main runs, four normalized supporting runs, three plain references reported separately (Nov 29, committed b8f71ad before P11) | Follows from the engine revision; disclosed revision of 15.11 decisions 4 and 6.6 | Section 15.19 |
| Run a least-squares paths feasibility check (P10a) before the main run (user, Dec 1) | To learn whether the simulated paths leave any room for noise awareness | Section 15.20 |
| Run P11 on the current paths as pre-registered; realistic or measured paths are future work (user, Dec 1) | Finish the FYDP on the pre-registered design; the supervisor advised refining after the defense if publishing | Section 15.20 |
| Warm-up of 5 untimed classifier calls before timing in P11 (executor, from the dry run) | The first call took 14.4 s (one-time loading cost), which would distort the timing log | Section 15.21 |
| P12: report tables and figures from saved results only, with value gates; cluster-bootstrap CIs over streams (descriptive) | No new experiments; every quoted number traceable to `numbers.json` | Section 15.22 |
| F7 without the current-paths bars (P12a, Dec 2) | Their NR ≈ 280–293 dB is floating-point noise and would invite a wrong reading | Section 15.22 |
| Full V11 rewrite of this document instead of a short addendum (user, Dec 2) | Keep one complete source of truth for the report and the defense | Changelog |

*Add new rows here as further decisions are made in future sessions.*

---

## 15. Implementation Progress Log (Phases 2–4, Phase 3 closure, Phase 4b, classifier freeze, test streams, global μ baseline, pipeline design, pipeline code, engine revision and evaluation)

This section is a chronological record of what was actually built, tested, debugged, and decided — kept so that context is not lost between sessions. Update this section (don't just replace it) as work continues.

### 15.1 Phase 2 — Baseline FxLMS: Debugging History

**Initial implementation** (`baseline_fxlms.py`): primary path filter (P), secondary path filter (S), estimated secondary path (S_hat), standard FxLMS update loop, fixed manual μ = 0.0059, filter_length = 128. Verified working end-to-end on a first UrbanSound8K file, ~13.5 dB full-clip attenuation.

**Bug found and fixed — false 0.0ms convergence time.** The original convergence-time calculation measured "time from signal onset to 10% of a baseline MSE averaged over the following ~1000 samples." Because the moving-average MSE value right at signal onset was still near-zero (window mostly filled with preceding silence), the 10%-of-baseline target was met trivially at the very first active sample — before the filter had done any real adapting. Confirmed visually: the reported convergence line sat *before* the MSE curve even began climbing.

**Fix applied — peak-anchored convergence time.** Redefined convergence time as: find the peak MSE within a window following signal onset, then search strictly *after* that peak for the first point where MSE drops to 10% of the peak value (−10dB settling). This produced a correct, visually-validated result (e.g., 41.6ms post-peak on a siren test file, with the convergence marker now sitting exactly where the MSE curve visibly decays).

**Buffer optimization applied.** Removed a redundant `x_filtered_history` buffer that was just a second delayed copy of raw `x(n)`, identical in content to a slice of the existing `x_history` buffer (`x_history[:len(S_hat)]`). This simplification is only valid when `filter_length >= len(S_hat)`; an explicit `assert` was added to guard against this silently breaking once Phase 3 begins varying `filter_length`.

**Cross-category sanity sweep (`sanity_sweep.py`).** Independently written script that pulls one representative file per target category from the UrbanSound8K metadata CSV and runs the baseline unchanged across all five. Results:

| Category | Full dB | Active dB | Convergence (ms) |
|---|---|---|---|
| air_conditioner | 10.13 | 10.46 | 369.4 |
| engine_idling | 15.86 | 16.22 | 24.1 |
| jackhammer | 4.23 | 4.33 | **Did Not Converge** |
| siren | 7.57 | 7.87 | 413.1 |
| street_music | 8.98 | 9.32 | 189.1 |

**Jackhammer non-convergence investigated and confirmed genuine (not a bug).** Plotting jackhammer's MSE curve showed a peak early (~0.1s) followed by a noisy plateau for the rest of the clip — no clean decay, unlike the other four categories' burst-then-decay pattern. This matches jackhammer's continuous, dense, broadband waveform (visibly different in shape from the burst-and-silence pattern of siren/street_music). Interpreted as direct empirical support for the thesis's Gap Analysis claim ("static μ fails under non-stationary noise") and logged as the intended before/after narrative for Phase 3.

**Phase 2 closed out** on this basis — checkpoint met (Section 10).

### 15.2 Phase 3 — Optuna Tuning: Iteration History

**Iteration 1 — single-file, weighted-scalar objective.** For each category, pulled one representative file (same selection logic as `sanity_sweep.py`), ran 100 Optuna trials (TPE sampler, seed=42) with a scalar loss `loss = -attenuation + 0.01*convergence_time_ms`, μ search range `[1e-5, 0.75]` (log scale). Produced a full artifact set: `optimal_params.json`, `study_stats.json`, `trials_history.csv`, and 15 thesis-ready plots (optimization history, μ-vs-loss slice, μ-vs-attenuation per category).

Results: μ varied meaningfully by category (0.033–0.747), attenuation 19–23 dB, convergence 19–44ms across all categories including jackhammer (which now converged, unlike the fixed-μ baseline). This satisfied Phase 3's Section 10 checkpoint on its face.

**Two issues identified before accepting these results as final:**

1. *Loss function weighting.* With `CONVERGENCE_WEIGHT = 0.01`, the convergence-time term contributed under ~2% of total loss magnitude given the observed value ranges — the optimization was effectively attenuation-only despite the roadmap's stated goal of minimizing convergence time. Decision: since observed convergence times (19–44ms) were already fast relative to the Section 4.4 reclassification cadence (~50–100ms), this was judged acceptable to leave as-is, provided the write-up describes the objective accurately (attenuation-primary, convergence as a lightweight tie-breaker) rather than claiming balanced joint optimization.

2. *Jackhammer's optimal μ (0.7474) sat at 99.65% of the search ceiling (0.75).* This is the classic signature of a boundary-constrained, not interior, optimum. Tested raising the ceiling to 1.0 — optimizer immediately moved to μ=0.9996 (99.96% of the new ceiling), confirming genuine boundary-seeking behavior, not convergence to an interior optimum. Attenuation gain between the two ceilings was small (~1.1dB), suggesting a slow-but-monotonic climb toward instability, not a plateau.

**Stability check (`check_jackhammer.py`).** Tested jackhammer's tuned μ=0.7474 (from the single-file study) against 3 *other, unseen* jackhammer files. **Result: all 3 diverged** (`RuntimeWarning: overflow encountered in square`, `e[n]` exploding to infinity). This confirmed the single-file-tuned μ was fragile — close enough to the classical FxLMS stability boundary that it worked only for the one file Optuna had seen, and blew up on any other jackhammer clip.

**Interpretation:** this is a genuinely useful finding, not just a bug to fix quietly. It demonstrates that per-file-tuned μ does not generalize even *within* a single noise category, motivating a move to multi-file batch tuning per category — and it strengthens the case for Gap #4 (generalization testing), since the generalization problem shows up even before considering cross-category transfer.

**Iteration 2 — multi-file (batch) tuning, still single-objective.** Rewrote `optuna_tuner.py` to evaluate each candidate μ across a batch of K files per category (not just one), averaging the loss (with divergence/failure penalized per-file at a fixed high value) before returning it to Optuna. First pass used a reduced verification config (`N_TRIALS=20`, `K_TRAIN_SAMPLES=5`, `MAX_MU_CEILING=0.50`) to check the approach quickly.

Results showed meaningfully more conservative μ values than the single-file run (e.g., jackhammer: 0.0529 vs. 0.7474 previously), consistent with a μ that now has to survive 5 files instead of 1. However, an inconsistency was found: the search-time average loss (via penalized per-file failures) and the post-hoc "final evaluation" average (via `max(0.0, attenuation)` clipping) used different failure-handling logic, meaning the reported `batch_avg_attenuation_db` for a category could silently mask a diverging file within the batch, rather than surfacing it. Flagged as needing an explicit per-file breakdown before trusting the numbers, and needing a full-scale rerun (`N_TRIALS=100`) rather than the reduced verification config.

**Iteration 3 — multi-file batch tuning, multi-objective (current version).** Rewrote again to:
- Scale up to full production config: `N_TRIALS=100`, `K_TRAIN_SAMPLES=10`, `MAX_MU_CEILING=0.50`
- Use Optuna's true multi-objective mode (`directions=["maximize", "minimize"]` over batch-average attenuation and batch-average convergence time) instead of a hand-weighted scalar
- Select the final μ via an explicit, logged rule: among trials whose batch-average convergence time is ≤ `MAX_ACCEPTABLE_CONVERGENCE_MS` (200ms), pick the one with highest attenuation; if no trial meets that constraint, fall back to the trial with the lowest convergence time. The applied rule is recorded per-category in the output JSON (`selection_criterion` field) for full transparency.
- Generate genuine Pareto-front plots (attenuation vs. convergence, with the selected point and constraint line marked) per category, realizing part of Gap #5 ahead of schedule (Section 7).

**Current results (Iteration 3):**

| Category | Optimal μ | Batch Avg Attenuation (dB) | Batch Avg Convergence (ms) | Selection branch |
|---|---|---|---|---|
| air_conditioner | 0.0340 | 14.06 | 177.0 | met constraint |
| engine_idling | 0.0140 | 13.29 | 190.4 | met constraint |
| jackhammer | 0.0625 | 17.55 | 96.1 | met constraint |
| siren | 0.0275 | 13.06 | 209.3 | **fallback — no trial met the 200ms constraint** |
| street_music | 0.0032 | 7.02 | 298.2 | **fallback — no trial met the 200ms constraint** |

**Positive outcome:** jackhammer's fragility from Iteration 1 appears resolved — the new μ (0.0625) is far more conservative and was selected under the constraint-satisfying branch, not the fallback.

**Open issue carried into Phase 4 (since resolved, see Closure below):** siren and street_music never produced a trial meeting the 200ms convergence constraint across all 100 trials. At the time it was not yet diagnosed whether this reflected (a) a genuine per-category property (these noise types are structurally harder for FxLMS to track quickly even with a well-chosen conservative μ), or (b) an artifact of batch-averaging, where one persistently slow/non-converging file among the 10 per category drags the batch average past the threshold regardless of μ, masking what the other 9 files actually look like. A per-file diagnostic breakdown (individual convergence status/time for each of the 10 training files, at the finally-selected μ) was proposed as the next step but had not been run as of the 1-day-before-Phase-1-evaluation checkpoint.

*(Diagnostic outcome: see "Phase 3 closure" below. The A/B explanation was settled in favor of (b), with a caveat for street_music.)*

**Decision at the 1-day-before-evaluation checkpoint:** proceed to Phase 4 with Phase 3 left in this intermediate state, rather than delay classifier work to fully resolve the siren/street_music question. Justification: the Phase 3 pipeline already demonstrates meaningfully different, more-generalizable μ per category and directly documents (and fixes) a real instability finding (jackhammer), which satisfies the spirit of the Section 10 checkpoint even though final numbers for two categories are not yet fully explained. Phase 4 (classifier training) is independent of the exact μ values in the lookup table, so it does not need Phase 3 fully closed to begin.

**Phase 3 closure (November 2026).**

*Per-file diagnostic (`diagnose_per_file.py`).* Reconstructs the exact K=10 training files per category (`df[df["class"]==category].sample(n=10, random_state=42)`, same as the tuner) and reruns `run_fxlms` at the selected μ. Reproduction check: all five categories matched `optimal_params.json` exactly (diff 0.00e+00). Batch averages are the unweighted mean over 10 files; any non-converged or exception file is scored 1000 ms (and 0 dB).

| Category | μ | Converged | Converged-only median (ms) | Batch avg (ms) | Verdict |
|---|---|---|---|---|---|
| siren | 0.027518 | 10/10 | 146.75 (6/10 files ≤ 200 ms) | 209.31 | Mostly artifact: one outlier file (159742-8-0-14.wav, 785.5 ms) lifts the mean; excluding it gives 145.29 ms. 4/10 files are still individually above 200 ms |
| street_music | 0.003220 | 8/10 | 110.34 (mean 122.73, min 18.81; 6/10 ≤ 200 ms) | 298.18 | Artifact of the 1000 ms penalty (2 non-converged files contribute 200 ms of the mean), but the 2/10 non-convergence is a genuine 20% failure rate to be stated as a number |

Control categories (air_conditioner, engine_idling, jackhammer) reproduced exactly. Decision: no rerun, no change to the metric, selection rule or 200 ms threshold; μ table is final. Suggested thesis sentence (numbers included): per-file analysis at the selected μ showed the fallback selection for siren and street_music reflects the batch-mean metric rather than uniformly slow adaptation, with siren converging on all ten files (median 147 ms, one 786 ms outlier) and street_music having a median of 110 ms among eight converged files, plus two files that did not reach −10 dB settling.

*Refactor of `optuna_tuner.py`.* The post-hoc recomputation after `study.optimize()` was removed. `objective()` now additionally stores in `trial.user_attrs`: per-file raw attenuation, per-file raw convergence (None if not converged), per-file status, and the post-hoc-definition batch averages (`post_hoc_attenuation_db`, `post_hoc_convergence_ms`); `run_optimization()` reads these for the JSON. What `objective()` returns to Optuna is unchanged. Determinism checked (`librosa.load(sr=16000, duration=2.0)`, seeded sampling; the FxLMS simulation runs on the first 2 s of each clip at 16 kHz). Verification: street_music (7.016054 dB / 298.181250 ms) and siren (13.058659 dB / 209.312500 ms) matched exactly between the old recomputation and the new `user_attrs` path; a small-config OLD vs NEW run (5 trials, K=3, jackhammer and siren) produced identical `optimal_params.json`. Caveats: that comparison script re-implements the selection and read logic, so the two edited lines inside the real `run_optimization()` will first run in the next full tuner run; and the reported 34% speedup should not be cited (warmup/caching bias; the recomputation is roughly 1% of production-scale work). Backups: `optuna_tuner_old.py`, `optimal_params_backup.json`.

*Search-time vs post-hoc attenuation.* During search, a non-converged file has its attenuation zeroed; the post-hoc/JSON definition keeps raw attenuation when positive. This is why street_music's selected trial shows ≈6.84 dB in the search/plots but 7.02 dB in the JSON. Convergence is identical under both definitions, so μ selection is unaffected. The plots still use search-time values. See Section 13 for how to handle this in the write-up.

### 15.3 Phase 4 — Classifier Training: Iteration & Ablation History

**Initial implementation (`extract_features.py` v1 + `classifier.py`).** Extracted the planned 80-dim feature vector (40 MFCC means + 40 MFCC stds) per clip via librosa, cached to `features/mfcc_features.csv`. Trained Random Forest (`n_estimators=100`, default depth, seed=42) using a **leak-free fold split**: Folds 1–8 for training (4,004 samples), Folds 9–10 for held-out testing (925 samples) — deliberately not a random row-wise split, since UrbanSound8K slices are cut from shared parent recordings and a random split can leak near-duplicate content between train/test and inflate accuracy artificially.

**Result: 80.22% held-out accuracy — checkpoint passed.** Per-class breakdown revealed the aggregate number was hiding an uneven picture:

| Category | Precision | Recall | F1 |
|---|---|---|---|
| air_conditioner | 0.89 | **0.53** | 0.66 |
| engine_idling | 0.92 | 0.74 | 0.82 |
| jackhammer | 0.68 | 0.96 | 0.79 |
| siren | 0.90 | 0.84 | 0.87 |
| street_music | 0.76 | 0.96 | 0.85 |

air_conditioner recall (0.53) and jackhammer precision (0.68) stood out as the weak points, suggesting some confusion between classes.

**Confusion matrix generated** to diagnose the pattern precisely. Findings: air_conditioner's misclassifications split roughly evenly between jackhammer (22.5%) and street_music (20%), with almost none going to engine_idling — the opposite of the initial guess that air_conditioner/engine_idling (both continuous low-frequency drones) would be each other's main confusion. jackhammer and engine_idling both leak into jackhammer's prediction bucket (which is why jackhammer's precision, not recall, was the weak metric for that class), while siren and street_music were both strong on their own diagonal (84.2%, 96.0%).

**First fix attempt — augmentation + expanded features, bundled together.** `extract_augmented_features.py` was written to: (1) switch to a 240-dim feature vector (MFCC + delta + delta-delta), (2) apply 2× balanced augmentation (pitch shift +1 semitone, time-stretch 1.05× + low-level noise) across all 5 classes on Folds 1–8 only (test folds 9–10 left untouched), and (3) use a more regularized Random Forest (`n_estimators=150, max_depth=15, min_samples_leaf=2`). Re-evaluated via `evaluate_confusion_matrix.py`.

**Result: engine_idling improved (73.6%→79.7%), but air_conditioner did not (53.0%→49.5%, marginally worse)**, and its leak pattern simply redistributed (jackhammer leak 22.5%→18.5%, street_music leak 20%→24%). Since three variables (feature set, augmentation, RF regularization) had been changed simultaneously, it was not possible to attribute the engine_idling gain — or air_conditioner's lack of one — to any single change.

**Controlled ablation study (`isolate_experiments.py`).** Re-extracted 80-dim, 88-dim (80-dim + 8 spectral-texture features: spectral flatness, centroid, rolloff, zero-crossing rate — mean & std each), and 240-dim (delta/delta-delta) feature sets from the **same unaugmented audio**, all using the same leak-free fold split, and tested 4 isolated configurations:

| Experiment | Overall Acc | air_conditioner Recall | engine_idling Recall | jackhammer Recall | siren Recall | street_music Recall |
|---|---|---|---|---|---|---|
| Exp 1: 80-dim baseline | **81.41%** | 54.0% | 76.9% | 96.1% | **86.7%** | 95.5% |
| Exp 2: 88-dim + spectral texture | 78.16% | 51.0% | 69.8% | 96.6% | 78.8% | 96.0% |
| Exp 3: 240-dim deltas | 80.11% | 52.0% | 79.7% | 93.8% | 81.8% | 95.0% |
| Exp 4: 240-dim + constrained RF | 80.76% | 50.5% | 77.5% | 95.5% | 86.1% | 96.5% |

**Conclusion: no configuration improved on the 80-dim baseline.** air_conditioner recall stayed within a narrow 50–54% band across every configuration tested (4 feature/model variants, plus the earlier augmented-training-data variant) — strong evidence this is a genuine acoustic-overlap property of specific clips in the dataset (some air_conditioner recordings are apparently spectrally close enough to jackhammer/street_music content, within whatever 2-second window was sampled, that no derived-feature transformation of the same underlying signal separates them). The 88-dim spectral-texture variant also cost siren accuracy meaningfully (86.7%→78.8%), a tradeoff that would not have been visible without running the isolated comparison.

**Decision: retain the original 80-dim MFCC baseline (`extract_features.py` v1 / `classifier.py`) as the final Phase 4 model.** It is the best- or tied-best performer on every class, the simplest, and the most consistent with the project's stated "lightweight, interpretable, non-neural" framing (Section 13). Augmentation and the expanded feature sets are documented as an investigated-and-ruled-out avenue, not pursued further. See Section 13 for exact write-up framing guidance (state the finding plainly, but proportionately — one or two confident sentences, not a dedicated subsection).

**Phase 4 closed out** on this basis — checkpoint met (Section 10).

### 15.4 Phase 4b — Windowed Classifier: Execution, Results and Corrections (November 14–26, 2026)

**How this was run.** Prompts were written in chat and executed by a coding agent (Antigravity; Gemini 3.8 Flash for most steps, Claude Sonnet 4.6 Thinking for the first extraction + model-comparison run). Every number below was cross-checked against the raw result files (`results/windowed/*.csv`, `*.txt`) or the agent's logs; where an agent narrative disagreed with a raw file, the raw file is used and the discrepancy is recorded in Section 15.7. All new work went into new files (Phase 4 files and `models/classifier.pkl`, `models/label_encoder.pkl`, `features/mfcc_features.csv` were never modified).

#### 15.4.1 Window extraction (`extract_window_features.py`)

- **Recipe (identical to Phase 4's `extract_features.py`):** 16 kHz; each clip's **first 2.0 s** (offset 0; shorter clips are loaded at full length); 40 MFCC; `n_fft=2048`, `hop_length=512` (librosa defaults, not passed explicitly in Phase 4), Hann window, `center=True`; feature = 40 MFCC means followed by 40 MFCC stds (`ddof=0`), float32.
- **Windows are cut from the raw audio slice** (not sliced out of a precomputed MFCC matrix), so the computation matches what a live system would do. Window label = the clip's class. Metadata kept per window: clip file name, class, fold, window start time (s), window RMS.
- **Phase 4 truncation matters:** because every clip is truncated to its first 2.0 s, a clip yields at most (2.0 − C)/0.1 + 1 windows: 16 at C=0.5, 11 at C=1.0, **exactly 1 at C=2.0**. So C=2.0 is the Phase 4 setup (one whole-clip vector) and not a sliding window; it cannot be compared fairly with C=0.5/1.0 (this was a wrong assumption in the original prompt, which presumed clips of up to 4 s). Clips between C and 2.0 s long yield fewer than the maximum number of windows (e.g., engine_idling has 10,890 windows at C=1.0, not 996 × 11).
- **Clips shorter than C were skipped, not padded.** No silence filtering was applied to training/test windows (the low-RMS fraction was only reported).
- **Leak-free split unchanged:** folds 1–8 train, folds 9–10 test. 4,929 clips in the 5 classes in total.

| Context C | Hop | Total windows | Train windows | Test windows (folds 9–10) | Test clips | Clips skipped (shorter than C) | Extraction time |
|---|---|---|---|---|---|---|---|
| 0.5 s | 100 ms | 77,704 | 62,996 (derived) | 14,708 | 925 | 5 (1 jackhammer, 4 siren; shortest clip 0.260 s) | 535 s |
| 1.0 s | 100 ms | 53,138 | 43,054 | 10,084 | 924 | 40 (4 engine_idling, 22 jackhammer, 14 siren) | 406 s |
| 2.0 s | 100 ms | 4,783 | 3,878 | 905 | 905 | **146** (106 jackhammer, 25 siren, 15 engine_idling) | ~300 s (an estimate in the agent report, not measured) |

- **C=2.0 skipped clips by fold:** F1 7, F2 14, F3 13, F4 43, F5 18, F6 1, F7 15, F8 15, F9 4, F10 16 (126 train + 20 test = 146); exactly 146 clips have fewer than 32,000 samples. Verified independently: `features/windowed_C2.0_H100.csv` has 4,783 rows and 4,783 unique clip names; 4,929 − 4,783 = 146 (about 3% of clips, not 11%).
- **Per-class windows at C=1.0:** air_conditioner 11,000; engine_idling 10,890; jackhammer 10,243; siren 10,005; street_music 11,000 (sum 53,138). The class imbalance is mild (jackhammer and siren 7–9% below the largest classes); no class weights were used.
- **Low-RMS windows (RMS < 0.001) at C=1.0:** air_conditioner 0.013%, engine_idling 0.000%, jackhammer 0.000%, siren **2.971%**, street_music 0.062%. The siren figure reflects real silent gaps in the on/off siren waveform, not corrupt clips. (The agent report labelled the 2.97% figure C=0.5 in one place and C=1.0 in the per-class table; the table value is for C=1.0.)
- **Adjacent windows overlap by 90% at C=1.0** (they share 0.9 s of audio). This is why unconstrained trees memorize near-duplicate windows and the Random Forest grows to tens of MB (Section 15.4.6).
- Cached features: `features/windowed_C{0.5,1.0,2.0}_H100.csv` (85 columns: 80 features + `slice_file_name`, `class`, `fold`, `window_start_s`, RMS), stored in **interleaved** column order (see 15.4.8).

#### 15.4.2 Existing clip-level model applied to windows (corrected result)

The saved Phase 4 Random Forest (`models/classifier.pkl`, trained on clip features, folds 1–8) was applied unchanged to the folds 9–10 windows, with features supplied as a named DataFrame in the order the model was trained on (`clf.feature_names_in_`).

| Evaluation | Test instances | Accuracy | air_conditioner | engine_idling | jackhammer | siren | street_music |
|---|---|---|---|---|---|---|---|
| Phase 4 control (`mfcc_features.csv`, clip level) | 925 clips | **80.22%** (742/925) | 0.530 | 0.736 | 0.961 | 0.842 | 0.960 |
| C = 2.0 s windows | 905 windows | **80.11%** (725/905) | 0.530 | 0.740 | 0.958 | 0.847 | 0.960 |
| C = 1.0 s windows | 10,084 windows (924 clips) | **78.00%** | 0.523 | 0.726 | 0.951 | 0.807 | 0.917 |
| C = 0.5 s windows | 14,708 windows (925 clips) | **71.89%** | 0.518 | 0.701 | 0.937 | 0.686 | 0.772 |

- **Transfer gap versus the 80.22% control: −0.1 pts at 2.0 s (no gap), −2.2 pts at 1.0 s, −8.3 pts at 0.5 s.** The standard error of an accuracy on ~925 clips is about 1.3 pts, so the 1.0 s gap is roughly 1.7 standard errors; only the 0.5 s gap is clearly real. Siren (0.686) and street_music (0.772) lose the most at 0.5 s.
- **Retraining on windows recovers part of the loss** (test accuracy, folds 9–10; single seed 42 for RF and HGBC):

| Context | Old clip-level RF | Retrained RF | Retrained HGBC | Gain (RF / HGBC) |
|---|---|---|---|---|
| 2.0 s | 80.11% | 80.99% | 80.55% | +0.9 / +0.4 |
| 1.0 s | 78.00% | 80.03% | 79.60% | +2.0 / +1.6 |
| 0.5 s | 71.89% | 77.13% | 77.89% | +5.2 / +6.0 |

- **Summary for the thesis:** the clip-level model degrades gracefully as the window shortens (80.1 → 78.0 → 71.9) and window-level retraining recovers part of the loss; it is not a rescue from a collapse. At 1.0 s the gain (+1.6 to +2.0 pts) is about one standard error.
- **Retracted first result (see 15.7):** the first agent run (`window_eval_baseline.py`) reported **36.0% / 39.3% / 39.2%** at C = 0.5 / 1.0 / 2.0 (with engine_idling and siren recall ≈ 0) and explained it as the model having "learned whole-clip spectral statistics". That was a **feature-column-order bug**, not a property of the model: both CSVs and the Phase 4 model use the interleaved column order (`mfcc_mean_0, mfcc_std_0, mfcc_mean_1, …`); the baseline script built X in means-first order and passed `.values` (stripping the names), so the trees compared the wrong features and no error was raised. Re-running with `clf.feature_names_in_` gave 80.11% at C=2.0. The original script is kept as `window_eval_baseline_v1.py`; the old output files `baseline_transfer_eval.*` are invalid; the valid table is `results/windowed/baseline_transfer_v2.csv/.txt`.

#### 15.4.3 Feature parity check (`diagnose_feature_parity.py` → `results/windowed/feature_parity.txt`)

- 20 test clips (seed 42) from the 905 clips present in both files (inner join on `slice_file_name`, `fold`, `class` with `window_start_s == 0.0`): `mfcc_features.csv` (Phase 4) vs `windowed_C2.0_H100.csv`: max absolute difference **0.00e+00 (bit-for-bit identical)**; both vs a fresh recomputation by calling the extraction function directly: max 1.17e-05, mean 1.25e-07 (CSV float rounding; means max 1.17e-05, stds max 8.87e-07).
- All settings identical (sr 16000, duration 2.0 s, offset 0, n_mfcc 40, n_fft 2048, hop 512, Hann, center=True, ddof 0, float32). Verdict: **IDENTICAL (within 1e-5).** The windowed extractor is faithful to Phase 4.
- The agent's explanation in that report for the air_conditioner recall difference (0.62 vs 0.53) — "549 skipped clips" — was wrong (Section 15.7).

#### 15.4.4 Model-family comparison (`window_model_comparison.py` → `results/windowed/model_comparison.csv/.txt`)

Models (settings as specified in the prompt; exact code in `window_model_comparison.py`): RandomForest (100 trees, seed 42), ExtraTrees (100 trees, seed 42), SVM-RBF (StandardScaler, C=10, gamma="scale", probability=True), LogisticRegression (StandardScaler), HistGradientBoostingClassifier (scikit-learn defaults, seed 42). Selection protocol: **GroupKFold-8 with groups = fold on folds 1–8** (mean ± std of window-level accuracy), then the test folds 9–10 touched once per model for reporting. Neural models were deliberately excluded (they would blur the distinction from SFANC). Sizes are in MB = bytes/1024² (Windows Explorer convention); the "inference ms" column is the comparison script's own `predict_proba` timing with default model settings and should **not** be used for latency claims (see 15.4.5).

| C (s) | Model | CV mean ± std | Test acc | Size (MB) | Recall: air_conditioner | engine_idling | jackhammer | siren | street_music |
|---|---|---|---|---|---|---|---|---|---|
| 0.5 | RF | 0.650 ± 0.079 | 0.7713 | 88.62 | 0.420 | 0.806 | 0.935 | 0.784 | 0.938 |
| 0.5 | ET | 0.660 ± 0.057 | 0.7740 | 257.53 | 0.442 | 0.789 | 0.944 | 0.766 | 0.950 |
| 0.5 | SVM | 0.618 ± 0.043 | 0.7437 | 7.46 | 0.387 | 0.761 | 0.882 | 0.812 | 0.908 |
| 0.5 | LR | 0.582 ± 0.057 | 0.6257 | 0.006 | 0.371 | 0.461 | 0.764 | 0.733 | 0.822 |
| 0.5 | HGBC | 0.639 ± 0.077 | 0.7789 | 1.89 | 0.450 | 0.809 | 0.921 | 0.805 | 0.935 |
| 1.0 | RF | 0.684 ± 0.082 | 0.8003 | 45.94 | 0.478 | 0.817 | 0.951 | 0.827 | 0.955 |
| 1.0 | ET | 0.667 ± 0.071 | 0.7867 | 125.39 | 0.457 | 0.777 | 0.958 | 0.797 | 0.968 |
| 1.0 | SVM | 0.635 ± 0.043 | 0.7725 | 3.78 | 0.461 | 0.769 | 0.900 | 0.817 | 0.941 |
| 1.0 | LR | 0.586 ± 0.061 | 0.6268 | 0.006 | 0.363 | 0.445 | 0.736 | 0.770 | 0.846 |
| 1.0 | HGBC | 0.658 ± 0.091 | 0.7960 | 1.89 | 0.480 | 0.820 | 0.942 | 0.829 | 0.938 |
| 2.0 | RF | 0.669 ± 0.086 | 0.8099 | 8.64 | 0.620 | 0.707 | 0.916 | 0.854 | 0.970 |
| 2.0 | ET | 0.657 ± 0.071 | 0.7923 | 22.51 | 0.530 | 0.702 | 0.940 | 0.847 | 0.970 |
| 2.0 | SVM | 0.660 ± 0.049 | 0.7912 | 1.07 | 0.555 | 0.751 | 0.874 | 0.860 | 0.940 |
| 2.0 | LR | 0.598 ± 0.062 | 0.6309 | 0.006 | 0.335 | 0.436 | 0.719 | 0.815 | 0.885 |
| 2.0 | HGBC | 0.663 ± 0.092 | 0.8055 | 1.87 | 0.570 | 0.740 | 0.946 | 0.841 | 0.955 |

Observations (all checked against the CSV):
1. **Logistic regression is clearly worse:** test 0.626–0.631 versus 0.74–0.81 for the other families (roughly 12–18 pts behind on test and 4–10 pts on CV, depending on the comparison model).
2. **RF, ExtraTrees, SVM and HGBC are within noise of each other.** At C=1.0: CV 0.635–0.684, test 0.773–0.800. No family beats RF by more than 2 CV points at any C, so the "keep RF unless beaten by more than 2 points" rule set in the prompt was not triggered — but the later seed-variance results (15.4.7) show this rule was smaller than the noise anyway.
3. **CV is about 12 points below test for every model** (e.g., RF C=1.0: CV 0.684 vs test 0.800). Folds 9–10 are an easier split than the average fold; the fold-to-fold spread (std ≈ 0.04–0.09) is the largest uncertainty in the classifier results. C=2.0 CV estimates are especially noisy (only ≈485 training windows per fold; std up to ±0.092).
4. **Best context length is not clearly separable:** RF CV 0.650 / 0.684 / 0.669 and HGBC CV 0.639 / 0.658 / 0.663 at C = 0.5 / 1.0 / 2.0. C=0.5 is about 1.8 pts (CV) and 1.7 pts (test) below C=1.0 for HGBC; C=1.0 vs C=2.0 differ by 0.5 pt (noise). HGBC's best CV is at C=2.0, not C=1.0 (an agent summary mislabelled it).
5. **air_conditioner is the weak class in every family** (recall 0.46–0.48 at C=1.0 for RF, ET, SVM, HGBC; 0.36 for LR), consistent with the Phase 4 finding (Section 15.3). Every other class is 0.77–0.97 for these four families at C=1.0. At C=2.0 the RF reached 0.62 on air_conditioner; seed variance shows this is within normal seed noise (15.4.7).
6. **Model size follows the number of training windows**, not need: RF 8.64 MB (C=2.0) → 45.94 MB (C=1.0) → 88.62 MB (C=0.5); ExtraTrees 22.51 → 125.39 → 257.53 MB; HGBC stays ≈1.9 MB at every C.
7. **Clip-level vote analysis (RF, C=1.0, test clips):** majority vote over each clip's windows gives **80.63%** (745/924 clips), versus 80.22% for the Phase 4 clip-level model; averaging predict_proba over 3 or 5 windows and then voting per clip gives 80.52% (744/924). These are clip-level numbers; the causal window-level smoothing result is in 15.4.5.

#### 15.4.5 Controlled metrics at C=1.0 for RF and HGBC (`window_extra_metrics.py` → `results/windowed/extra_metrics_C1.0.csv/.txt`)

Test folds 9–10, 10,084 windows. Overall accuracy: RF 80.03% (8,070/10,084), HGBC 79.60% (8,027/10,084).

| Class | Support | RF precision | RF recall | RF F1 | HGBC precision | HGBC recall | HGBC F1 |
|---|---|---|---|---|---|---|---|
| air_conditioner | 2,200 | 0.8773 | 0.4777 | 0.6186 | 0.8427 | 0.4795 | 0.6112 |
| engine_idling | 1,997 | 0.9411 | 0.8167 | 0.8745 | 0.8680 | 0.8202 | 0.8435 |
| jackhammer | 1,908 | 0.7148 | 0.9513 | 0.8163 | 0.7368 | 0.9418 | 0.8268 |
| siren | 1,779 | 0.9322 | 0.8269 | 0.8764 | 0.9282 | 0.8286 | 0.8756 |
| street_music | 2,200 | 0.6924 | 0.9555 | 0.8029 | 0.7070 | 0.9377 | 0.8062 |

**Row-normalized confusion matrices (%, rows = true class, columns = predicted, order: air_conditioner, engine_idling, jackhammer, siren, street_music):**

| RF true \ predicted | air_cond | engine | jackham | siren | street |
|---|---|---|---|---|---|
| air_conditioner | 47.77 | 1.77 | 26.00 | 0.55 | 23.91 |
| engine_idling | 5.91 | 81.67 | 6.11 | 0.35 | 5.96 |
| jackhammer | 0.31 | 2.25 | 95.13 | 1.21 | 1.10 |
| siren | 1.01 | 0.73 | 0.51 | 82.69 | 15.06 |
| street_music | 0.23 | 0.32 | 0.95 | 2.95 | 95.55 |

| HGBC true \ predicted | air_cond | engine | jackham | siren | street |
|---|---|---|---|---|---|
| air_conditioner | 47.95 | 7.86 | 23.64 | 0.45 | 20.09 |
| engine_idling | 5.36 | 82.02 | 4.71 | 0.05 | 7.86 |
| jackhammer | 0.68 | 2.78 | 94.18 | 1.00 | 1.36 |
| siren | 3.71 | 0.45 | 0.06 | 82.86 | 12.93 |
| street_music | 0.50 | 0.68 | 1.23 | 3.82 | 93.77 |

- **The costly confusions are predictable:** air_conditioner is mislabelled as jackhammer (≈24–26%) or street_music (≈20–24%); siren as street_music (≈13–15%). The μ values of these pairs differ a lot (siren ≈ 8.5× street_music; air_conditioner ≈ 10.6× street_music; jackhammer ≈ 1.84× air_conditioner), so these are the first pairs to test in the Plot 4 misclassification-cost analysis. Whether the cost is large is an empirical question for Phase 6.

**Causal smoothing at window level** (smoothed probability at window t = mean of `predict_proba` over windows max(0, t−k+1)…t, evaluated per window within each clip in temporal order; "last window" = the final window of each of the 924 test clips, a proxy for "after the context has filled"):

| Smoothing | RF all windows | RF last window | HGBC all windows | HGBC last window |
|---|---|---|---|---|
| none (k=1) | 80.03% | 80.95% | 79.60% | 79.76% |
| k = 3 | 80.37% | 80.52% | 79.69% | 79.44% |
| k = 5 | 80.49% | 80.52% | 79.90% | 79.87% |
| k = 10 | 80.60% | 81.28% | 80.11% | 80.74% |

- Smoothing adds only **+0.3 to +0.6 pts (RF) and +0.1 to +0.5 pts (HGBC)**. The errors are persistent, clip-level errors (air_conditioner clips are mislabelled across nearly all of their windows), so averaging neighbouring windows cannot fix them. The identical 80.52% for k=3 and k=5 (clip-level and last-window) was reproduced in a separate run and is not a bug.
- **Smoothing's cost is invisible on single-environment clips.** There is no switching boundary in these clips, so the lag cost of smoothing (k windows add (k−1) × hop of delay: k=3 at a 100 ms hop adds 200 ms) shows up only on the non-stationary streams. Do not decide on smoothing before Phase 5.

**Timing (desktop CPU, 1.0 s window, shape (1, 80), median of ≥200 repetitions):**

| Step | Time | Share of 100 ms hop (cumulative) |
|---|---|---|
| Feature extraction (same function as `extract_window_features.py`) | 5.302 ms | 5.3% |
| RF `predict_proba`, `n_jobs=1` | 8.527 ms | total 13.829 ms (13.8%) |
| RF `predict_proba`, default `n_jobs=-1` | 26.983 ms | total 32.285 ms (32.3%) |
| HGBC `predict_proba` | 9.422 ms | total 14.724 ms (14.7%) |

- The earlier 26–27 ms RF figures (and the claim that HGBC is "faster than RF") were a **threading/process-pool artifact of the saved model's default `n_jobs=-1` on single-row queries**: with `n_jobs=1` RF takes 8.5 ms, the same as HGBC. "HGBC is faster" is withdrawn. These are desktop numbers, not embedded measurements.
- **Model sizes (Explorer convention, bytes/1024):** `RF_C1.0_H100.joblib` 48,176,081 bytes = 47,046.95 KB = 45.94 MB (48.18 MB decimal); `HGBC_C1.0_H100.joblib` 1,979,720 bytes = 1,933.32 KB = 1.89 MB (1.98 MB decimal); ratio 24.3×. (The "47 MB" used in some earlier messages came from KB/1000.)

#### 15.4.6 Size-constrained and small Random Forests (C=1.0)

**Constrained forests, 100 trees each** (`window_rf_constrained.py` → `results/windowed/rf_constrained.csv/.txt`; GroupKFold-8 CV on folds 1–8; test once; latency = median of 200 single-window calls, `n_jobs=1`):

| Model | CV mean ± std | Test acc | Size (MB) | Latency (ms, n_jobs=1) | Recall: air_conditioner | engine_idling | jackhammer | siren | street_music |
|---|---|---|---|---|---|---|---|---|---|
| RF_unconstrained | 0.6843 ± 0.0822 | 0.8003 | 45.94 | 8.90 | 0.478 | 0.817 | 0.951 | 0.827 | 0.956 |
| RFc_12_5 | 0.6668 ± 0.0850 | 0.7828 | 14.60 | 8.20 | 0.529 | 0.715 | 0.950 | 0.787 | 0.949 |
| RFc_20_5 | 0.6658 ± 0.0903 | 0.7930 | 27.98 | 8.06 | 0.470 | 0.791 | 0.950 | 0.821 | 0.959 |
| RFc_20_10 | 0.6826 ± 0.0950 | 0.7859 | 20.01 | 8.51 | 0.417 | 0.826 | 0.948 | 0.818 | 0.951 |
| RFc_12_20 | 0.6658 ± 0.0938 | 0.7742 | 8.84 | 9.52 | 0.525 | 0.688 | 0.948 | 0.776 | 0.949 |
| RFc_20_5_ms0.3 | 0.6713 ± 0.0854 | 0.7928 | 15.04 | 10.34 | 0.498 | 0.787 | 0.952 | 0.795 | 0.953 |
| HGBC_C1.0 (comparison) | 0.6577 ± 0.0909 | 0.7960 | 1.89 | 9.42 | 0.479 | 0.820 | 0.942 | 0.829 | 0.938 |

**Few-tree forests** (`window_rf_small.py` → `results/windowed/rf_small.csv/.txt`; 12-config grid n_estimators ∈ {10, 20, 30, 50} × (max_depth, min_samples_leaf) ∈ {(12,10), (16,5), (20,10)}, plus three reference rows; models saved only if < 3 MB):

| Model | CV mean ± std | Test acc | Size (MB) | Latency (ms) | Recall: air_conditioner | engine_idling | jackhammer | siren | street_music | Saved (<3 MB) |
|---|---|---|---|---|---|---|---|---|---|---|
| RF_n10_d12_l10 | 0.6182 ± 0.080 | 0.7516 | 1.13 | 1.278 | .470 | .690 | .923 | .763 | .931 | yes |
| RF_n10_d16_l5 | 0.6302 ± 0.064 | 0.7508 | 2.39 | 1.056 | .455 | .712 | .891 | .790 | .929 | yes |
| RF_n10_d20_l10 | 0.6295 ± 0.074 | 0.7523 | 2.02 | 1.177 | .481 | .716 | .913 | .757 | .915 | yes |
| RF_n20_d12_l10 | 0.6396 ± 0.085 | 0.7551 | 2.34 | 2.244 | .498 | .649 | .925 | .772 | .947 | yes |
| RF_n20_d16_l5 | 0.6470 ± 0.069 | 0.7813 | 4.78 | 1.795 | .490 | .763 | .918 | .807 | .951 | no |
| RF_n20_d20_l10 | 0.6656 ± 0.077 | 0.7587 | 4.05 | 1.767 | .404 | .783 | .937 | .764 | .934 | no |
| RF_n30_d12_l10 | 0.6499 ± 0.092 | 0.7586 | 3.51 | 2.599 | .491 | .652 | .936 | .784 | .949 | no |
| RF_n30_d16_l5 | 0.6633 ± 0.078 | 0.7887 | 7.16 | 2.455 | .496 | .771 | .941 | .813 | .946 | no |
| RF_n30_d20_l10 | 0.6638 ± 0.090 | 0.7612 | 6.01 | 2.741 | .410 | .756 | .948 | .783 | .938 | no |
| RF_n50_d12_l10 | 0.6603 ± 0.091 | 0.7691 | 5.86 | 5.299 | .516 | .674 | .937 | .782 | .953 | no |
| RF_n50_d16_l5 | 0.6742 ± 0.077 | 0.8035 | 11.94 | 4.912 | .526 | .798 | .951 | .815 | .948 | no |
| RF_n50_d20_l10 | 0.6712 ± 0.091 | 0.7788 | 9.98 | 3.867 | .417 | .806 | .953 | .800 | .947 | no |
| RF_unconstrained (ref) | 0.6843 ± 0.082 | 0.8003 | 45.94 | 8.904 | .478 | .817 | .951 | .827 | .956 | yes |
| RFc_20_10 (ref) | 0.6826 ± 0.095 | 0.7859 | 20.01 | 8.513 | .417 | .826 | .948 | .818 | .951 | yes |
| HGBC_C1.0 (ref) | 0.6577 ± 0.091 | 0.7960 | 1.89 | 9.422 | .480 | .820 | .942 | .829 | .938 | yes |

Findings:
- **Small RFs pay in accuracy, and the gap is real.** The best RF under 3 MB, `RF_n20_d12_l10` (2.34 MB), has CV 0.6396 and test 0.7551: −4.47 pts CV and −4.52 pts test versus the unconstrained RF — far outside the ±0.3–0.7 pt seed noise at C=1.0. All four forests under 3 MB lose about 4.5–5 pts of test accuracy versus the unconstrained RF.
- **A usable RF needs about 12 MB:** `RF_n50_d16_l5` (11.94 MB) reaches CV 0.6742 and test 0.8035, matching the 45.94 MB forest at roughly a quarter of the size. Leaf size 5 beat leaf size 10 at every depth compared (the leaf limit matters more than depth).
- **Size scales with tree count** (≈0.24 MB per tree at depth 16: 2.39 / 4.78 / 7.16 / 11.94 MB for 10 / 20 / 30 / 50 trees). **Latency also tracks tree count** (≈0.1 ms per tree: 1.1–1.3 ms for 10 trees, 8–10 ms for 100 trees), not tree size or depth; an earlier remark that latency "doesn't track size" was imprecise.
- **HGBC (1.89 MB, CV 0.6577, test 0.7960) matches the 11.94 MB forest on test accuracy at about one-sixth of the size.** It is not the smallest model: `RF_n10_d12_l10` is 1.13 MB (but 4.4 pts lower than HGBC on test), which contradicts an agent claim that HGBC is smaller than every small RF.
- **Depth-12 trees raised air_conditioner recall to ≈53% but cut engine_idling recall by 10–13 pts** (RFc_12_5: 0.715 vs 0.817; RFc_12_20: 0.688); the proposed mechanism ("regularizing against broadband noise splits") is unproven. The agent's claim that (20,10) configurations consistently have low air_conditioner recall (0.40–0.42) holds only for ≥20 trees (the 10-tree variant scores 0.481).
- **Selection-rule flaw (mine):** the Prompt 4 rule required both CV and test accuracy within 1 pt of the unconstrained RF, which contradicts "select nothing using the test folds". With CV alone, `RFc_20_10` (CV 0.6826, 20.01 MB) would qualify; no model qualified under the written rule (thresholds CV ≥ 0.6743 and test ≥ 0.7903). Because CV spreads are ±0.085–0.095 and the test standard error is ≈1.3 pts, every model (constrained RF or HGBC) sits inside one band (CV 0.658–0.684, test 0.774–0.800) and a 0.3-pt miss against a threshold means nothing. Test accuracy is a sanity check, not a selection criterion.
- Saved models: `RFc_{12_5, 20_5, 20_10, 12_20, 20_5_ms0.3}_C1.0_H100.joblib` (8.84–27.98 MB) and `RFsmall_{n10_d12_l10, n10_d16_l5, n10_d20_l10, n20_d12_l10}.joblib` (1.13–2.39 MB). None is used downstream. The agent killed the constrained-RF task mid-run once; the CSV (7 rows) and TXT were nonetheless complete (verified).

#### 15.4.7 Seed variance (`window_seed_variance.py` → `results/windowed/seed_variance.csv/.txt`)

Triggered by an unexplained discrepancy: the Phase 4 Random Forest recipe retrained on the 3,878 Phase 4 training clips present in the C=2.0 file scored **84.20%** on the 905 common test clips, while `RF_C2.0_H100` (same clips, bit-identical features) scored **80.99%**.

**C=2.0 common clips** (`mfcc_features.csv`, 3,878 train / 905 test; row order identical to the windowed file): RF, 100 trees, seeds 0–4 and 42, once in interleaved column order (as `classifier.py`) and once in means-first order (as `window_model_comparison.py`):

| Column order | s=0 | s=1 | s=2 | s=3 | s=4 | s=42 | Mean ± std (ddof=1) | air_conditioner recall mean ± std |
|---|---|---|---|---|---|---|---|---|
| interleaved | 0.8088 | 0.8044 | 0.8155 | 0.8177 | 0.8199 | 0.8420 | 0.8180 ± 0.0131 | 0.590 ± 0.046 (per seed 0.630, 0.565, 0.585, 0.590, 0.520, 0.650) |
| means-first | 0.8066 | 0.8188 | 0.8177 | 0.8033 | 0.8387 | 0.8099 | 0.8158 ± 0.0127 | 0.609 ± 0.023 (per seed 0.570, 0.600, 0.625, 0.605, 0.635, 0.620) |

**C=1.0 windows** (`windowed_C1.0_H100.csv`; 43,054 train / 10,084 test; means-first; seeds 0–4):

| Model | Per-seed test accuracy | Mean ± std (ddof=1) | Range |
|---|---|---|---|
| RF (unconstrained) | 0.7897, 0.8043, 0.7869, 0.7956, 0.7911 | **0.7935 ± 0.0068** (ddof=0: 0.0061) | 0.7869–0.8043 (1.74 pts) |
| HGBC | 0.7973, 0.8033, 0.7973, 0.7936, 0.7978 | **0.7979 ± 0.0034** (ddof=0: 0.0031) | 0.7936–0.8033 (0.97 pts) |

- **Hyperparameters are identical** between `classifier.pkl` and `RF_C2.0_H100.joblib` (`get_params()` differences: none; `n_estimators=100`, `max_depth=None`, `class_weight=None`, `max_features='sqrt'`, `min_samples_split=2`, `min_samples_leaf=1`, `bootstrap=True`, `random_state=42`, `n_jobs=-1`). One real difference: `classifier.py` fits on a DataFrame, `window_model_comparison.py` on a bare `.values` array.
- **Conclusion:** the 84.20% vs 80.99% gap is seed noise (the two sit at opposite ends of the seed range; the six-seed means, 81.80% vs 81.58%, agree). Column order has no systematic effect on accuracy when it is *consistent* between training and use — permuting columns just changes which features each tree samples, like a re-seed. Seed std is ≈1.3 pts (range 3.5–3.8 pts) at C=2.0, 0.68 pt for RF and 0.34 pt for HGBC at C=1.0.
- **RF vs HGBC at C=1.0 is a tie:** 5-seed means 79.35% vs 79.79% (0.44 pt apart, about 1.3 standard errors of the difference between the two 5-seed means). RF's seed-42 lead (80.03% vs 79.60%) was single-seed noise. "HGBC outperforms RF" overstates it.
- **Corrections:** (i) the 84.20% retrain was the best of six seeds — do not cite it as a "+4 point" improvement; (ii) the explanation that removing the 106 short jackhammer clips raised air_conditioner recall (to 0.65) is unsupported: across seeds air_conditioner recall is 0.59 ± 0.046 (interleaved) / 0.61 ± 0.023 (means-first), the Phase 4 value (0.53) lies inside that spread, and the interleaved runs include a 0.52; (iii) the 1- and 2-point decision rules used earlier are smaller than the noise they were meant to separate; only the most heavily constrained RF (12 deep, leaf 20: test 0.7742) is clearly lower than RF's own seed minimum (0.7869) at C=1.0.
- **Consequence for reporting:** report mean ± std over several seeds for the final classifier, and say that the Phase 4 headline (80.22%) is a single-seed number whose seed noise alone is about ±1.3 pts.

#### 15.4.8 Feature column order — the hazard and its audit

- **Two incompatible orders exist in the project.** The Phase 4 model `models/classifier.pkl` (joblib file despite the `.pkl` extension; both extensions load with `joblib.load`) stores `feature_names_in_` and expects the **interleaved** order `mfcc_mean_0, mfcc_std_0, mfcc_mean_1, mfcc_std_1, …` — the same order as every features CSV. All 15 family×context models in `models/windowed/` (and the later RFc/RFsmall models) were fitted by `window_model_comparison.py` on bare arrays (`train_df[FEAT_COLS].values`) in **means-first** order (`mfcc_mean_0 … mfcc_mean_39`, then `mfcc_std_0 … mfcc_std_39`) and have `n_features_in_ = 80` but **no** `feature_names_in_`, so they cannot detect a wrong order. The feature function in `extract_window_features.py` also returns means-first.
- **A wrong order raises no error and silently destroys accuracy:** old model at C=2.0 0.3923 (first baseline run) vs 0.8011 (correct order); `RF_C2.0` on folds 9–10: **0.8099** in means-first order (matches the comparison CSV, 0.809945) vs **0.3591** in interleaved order; the frozen HGBC: 0.7960 vs **0.2399** (15.5).
- **Audit artifacts:** `results/windowed/feature_order_audit.txt`; `models/windowed/feature_columns.json` (keys `old_clip_model` — interleaved, pass as a named pandas DataFrame — and `windowed_models` — means-first, pass as a NumPy array; 80 columns each); `check_feature_columns.py` (user-run check: "old model order == windowed CSV file order: True; == means-first: False; RF_C2.0 means-first 0.8099, interleaved 0.3591"; it also rewrote `feature_columns.json` with identical content).
- **Rule for Phase 5:** never hand-assemble the feature vector. Use `FrozenClassifier` (Section 15.5), which builds the vector in one place in the order recorded in `classifier_config.json` and checks it against `feature_columns.json`.

#### 15.4.9 Decision (user, November 26, 2026)

**Final live classifier: HGBC at C = 1.0 s context, H = 100 ms hop.** The Phase 4 clip-level Random Forest stays as the clip-level baseline. Basis:

| Option | Size | Test acc (seed 42) | Note |
|---|---|---|---|
| **HGBC, C=1.0** | **1.89 MB** | 0.796 (5-seed 0.7979 ± 0.0034); CV 0.6577 ± 0.0909 | Smallest with full-forest accuracy; less interpretable than RF |
| RF n=50, depth 16, leaf 5 | 11.94 MB | 0.8035; CV 0.6742 | Keeps the RF framing; not lightweight |
| RF unconstrained | 45.94 MB | 0.8003 (5-seed 0.7935 ± 0.0068); CV 0.6843 | Tied with HGBC within noise |
| RF under 3 MB (best: n20, d12, leaf 10) | 1.13–2.39 MB | 0.751–0.755 | About 4.5–5 pts worse |

- **Why C=1.0 s:** the shortest tested context without a visible accuracy loss (HGBC CV 0.639 / 0.658 / 0.663 at 0.5 / 1.0 / 2.0 s; 1.0 vs 2.0 is within noise; 0.5 s is ≈1.7–1.8 pts lower); it needs half the buffered audio of 2.0 s, and C=2.0 is not a true sliding window. Not tested: 0.75 s, 1.5 s.
- **Why H = 100 ms:** a default carried forward from the proposal; **no experiment varied the hop for classification**. At 100 ms, feature extraction plus inference costs ≈11–15% of the hop. The 50/100/200 ms sweep stays a Phase 5 experiment.
- **Suggested thesis sentence:** a Random Forest needed roughly 12 MB to match the accuracy that a gradient-boosted tree model reached at 1.9 MB (RF and HGBC are tied on accuracy; the argument is about size and the lightweight framing, not about HGBC being more accurate).

### 15.5 Classifier Freeze (`models/final/`) and Runtime Wrapper (November 26, 2026)

**Purpose:** pin the chosen classifier (HGBC, C=1.0 s, H=100 ms) into one documented artifact plus a small runtime wrapper, so the Phase 5 pipeline cannot mix up feature order, class order or window length (the feature-order bug of 15.4.2/15.4.8 is exactly this failure). Nothing was retrained.

**Files created** (existence confirmed by the agent's listing and by the user's checks; no existing file was modified):

| File | Size | Notes |
|---|---|---|
| `models/final/hgbc_C1.0_H100.joblib` | 1,979,720 B (1.89 MB) | SHA-256 `7a0742f6c8392ae58ff7198026795258aad967cd0ad0a5fa637936c69e6f057a`; the user's `Get-FileHash` shows the same hash for this copy, for the value in the config, and for the original `models/windowed/HGBC_C1.0_H100.joblib` (byte-identical copy) |
| `models/final/classifier_config.json` | 2,770 B | full contents below |
| `classifier_runtime.py` (project root) | 7,574 B | class `FrozenClassifier` |
| `test_classifier_runtime.py` (project root) | 10,025 B | five tests + latency |

**The model:** `HistGradientBoostingClassifier(random_state=42, max_iter=100, max_leaf_nodes=31, learning_rate=0.1, min_samples_leaf=20, l2_regularization=0.0, early_stopping='auto')`; `n_features_in_ = 80`; no `feature_names_in_` (fitted on a bare array). `classes_ = [0, 1, 2, 3, 4]` (int64), produced by `LabelEncoder` (alphabetical) in `window_model_comparison.py` (lines 147–149): **0 = air_conditioner, 1 = engine_idling, 2 = jackhammer, 3 = siren, 4 = street_music** — exactly the five keys of `results/optuna/optimal_params.json`.

**`classifier_config.json` (as printed by the user):** `model_file` `hgbc_C1.0_H100.joblib`; `model_sha256` (above); `model_type` HistGradientBoostingClassifier; `model_size_bytes` 1979720; `context_s` 1.0; `hop_ms` 100; `sample_rate` 16000; `window_samples` 16000; `mfcc_settings` {n_mfcc 40, n_fft 2048, hop_length 512, center true, window "hann"}; `feature_columns` = the 80 means-first names (`mfcc_mean_0 … mfcc_mean_39`, `mfcc_std_0 … mfcc_std_39`); `class_order` [air_conditioner, engine_idling, jackhammer, siren, street_music]; `class_label_mapping` {"0": air_conditioner, …, "4": street_music}; `training_folds` [1–8]; `training_window_count` 43,054; `random_state` 42; `reported_metrics` {`cv_folds` 8, `cv_accuracy` "0.6577 +/- 0.0909" (mean 0.657691, std 0.090893), `test_folds` [9, 10], `test_accuracy_seed_42` 0.796013, `test_accuracy_5seed` "0.7979 +/- 0.0034"}; `mu_lookup_table` `results/optuna/optimal_params.json`.

**`FrozenClassifier` (in `classifier_runtime.py`):**
- Loads everything from `models/final/classifier_config.json`.
- `predict_proba(window)` takes a **1-D float array of exactly 16,000 samples (1.0 s at 16 kHz)** and returns a dict `{class_name: probability}` plus the argmax class. It **imports and calls the same feature function** as `extract_window_features.py` (`compute_window_feature`; code not copied), builds the 80-vector in the config's column order, and raises `ValueError` on wrong length, 2-D input, NaN, or integer (int16) input.
- Load-time guards: the config's feature-column list must equal `feature_columns.json["windowed_models"]`; class names must equal the μ-table keys; the config's `n_mfcc`, `n_fft` and `hop_length` must equal the extractor module's globals (`N_MFCC`, `N_FFT`, `HOP_LEN`; lines 92–94 of `classifier_runtime.py`).
- `mu_for(class_name)` returns the μ from `optimal_params.json`.

**Test results (`test_classifier_runtime.py`, all PASS):**
- (a) 50 random test-fold windows (seed 42) re-cut from raw audio and passed through `FrozenClassifier` vs the model on the cached feature row: **max |Δp| = 0.000e+00 (< 1e-4); argmax match 50/50**.
- (b) Wrong (interleaved) order: rejected at load (config list vs `feature_columns.json`); fed to the raw model it drops test accuracy **0.7960 → 0.2399** (mean |Δp| = 0.2762). The 0.7960 for the correct order also independently confirms that the copied model is the selected one and that means-first is its true order.
- (c) Invalid inputs (length 8,000, length 32,000, 2-D, NaN, int16) all raise `ValueError`. (d) Same input twice → identical class and probabilities. (e) `mu_for` returns air_conditioner 0.034026, engine_idling 0.014036, jackhammer 0.062454, siren 0.027518, street_music 0.003220, matching `optimal_params.json`.
- **Latency, median of 200 full `predict_proba` calls (feature extraction + inference, 1.0 s window, desktop CPU):** default settings **14.937 ms (14.94% of the 100 ms hop)**; with `threadpoolctl.threadpool_limits(1)` **10.992 ms (10.99%)**. Consistent with 5.3 ms features + 9.4 ms inference measured earlier. **Use `threadpool_limits(1)` around classifier calls in the pipeline** (≈4 ms free saving; the default multi-threading is slower on single-row inference).

**Caveats and unverified points (carry forward):**
1. `compute_window_feature` reads module-level globals (`SR`, `N_MFCC`, `N_FFT`, `HOP_LEN`), so config and extractor can drift; only `n_mfcc`, `n_fft`, `hop_length` are compared. A comparison of `sample_rate` was not visible in the evidence, and `center`/`window` are librosa defaults that are not asserted. **Update (v9):** the current `classifier_runtime.py` does compare the config's `sample_rate` with the extractor's `SR` at load time (read directly during the P01 audit), so the `sample_rate` gap is closed; `center`/`window` are still not asserted.
2. The code of parity test (a) has not been inspected. An exact 0.0 difference is plausible (earlier parity was bit-identical) and test (b) independently reproduces the recorded 0.7960, but it should be confirmed that (a) recomputes features from raw audio rather than reusing cached rows on both sides.
3. The "rejected at load" outcome of test (b) is only a config-consistency check; the model itself cannot detect a wrong order. The real protection is that one code path builds the vector.
4. The config does not yet record library versions (joblib files depend on the scikit-learn version). Adding an `environment` key (python, numpy, scikit-learn, librosa, joblib, threadpoolctl) is step 6 of the stream-builder prompt (not yet run). **Resolved (P02):** the `environment` key was added (versions in Section 8); the executor reported all runtime tests (a)–(e) passing, an 11.261 ms median (200 repetitions, one thread) and an unchanged model SHA-256. Running `test_classifier_runtime.py` writes and then removes a temporary config inside `models/final/`.
5. `float32` vs `float64` input has not been compared; `int16` is rejected by design, so the pipeline must pass float audio in [−1, 1].
6. `.gitignore` handling and the model inventory are in Section 16.4.

### 15.6 Non-Stationary Test Streams — Original Specification (November 26, 2026; executed on November 27 with changes — see 15.9)

**v9 note:** the text below is the original specification, kept as history. Where it differs from Section 15.9, **15.9 is what was built**. Main differences: the "stop if the baseline truncates below 4.0 s" condition (the baseline does load only 2.0 s; the user approved uncapped loading for streams only); no 3 s fallback; silence filter applied to the first 4.0 s only; tuning-file overlap with folds 9–10 is 7, not 0; same-fsID exclusion added; clip selection round-robin across recordings with no clip reused; the alternative-scaling diagnostic was dropped (scaling is identical); the "first 2 s / after 2 s" split became three groups (0–2 s, 2–4 s, straddling); an "already predicted before the boundary" control was added.

**Why:** a single UrbanSound8K clip contains one environment, so periodic reclassification has nothing to track in it. Concatenated streams with known ground-truth boundaries drive Plot 5 (μ over time), the switching-transient analysis and the misclassification-cost analysis. The builder only builds and validates the streams; `pipeline.py` comes after. The prompt was delivered to the agent but intentionally held while this document was updated.

**Step 1 — inspect before building (report, decide nothing):** (a) how `baseline_fxlms.py`/`optuna_tuner.py` load a noise file (sample rate, mono, maximum duration/truncation, normalization — peak/RMS/none — and dtype at the FxLMS input); (b) how `extract_window_features.py` loads audio for the classifier, and confirm from the code that windowed features used only the first 2.0 s; (c) whether (a) and (b) apply the same level scaling — report if they differ; (d) where audio/metadata live and which folds the 50 μ-tuning files (`study_stats.json`, `train_files`) come from. **Stop condition:** if the baseline truncates clips to less than T_SEG = 4.0 s, stop and report.

**Step 2 — candidate clips:** classes air_conditioner, engine_idling, jackhammer, siren, street_music; **folds 9 and 10 only** (never used to train the classifier); **exclude any of the 50 μ-tuning files** (print overlap; expected 0); load audio exactly as the ANC baseline does; keep clips with loaded duration ≥ T_SEG (4.0 s) and ≤ 10% of 100 ms frames with RMS < 1e-3 on the [−1, 1] scale (not mostly silence — note this is a deliberate selection of "dense" clips and should be stated in the methodology). Print per class: clips in folds 9–10, eligible, excluded by length / silence / tuning-file overlap. If any class has fewer than 6 eligible clips, set T_SEG = 3.0 s and recount; if still < 6, stop.

**Step 3 — construction (`build_streams.py`, deterministic, `numpy.random.default_rng(42)`):**
- **Crossfade:** equal-power (cos/sin) overlap-add, XF = 800 samples (50 ms); the last XF samples of segment i overlap the first XF samples of segment i+1; stream length = n_seg × T_SEG × sr − (n_seg − 1) × XF.
- **Ground truth:** boundary i = midpoint of the i-th crossfade (sample index and seconds). Per segment: class, source file, fold, source sample range (0 to T_SEG × sr), stream start/end sample, and its **pure region** (segment start + XF to segment end − XF; first segment starts at 0, last ends at the stream end).
- **No level matching, normalization or added noise** beyond whatever the baseline loader does (loudness steps at boundaries are realistic).
- **Families:** **A "all5"** — 10 streams, each a random permutation of the 5 classes (5 segments), no clip repeated within a stream; **B "triplet"** — 5 streams engine_idling → siren → jackhammer (the example in Section 9, Phase 5), different clips each; **C "confusion"** — 4 two-segment streams for the classifier's known confusions: air_conditioner → jackhammer, jackhammer → air_conditioner, air_conditioner → street_music, siren → street_music. Clips are spread deterministically and reuse across streams is minimized (reuse count printed).
- **Outputs:** `streams/<family>_<NN>.npz` (audio in the dtype from 1a, sr, boundaries in samples and seconds, segment table, class names); `streams/manifest.json` (name, family, length_s, segments with class/source file/fold, SHA-256 of each npz); `streams/README.txt`; float32 WAVs for `A_00`, `B_00`, `C_00` only; `stream_utils.py` with `load_stream(name)`, `true_class_at(stream, sample_idx)` (boundary at the crossfade midpoint) and `window_label(stream, end_sample, window_samples)` → (label, is_pure), where is_pure is True only if the whole window lies inside ONE segment's pure region; for mixed windows the label is the class at the window's last sample.

**Step 4 — validation (`check_streams.py`, PASS/FAIL):** (a) every source clip in folds 9–10, in the 5 classes, not a tuning file, none repeated within a stream; (b) **interior parity** — samples in each pure region are bit-identical (`np.array_equal`) to the source clip's loaded samples at the same offsets; (c) length formula holds, boundaries ordered at crossfade midpoints; (d) crossfade sanity (RMS in 25 ms steps around a boundary for 3 streams; max |x| per stream, no silent clipping beyond 1.0); (e) determinism — rebuild into a temp folder, identical SHA-256; (f) no NaN/inf.

**Step 5 — classifier diagnostic on the streams (report only; tune nothing):** `FrozenClassifier` with `threadpool_limits(1)`; windows ending at t = 1.0 s, 1.1 s, … (C = 1.0 s, hop 100 ms); report pure-window accuracy overall / per class / per family, the 5×5 confusion matrix on pure windows, pure vs mixed window counts, pure-window accuracy in the **first 2.0 s of a segment vs after 2.0 s** (the classifier only saw the first 2.0 s of each clip in training), and **detection lag per boundary** (time from the boundary until the argmax equals the new class and stays for ≥ 3 consecutive windows; list all lags, then median/min/max and the number of never-detected boundaries). If step 1c finds different scaling between baseline and classifier loading, repeat the pure-window accuracy with the other scaling (in memory only) and report both.

**Step 6 — the only existing file that may be touched:** add an `environment` key (python, numpy, scikit-learn, librosa, joblib, threadpoolctl versions) to `models/final/classifier_config.json`; change nothing else; re-run `test_classifier_runtime.py` and confirm all tests still pass and the model SHA-256 is unchanged.

**Step 7 — final report** under ~35 lines (findings of step 1, counts of step 2, PASS/FAIL of step 4, numbers of step 5, inconsistencies, created files).

**Design decisions that are still open and must be settled in Phase 5 (some raised while writing v8):**
1. **Level scaling.** Plain FxLMS depends on signal power, so μ tuned on the baseline's loading of each clip is only valid at that scaling; the classifier was trained on features of `librosa.load` audio. If the two loaders scale differently, the diagnostic in step 5 shows what that does to classification. Do not normalize streams further without checking this.
2. **Which signal does the classifier listen to?** The natural choice is the reference (pre-cancellation) signal; the error-microphone signal is attenuated by the very controller being tuned, which would change its level and spectrum. Not yet decided or tested.
3. **Decision latency.** A decision from the window ending at t exists only ≈11–15 ms later (desktop); apply the μ swap with that delay or at the next hop boundary rather than instantly.
4. **Start-up behaviour.** No valid 1.0 s window exists during the first second; define the initial μ (e.g., a conservative fallback) until the buffer fills.
5. **Smoothing (k = 1/3/5) and low-confidence fallback μ** — decide on the streams, not before (smoothing adds (k−1) × hop of lag and only +0.1 to +0.6 pts of accuracy on single-environment clips).
6. **Detection lag** is expected to be on the order of the 1.0 s context, because a window straddling a boundary is part old and part new audio; measure it, and report it as a limit of the design rather than hiding it.
7. **Unseen classes** (UrbanSound8K's other five categories) are not modelled — a natural Gap #4 extension with a conservative fallback μ.

### 15.7 Retracted or Superseded Claims (do not cite) and Reliability Lessons

Intermediate agent reports and some of my own chat messages contained statements that later checks showed to be wrong or unsupported. They are listed so they are not cited by mistake and so the corrected values are in one place.

| # | Claim (where it appeared) | Status | Correct / supported statement |
|---|---|---|---|
| 1 | Old clip-level model scores 36.0% / 39.3% / 39.2% on 0.5 / 1.0 / 2.0 s windows; "transfer gap of ~41 pts" (first agent run) | **Retracted — bug** | Feature-column-order bug in `window_eval_baseline.py`. Correct: 71.89% / 78.00% / 80.11% (gaps 8.3 / 2.2 / 0.1 pts vs 80.22%), Section 15.4.2 |
| 2 | "The clip-level model learned whole-clip spectral statistics; short windows are out-of-distribution; retraining on windows is essential" (agent report; also my "Phase 5 blocker" wording in V7 Sections 4.4/Phase 4b and my first advice "the real blocker") | **Retracted / overstated** | The clip-level model degrades gracefully; retraining recovers part of the loss (≈+2 pts at 1.0 s, ≈+5–6 pts at 0.5 s). Language such as "proving" for a 2.2-pt drop is also too strong |
| 3 | 549 clips skipped at C=2.0 (~11% of the dataset); "data loss is a reason to avoid C=2.0" (agent report, repeated in its feature-parity script table) | **Wrong** (the agent later called it "hallucinated in previous text notes") | 146 clips (≈3%): 4,929 − 4,783 windows; 126 train + 20 test; verified by the user's pandas check (4,783 rows, 4,783 unique clips) |
| 4 | Removing the 106 short jackhammer clips raised air_conditioner recall (0.62 for `RF_C2.0`; 0.65 and 84.20% for the Phase 4 recipe retrained on the filtered set) (agent; I first called it plausible) | **Unsupported** | Seed noise: air_conditioner recall 0.59 ± 0.046 (interleaved) / 0.61 ± 0.023 (means-first) over six seeds; 84.20% was the best of six seeds (mean 81.80%) |
| 5 | "RF is statistically best"; "C=1.0 is the best context window" (first summary) | **Unsupported** | No significance test was run; differences are inside the ±0.08–0.09 fold spread; C=1.0 chosen on size/latency/data grounds |
| 6 | HGBC listed as "best per model" at C=1.0 (first summary) | **Wrong** | HGBC's best CV is at C=2.0 (0.6628); C=1.0 gives 0.6577 |
| 7 | Model sizes of 47 GB (RF) and 128 GB (ExtraTrees) (first agent summary) | **Wrong unit** | MB. Canonical convention: MB = bytes/1024² (Windows Explorer): RF_C1.0 45.94 MB, ET_C1.0 125.39 MB |
| 8 | Mixed 1000/1024 conventions in one report (91 vs 89 MB, 264 vs 258 MB at C=0.5); my own chat statement that 90.7 and 263.7 MB were "correct" | **Mixed units** | Canonical (bytes/1024²): RF_C0.5 88.62 MB, ET_C0.5 257.53 MB; the 24-model total of 660.95 MB (693,059,749 B) is in this convention |
| 9 | RF inference ≈27 ms vs HGBC ≈16 ms ("HGBC faster", and the 24× smaller model also "faster") (comparison CSV and PDF) | **Artifact** | Default `n_jobs=-1` overhead on single-row calls; controlled median-of-200: RF `n_jobs=1` 8.5 ms, HGBC 9.4 ms. The comparison script's HGBC 15–16 ms came from a different call path (agent says `predict`; unverified) |
| 10 | V7 Section 4.4: "Random Forest inference is just tree traversal (microseconds)" | **Wrong** | Measured ≈8–9 ms per single-window call on a desktop CPU, dominated by per-call overhead; ≈0.1 ms per tree for RF |
| 11 | "3- and 5-window smoothing give 80.52%; smoothing adds little" (first report) | **Mis-specified** | That was clip-level voting after averaging. The causal window-level result is +0.3 to +0.6 pts (RF), +0.1 to +0.5 (HGBC); lag cost not yet measured |
| 12 | "LR is 8–10 pts below ensembles" (PDF) | **Understated** | True for CV only; on test it is 12–18 pts behind |
| 13 | HGBC bolded as best at C=2.0 in both PDF tables | **Formatting error** | RF is higher at C=2.0 (CV 0.6691 vs 0.6628; test 0.8099 vs 0.8055); the underlying numbers match the CSV exactly |
| 14 | "HGBC outperforms RF" (agent, 5-seed means 79.79% vs 79.35%); "HGBC remains superior" (agent, constrained-RF verdict) | **Overstated** | A tie within noise; HGBC is superior only on size (1.89 MB vs 45.94 MB; vs 11.94 MB for the matching RF) |
| 15 | "HGBC is smaller than every small RF" (agent) | **False** | `RF_n10_d12_l10` is 1.13 MB (but 4.4 pts lower test accuracy than HGBC) |
| 16 | "(20,10) configurations consistently have low air_conditioner recall (0.40–0.42)" (agent) | **Overstated** | Holds for ≥ 20 trees; the 10-tree variant scores 0.481 |
| 17 | Mechanism claims: "regularizing against broadband noise splits" (depth-12 trees); "removing fragmented clips reduced false positives" | **Untested hypotheses** | Observed: depth 12 raises air_conditioner recall ≈ +5 pts and cuts engine_idling recall 10–13 pts; no mechanism established |
| 18 | "34% tuner speedup" from the refactor (Phase 3) | **Not citable** | Warm-up/caching bias; recomputation ≈1% of production-scale work (Section 15.2) |
| 19 | My Prompt 4 selection rule (CV and test both within 1 pt) | **Flawed rule** | Mixed test accuracy into selection, contradicting "select nothing using test folds"; CV alone would have picked `RFc_20_10` (20.01 MB); everything is within noise anyway |
| 20 | My assumption that clips are up to 4 s so C=2.0 would be a real window; my advice to pass named DataFrames to *all* models; my statement that `latency doesn't track size`; my claim that `feature_columns.json` did not exist | **My errors** | Clips are truncated to 2.0 s (C=2.0 = one window per clip); windowed models need arrays in means-first order (only the old model needs a named DataFrame); latency tracks tree count; the file existed in `models/windowed/` |
| 21 | Agent claim that its feature-parity "Step 1 settings table" proves identical settings | **Weak evidence** | The table was hard-coded text; the numerical comparison (bit-identical, 0.00e+00) is the real evidence |
| 22 | V8 Section 15.6: tuning-file overlap with the folds 9–10 candidates is "expected 0" | **Wrong** | 7 of the 50 μ-tuning files are in folds 9–10 (P01) |
| 23 | V8 Section 15.6 design assumption that 4.0 s segments could be loaded "exactly as the ANC baseline does" | **Impossible as written** | The baseline loads 2.0 s only; streams use the same loader settings without the duration cap (15.9) |
| 24 | V8 Section 15.5/15.8: a `sample_rate` comparison was not visible | **Outdated** | `classifier_runtime.py` does check it |
| 25 | Handoff pack (November 27): the `.gitignore` fix was still to do; `CLAUDE.md` not yet created | **Outdated** | Both done, committed and pushed (commit c4a4546 includes `CLAUDE.md`) |
| 26 | My guess (planner chat, Nov 27) that the `opt_history_*` and `slice_*` plots came from the Phase 3 single-file round | **Withdrawn** | Origin unknown; the current tuner does not create them. Keep them out of the thesis (Section 15.10) |
| 27 | `verify_all_stability.py` "unseen-file" stability results | **Invalid** | It reads a `sample_file` key that the current tuner does not save, so it excludes nothing; `sample(n=3, random_state=42)` returns the first 3 files of the tuner's `sample(n=10, random_state=42)`, i.e. tuning files (checked on dummy data, pandas 3.0.5) |
| 28 | My first PowerShell folder comparison printed "IDENTICAL: 0 files" | **False pass** | A function named `H` collided with PowerShell's built-in alias for `Get-History`. The fixed check requires 31 valid SHA-256 hashes on each side; it passed before and after P03 |
| 29 | P07 "start-up identity FAILED" on CAL_01 | **False STOP** | Both runs diverged at sample 1501 with identical error signals; compared on the common prefix they pass (P07a: 10/10) |
| 30 | V10 4.1 table: "If classifier is wrong — recoverable: FxLMS self-corrects" | **Overstated for plain FxLMS** | With the plain engine a wrong large μ can make the filter diverge within tens of milliseconds (P04 tests; 4 jackhammer-μ divergences in non-jackhammer segments on the test streams, P11). With NFxLMS no test run diverged and wrong μ̃ costs little (classes' μ̃ within 1.18×) |
| 31 | V10 15.11 decision 4: the plain tuned global μ is the main baseline; decision 6.6: five-run table including 0.0059 | **Superseded (disclosed revision, before P11)** | Main baseline = normalized tuned_fixed (μ̃_global = 0.1788); four-run normalized main table; plain runs reported separately (15.19) |
| 32 | Planner's P11 audit wording: "plain_periodic's divergences link to wrong-class jackhammer μ" (as the explanation) | **Incomplete** | 6 of 12 with a wrong-class μ, 4 with the correct μ, 2 at start-up. Say: "the plain engine is fragile, and a wrong-class μ makes it worse; normalization removes both" |
| 33 | P10a report line "max \|NR diff\| on own eval class = 5.684 dB" (QR-reduced vs direct fit) read as a problem for the realistic setups | **Misreading** | The maximum comes from the current setup (NR ≈ 290 dB, float noise); band-pass 4.2e-8 dB, causality-limited 1.9e-11 dB |
| 34 | "Max pooled-filter loss +1.85 dB" stated without scope | **Scope needed** | Holds for the band-pass and causality-limited setups; the current setup shows +3.99 dB at NR ≈ 290 dB, which is not meaningful |
| 35 | V10 4.4: "≈ 11–15 ms every 100 ms leaves headroom" (implied: always within the 15 ms budget) | **Incomplete** | P11 (with warm-up): median 10.29 ms, but 0.9% of calls exceed 15 ms (max 71.58 ms); P04 (no warm-up, 301 calls): 10.6% over 15 ms. The simulation always applies exactly 15 ms |
| 36 | "Hop 50 ms is best" | **Do not use** | Highest mean by 0.026 dB, found on the test streams, intervals overlap, no test. Report with the hop rule wording (Section 13) |
| 37 | "The method is faster to converge" (Phase 6 wording) | **Not supported** | All 54 boundaries tied at 15 dB, 51 at the 100 ms floor; the metric cannot separate the runs on this testbed |

**Superseded files:** `Windowed model classification Report.pdf` (in `temp/`) and the agent-written `phase5_report.md` (in the agent's own folder, outside the project) contain claims 1, 2, 3, 7 and 13. Rename the PDF to something like `SUPERSEDED_...` so nothing is cited from it. *(v10: the user's directory listing shows `temp/SUPERSEDED.pdf`, so the rename appears done; not yet confirmed that it is the same PDF.)* Use `results/windowed/*.csv/.txt` as the source of truth (the saved `rf_constrained.txt`, for example, is more careful than the agent's chat summary of the same run).

**Reliability lessons for working with the agent (keep applying them):**
- Check every narrative number against the raw CSV/TXT or the agent's log before using it; the agent's prose contained invented or mislabelled numbers (549, GB, bolding) even when its report said all numbers came from runs.
- Verify "created" claims by listing the files; check that files exist before relying on them; if the agent kills a task mid-run, check that all rows/outputs are complete (the constrained-RF run was complete).
- Insist on control experiments: the failed control (old model should score ≈80% on C=2.0 windows) is what exposed the column-order bug.
- Distinguish a number from an explanation: several agent explanations (air_conditioner recall, mechanism claims) were hypotheses presented as findings.
- Report units and conventions with every size and timing.
- A check that passes on zero items is not a pass: require the expected count (the false "IDENTICAL: 0 files", row 28).

### 15.8 Open Issues (carry forward to next session)

1. ~~Diagnose siren/street_music convergence-constraint failures.~~ — **Resolved.** Per-file diagnostic run; batch-mean artifacts, with a real 2/10 non-convergence on street_music (Section 15.2).
2. ~~Redundant recomputation in `optuna_tuner.py`.~~ — **Resolved.** Replaced with reads from `best_trial.user_attrs` (post-hoc definition); numbers verified identical (Section 15.2). The performance gain is negligible, so this is a cleanliness fix.
3. ~~`air_conditioner` and `siren` landed on an identical optimal μ in Iteration 2.~~ — **Moot.** The full-scale run produced different values (0.0340 vs 0.0275).
4. **Filter length (N) tuning remains deferred** (Gap #1, Section 7) — `N_live = 128` for now. Revisit only if time allows after Phase 5.
5. ~~Phase 4 data augmentation~~ — **Resolved.** Augmentation was carried out, along with an expanded feature-set investigation (spectral texture, delta/delta-delta), and a controlled ablation study (Section 15.3) showed none of it improved on the original 80-dim baseline. The 80-dim baseline was retained as the final Phase 4 model. See Section 13 for how to frame this finding in the write-up (state it plainly, but proportionately).
6. **air_conditioner's residual ~50% recall is an accepted, documented limitation**, not something to keep chasing with further feature engineering (four independent configurations in Phase 4 and every window model in Phase 4b land in the same band — Sections 15.3, 15.4). Carry it into Phase 6's misclassification-cost analysis (Plot 4): what does it cost in dB/convergence when an air_conditioner segment gets assigned jackhammer's or street_music's μ instead of its own? (Confusion rates at C=1.0: ≈24–26% → jackhammer, ≈20–24% → street_music; siren → street_music ≈13–15%.)
7. ~~Windowed classifier (Phase 4b).~~ — **Resolved (November 2026).** HGBC at C=1.0 s / H=100 ms selected and frozen (Sections 15.4, 15.5).
8. ~~Non-stationary test streams.~~ — **Resolved (November 27, 2026).** Built, validated (6/6 checks) and diagnosed (Section 15.9). The loading question is answered: identical scaling, no normalization.
9. **Plots vs JSON attenuation definition** — choose one definition for the thesis and make table and plots consistent or labeled (Section 13). *(v10: the P03 global tuning has both too: 11.63 dB search-time vs 11.90 dB post-hoc.)*
10. **First real tuner run after the refactor** will exercise the two edited `user_attrs` read lines in `run_optimization()` for the first time; check its output against the current `optimal_params.json` if it is ever rerun.
11. **Housekeeping:** the Phase 3 scratch files are already in `temp/`. Still to do: (a) ~~commit the project without `models/windowed/` (≈661 MB; GitHub rejects files > 100 MB)~~ — **`.gitignore` fixed by the user on November 27, 2026** (Section 16.4); the `git check-ignore` / `git ls-files models` verification has not been reported yet; (b) rename the superseded PDF in `temp/` (Section 15.7); (c) decide which windowed models to delete (none is used downstream except via `models/final/`); (d) keep a backup of `models/classifier.pkl` and `models/label_encoder.pkl` outside git (the new `.gitignore` ignores them); (e) ~~optionally ignore the regenerable windowed CSVs~~ — done (`features/windowed_*.csv` is in the new `.gitignore`); (f) decide whether the root `temp/` folder (Phase 3 scratch files, superseded PDF) should be tracked or ignored; (g) consider ignoring `.claude/settings.local.json` (Claude Code's local permission file) and keep `CLAUDE.md` tracked. **v9 update:** `CLAUDE.md` created; `git ls-files models` (P01) listed only `models/final/classifier_config.json`, `models/final/hgbc_C1.0_H100.joblib` and `models/windowed/feature_columns.json`, so the `.gitignore` check in (a) is done. Items (b), (c), (d), (f), (g) have no reported progress. New: P01 noted that `temp/verify_targeted.py` imports `optuna_tuner_old`, which it did not find among the project's `.py` files, and that `temp/temp.py` builds filtered-x from a separate buffer with no divergence guards (scratch files; not used). **v10:** (b) appears done (`temp/SUPERSEDED.pdf` in the user's listing; confirm it is the same PDF).
12. **[Resolved, v11]** ~~`pipeline.py` and `evaluate.py` are still empty placeholders.~~ `pipeline.py` is the hardest and riskiest piece (fast loop with settable μ, hot-swap without touching the weight vector, exact reproduction of the baseline at constant μ). Plan: have a stronger model write it together with its tests and review the code before running it (Section 16.2). **Next: P04 (Opus 5.5 / High)**, specified by Section 15.11.
13. ~~Decisions to settle in Phase 5.~~ — **Resolved (November 27–28, 2026).** All settled with the user, one at a time (Section 15.11). Detection lag will be reported as a limit of the design.
14. **Untested context lengths:** 0.75 s and 1.5 s. Only 0.5 / 1.0 / 2.0 s were compared, and C=2.0 is not a true sliding window.
15. **Phase 4 headline and CV caveat:** 80.22% is a single-seed, single-split clip-level number; window models show CV ≈66–68% vs ≈80% on folds 9–10. Decide how to present both (Section 13).
16. **Wrapper verification gaps** (Section 15.5): the code of parity test (a) is still uninspected; `float32` vs `float64` input not compared. *Closed in v9:* `sample_rate` check exists; library versions recorded.
17. **"Interpretable" wording:** HGBC is less directly interpretable than RF; decide whether the novelty statement keeps "interpretable" and what it refers to (Section 13).
18. **Literature in the Defense Project** (18 PDFs, Section 12) has not been summarized into this document; read a paper before citing it.
19. **[Resolved, v11: engine revised to NFxLMS, 15.15–15.16]** ~~FxLMS stability on the streams is untested.~~ Segment RMS spans 43 dB and plain FxLMS is sensitive to level; μ was tuned on 2.0 s clips only. First stress case: the two loud segments from recording 12812 (RMS ≈ 0.21) are predicted jackhammer in all their pure windows, which would give them 4.45× the engine_idling μ. *v10:* on the 50 tuning files, divergence rises with μ (Section 15.10); divergence handling is decided (Section 15.11).
20. **Prediction instability:** the argmax changes 194 times across the streams' window sequences against 54 true boundaries (all windows, pure and mixed). Relevant to the smoothing / fallback decisions. *v10:* smoothing decided (3 in a row, Section 15.11).
21. **engine_idling on the streams** (59.9% pure-window accuracy, 5 of 15 segments almost entirely wrong) differs from its test-set recall (82.0%). The cause has not been investigated.
22. **`verify_all_stability.py` must not be cited** (15.7 row 27). It and `verify_audio.py` are in the project root but were not listed in Section 16.3 before v10; `verify_audio.py` has not been reviewed.
23. **1000 ms non-convergence penalty flaw** (Section 15.10): record it in the limitations; do not change Phase 3 retroactively; not used for stream metrics.
24. **[Resolved, v11; pointer to V11 still needed]** ~~`CLAUDE.md` needs an update:~~ current phase, the settled decisions, the global μ file, and "do not run `optuna_tuner.py` directly".
25. **[Resolved, v11: user decision, 15.12]** ~~Start-up adoption under smoothing (detail to confirm when reviewing P04).~~ Proposed default: from start-up, the smoothed periodic run adopts its first class after 3 identical predictions (windows ending at 1.0, 1.1 and 1.2 s, so the earliest swap is at 1.215 s); the unsmoothed run can swap at 1.015 s; one-shot uses the 1.0 s prediction from 1.015 s.

**v11 status of the items above:** 4 — not done, out of scope for the FYDP (N = 128 throughout). 12 — resolved: `pipeline.py` (P04), `nfxlms.py` (P08), `run_main.py` (P11) and `evaluate.py` (P12) exist and are committed. 13 — resolved. 19 — resolved by the engine revision: plain FxLMS diverged on 42/70 calibration runs, normalized FxLMS on none (calibration or test). 20 — the smoothed schedule made 2–12 μ changes per stream (mean 5.95) against 54 true boundaries. 21 — engine_idling has the lowest per-class true-μ share on the test streams (0.502); cause still not investigated. 24 — resolved (`CLAUDE.md` updated through b8f71ad); it still points to V10 and its "Since V10" block should be replaced by a pointer to V11. 25 — resolved (user decision, 15.12).

**New items (v11):**

26. **Write the FYDP report** (evaluation framing, Section 13.0; numbers only from `results/report_assets/numbers.json`). Find out whether DIU gives an official FYDP report template or chapter list; if not, use the standard DIU CSE FYDP layout.
27. **Literature:** read and summarize at least Luo et al. 2022 (hybrid SFANC-FxNLMS; it already pairs filter selection with a *normalized* FxLMS) and the most recent selective/ML-ANC papers in the Project before writing related work; build the comparison table from verified entries only.
28. **Premium-device cadence figures** (Sony ~50 ms, Apple ~110–130 ms, Section 6): verify against an official source before citing, or drop them.
29. **Caption fixes by hand** (15.22): "causal-limited" → "causality-limited" in F7; add the main CI lower bound and the hop-200 timing tail to T2/T6 captions.
30. **P12a commit** output not yet seen when V11 was written.
31. **Optional confirmation:** have the executor compare the scratchpad copies of F1–F6 with the committed ones after P12a's refactor of `evaluate.py` (risk very low; not needed for the report).
32. **"Interpretable"** (item 17) is still open; under the evaluation framing the word can simply be dropped from the contribution statement.
33. **Future work list for the report:** realistic or measured acoustic paths (where noise awareness could matter, 15.20); filter or mode selection vs step-size selection on such paths; a shorter context window or change detection to cut the ≈ 1 s switching lag; embedded timing; reset-based divergence recovery for plain FxLMS; unseen classes (Gap #4).
34. **Housekeeping:** move or rename `FYDP_Thesis_Reference_Document_V10.md` in the repository when V11 is committed (the user deletes files, not the executor); update `CLAUDE.md`'s "Read first" to V11.

---

### 15.9 Test Streams — Inspection (P01), Build (P02) and Audit (November 27, 2026)

Executed by Claude Code from prompts P01 and P02 (recommended setting for both: Sonnet 5.5 / Medium); audited in the planner chat.

**P01 — inspection only** (`inspect_stream_inputs.py`):
- `baseline_fxlms.py` line 67 loads `librosa.load(filepath, sr=16000, duration=2.0)`; `extract_window_features.py` line 87 uses the same rate and cap. Neither normalizes. `run_fxlms` accepts only a file path. `optuna_tuner.py` calls `run_fxlms` and loads nothing itself.
- P, S and S_hat are fixed and deterministic. By code reading (not run), `d`, `e` and `W` are causal; full/active attenuation, the activity threshold and convergence onset depend on signal length.
- Removing `duration=2.0` changes a few samples at the end of the first 2 s: over 10 clips (seed 42) the maximum absolute difference in the first 32,000 samples was 2.834728e-02, with 133–526 differing samples per clip, first differing index 31,393–31,852 (the last ≈ 38 ms). Resampler edge effects are a likely but untested cause; the effect on results was not measured. No clip longer than 4.0 s was found.
- 50 unique tuning files; per fold 1–10: 6, 5, 4, 9, 6, 6, 3, 4, 4, 3.

**Decisions (user, "yes to all"):** T_SEG = 4.0 s; uncapped loading for streams only; exclude all clips sharing an fsID with any tuning file. Later accepted: no clipping/rescaling; stream audio kept out of Git.

**P02 — construction** (`build_streams.py`, seed 42): `librosa.load(path, sr=16000)`, float32, samples 0:64,000, no normalization, level matching or noise. Equal-power crossfade of 800 samples; segment i starts at i × 63,200; boundary = crossfade midpoint. Families: **A all5** 10 streams × 5 segments (316,800 samples, 19.8 s); **B triplet** engine_idling → siren → jackhammer, 5 streams (190,400, 11.9 s); **C confusion** air_conditioner→jackhammer, jackhammer→air_conditioner, air_conditioner→street_music, siren→street_music (127,200, 7.95 s). 19 streams, 54 boundaries, 73 segments from 73 distinct clips, chosen round-robin across source recordings. Eligibility: ≥ 64,000 samples and at most 4 of 40 non-overlapping 100 ms frames with RMS < 1e-3 within them (a deliberate "dense clips" selection — state it). Build stop thresholds (practical minimums, not statistical): 6 clips and 4 recordings per class.

| Class (folds 9–10) | Total | Tuning file | Same fsID | Too short | Silence | Eligible | fsIDs eligible |
|---|---|---|---|---|---|---|---|
| air_conditioner | 200 | 1 | 25 | 0 | 0 | 174 | 11 |
| engine_idling | 182 | 2 | 19 | 4 | 0 | 157 | 14 |
| jackhammer | 178 | 2 | 22 | 25 | 0 | 129 | 6 |
| siren | 165 | 1 | 14 | 9 | 9 | 132 | 11 |
| street_music | 200 | 1 | 5 | 0 | 1 | 193 | 31 |

(Exclusions applied in column order. The 50 tuning files cover 45 recordings.) Segments used per class / distinct recordings used: air_conditioner 13/11, engine_idling 15/14, jackhammer 17/6, siren 16/11, street_music 12/12.

**Files:** `build_streams.py`, `check_streams.py`, `stream_utils.py` (`load_stream`, `true_class_at`, `window_label`), `stream_diagnostic.py`; `streams/` (19 `.npz`, WAVs for A_00/B_00/C_00, `manifest.json`, `README.txt`, `diagnostic.txt`, `diagnostic_windows.csv`, `diagnostic_lags.csv`; ≈ 21 MB as reported). `models/final/classifier_config.json` gained only the `environment` key (backup in `results/temp/`).

**Validation (executor's run): 6/6 PASS** — (a) source clips (fold, class, no tuning file or tuning fsID, no fsID also in folds 1–8, none reused); (b) pure regions bit-identical to freshly loaded sources; (c) lengths, counts, midpoints; (d) crossfades equal the unclipped cos/sin mix (max difference 3.4e-8, tolerance 1e-6; criterion chosen by the executor because the prompt gave none); (e) separate-process rebuild gives identical npz SHA-256; (f) no NaN/inf.

**Levels:** three clips exceed |x| = 1: A_07 engine_idling (peak 1.317), B_02 engine_idling (1.276), B_00 siren (1.025); executor-reported sample counts above 1: A_07 1,201, B_00 36, B_02 1,504. Segment RMS over 4 s ranges from ≈ 0.0032 (A_00 siren) to ≈ 0.45 (B_02 engine_idling), 43 dB.

**Classifier diagnostic** (report only, nothing tuned; `FrozenClassifier`, one thread, 1.0 s window, 100 ms hop): 2,720 windows, 2,180 pure, 540 mixed. **Pure-window accuracy 82.9%** (not comparable with 79.6%, see Section 13).
- Families: all5 83.9% (n = 1,490), triplet 77.3% (450), confusion 87.5% (240).

| Class | Pure acc. | n | 0–2 s | 2–4 s | Straddling 2 s |
|---|---|---|---|---|---|
| air_conditioner | 81.2% | 389 | 82.8% | 83.2% | 77.4% |
| engine_idling | 59.9% | 449 | 62.7% | 58.2% | 58.7% |
| jackhammer | 96.8% | 505 | 97.7% | 97.1% | 95.6% |
| siren | 86.6% | 479 | 84.1% | 91.9% | 83.8% |
| street_music | 89.1% | 358 | 88.4% | 88.8% | 90.2% |
| **All** | **82.9%** | 2,180 | 83.2% (749) | 84.2% (745) | 81.3% (686) |

Confusion matrix, pure windows, counts (rows = true; column order air_conditioner, engine_idling, jackhammer, siren, street_music):

| True \ predicted | air_cond | engine | jackham | siren | street |
|---|---|---|---|---|---|
| air_conditioner | 316 | 13 | 19 | 0 | 41 |
| engine_idling | 4 | 269 | 102 | 0 | 74 |
| jackhammer | 9 | 1 | 489 | 0 | 6 |
| siren | 13 | 0 | 0 | 415 | 51 |
| street_music | 2 | 2 | 21 | 14 | 319 |

- Errors cluster by segment. engine_idling segments almost entirely wrong: `12812-5-0-2` (A_00) and `12812-5-0-0` (B_04) → jackhammer (same recording); `187075-5-0-0` (A_08) and `200786-5-1-3` (B_01) → street_music; `103438-5-0-1` (B_00) → mostly jackhammer/street_music. These 73 segments are a small sample; do not generalize per-class figures from them.

**Detection lag** (first of ≥ 3 consecutive new-class windows; end of window − boundary; excludes decision latency): **50 detected, 4 never**; median **725 ms**, quartiles 425 / 925 ms, 90th percentile 1,025 ms, min 75, max 2,225. Counting the misses as infinite, the median over 54 is 775 ms. Control: 1 of 54 boundaries (A_03 boundary 2) already predicted the new class just before the switch; without it, 49 detected, median 775 ms. Never detected: A_00 boundaries 3 and 4, A_07 boundary 1, A_08 boundary 1 — in each, the new segment's pure windows are all or nearly all misclassified. Confusion-family lags: C_00 925, C_01 925, C_02 525, C_03 125 ms.

| New class | Boundaries | Detected | Median lag (detected) |
|---|---|---|---|
| air_conditioner | 9 | 8 | 950 ms |
| engine_idling | 7 | 6 | 1,000 ms |
| jackhammer | 15 | 15 | 775 ms |
| siren | 12 | 11 | 575 ms |
| street_music | 11 | 10 | 300 ms |

**What the audit verified independently:** from `manifest.json` and the two CSVs — all window labels, purity flags and source-time groups, window count, probability/argmax consistency, every accuracy figure and the confusion matrix, all 54 lags and control flags; the eligibility subtractions. Code review of `build_streams.py`, `check_streams.py`, `stream_utils.py` and `stream_diagnostic.py` found no bugs. For the three WAVs: lengths, 16 kHz mono float32, finite values, all 10 segment peaks match the manifest to the printed 6 decimals, the 6 two-second halves without a crossfade match manifest RMS and the 14 crossfaded halves are energy-consistent, no pure-region 100 ms frame below RMS 1e-3, and at all 7 switches the largest sample-to-sample step in the crossfade is no larger than nearby steps. The user listened and noticed no clicks, dropouts or distortion. **Resting on the executor's report only:** bit-exact source parity, rebuild determinism, the CSV-metadata exclusions, the model predictions themselves and the runtime tests; the other 16 streams' audio was not examined in the planner chat. The 194 prediction changes, 43 dB range and 775 ms all-boundary median were computed in the audit.

---

### 15.10 Tuned Global μ Baseline (P03) and Audit (November 27, 2026)

Executed by Claude Code from prompt P03; audited in the planner chat against the raw output files.

**Purpose:** a fair fixed-μ baseline for Phase 6 (decision 4, Section 15.11): one μ for all classes, tuned on the same 50 files (`study_stats.json`, `train_files`) with the same FxLMS settings, trial count, μ range, objectives and selection rule as the per-class table. The hand-picked 0.0059 is kept as a secondary reference.

**Protections:** `optuna_tuner.py` and `run_optimization()` were not run (they overwrite the table, statistics, trial history and plots); new files only (`tune_global_mu.py`, `results/optuna_global/`); SHA-256 of 64 protected files (31 in `results/optuna/`, 2 in `models/final/`, 27 in `streams/`, 4 others) before and after the run: PASS; a reproduction gate first re-ran each class's table μ on its own 10 files and matched the stored results (5/5, difference 0.0); a single study; no git commands. The user also backed up `results/optuna/` to `F:\Code\Python\optuna_backup_P03` and compared the folders before and after the run with a SHA-256 script: "IDENTICAL: 31 files, all hashed" both times (`optimal_params.json` SHA-256 `C842D6DC6B46D2A120DFEA8C9F523C8652ABA5D446D481200C1813BCD6D2026E`, same as the backup).

**Result: μ_global = 0.016242004498666092 (trial 92).** No trial met the 200 ms convergence constraint (0/100), so the fallback branch (minimum batch-average convergence) chose trial 92. Batch averages over the 50 files: **11.6298 dB search-time / 11.8996 dB post-hoc, 258.39 ms**, 1 diverged file. Run time 57.6 min (22:30:33–23:28:08), study 3,332.2 s.

| Class (at μ_global) | Converged / 10 | Diverged | Attenuation, post-hoc (dB) | Convergence, batch avg (ms) |
|---|---|---|---|---|
| air_conditioner | 10 | 0 | 12.153 | 219.70 |
| engine_idling | 9 | 0 | 11.980 | 179.55 |
| jackhammer | 10 | 0 | 12.957 | 243.01 |
| siren | 10 | 0 | 11.644 | 230.06 |
| street_music | 8 | 1 | 10.764 | 419.63 |

- Diverged file: `36263-9-0-13.wav` (street_music, fold 5), at sample 184, |e| = 10.35.
- Next-fastest trials: 45 (μ 0.01664, 259.06 ms), 71 (0.01645, 259.27 ms), 25 (0.01188, 264.71 ms). Highest search-time attenuation: trial 61 (μ 0.028123, 12.273 dB, 283.46 ms, 4 diverged files); not chosen, because the rule was fixed before the run. Pareto front: 5 trials (61, 63, 92, 97, 98). 74 of 100 trials had at least one diverged file (515 diverged file-runs in total).

**Comparison with the class table on the same 50 files (in-sample, not a test result):** table 12.994 dB / 194.19 ms / 0 diverged; global 11.900 dB / 258.39 ms / 1 diverged (post-hoc means over all 50). The table has five values fitted to these files and was given the true class. street_music goes the other way on attenuation (global 10.76 dB vs its table value of 7.02 dB) but is slower (419.63 vs 298.18 ms) and has the divergence.

**Finding 1 — divergence rises with μ.** Across the 100 trials, the number of diverged files (out of all 50, every class) never decreases as μ increases: 0 up to μ = 0.003126, at least 1 from μ = 0.00346. At the table values: street_music between 0 and 1 (estimated from neighbouring trials); engine_idling ≈ 1; siren 4 (its μ was evaluated exactly, as trial 2); air_conditioner ≈ 6; jackhammer ≈ 11–12 (bracketed by μ 0.0574 → 11 and 0.0661 → 12). Each table μ diverged on none of its own class's 10 files in the gate, so these divergences are on other classes' files: the risk is a large μ applied to a different kind of sound, for example after a wrong prediction. Caveats: 2 s clips starting from an empty filter, not measured on the streams (where the filter has already adapted); the cause (e.g. loudness) is not established. Related: 15.8 item 19.

**Finding 2 — the 1000 ms penalty can rank failure above slow success.** At μ_global, three files converged but took longer than the 1000 ms score given to a non-converged file: `195969-0-0-22` (air_conditioner, 1,191.6 ms), `119809-7-0-1` (jackhammer, 1,381.7 ms), `194458-9-0-34` (street_music, 1,456.5 ms). This comes from the Phase 3 metric; in principle it can affect minimum-convergence (fallback) selections; the effect was not measured. It is not changed retroactively and is not used for the stream metrics.

**Plot provenance (`results/optuna/plots/`).** The 15 `pareto_*` / `mu_vs_*` plots (file times 3:18–4:05 AM on 8/1/2026 as shown in the user's listing) match the `study_stats.json` timestamps within 0.3 s for all five classes, and `study_stats.json`'s best μ equals the table: strong evidence that they come from the run that produced the current table. The 10 `opt_history_*` / `slice_*` plots (2:19–3:01 AM) are not created by the current tuner; their origin is unknown. Keep them out of the thesis.

**Audit scope.** Recomputed independently from the raw files (`global_trials.csv`, `global_per_file.csv`, `global_mu.json`, `study_stats.json`): 100 complete trials; trial 92 is the unique fallback choice; all averages, per-class figures and divergence counts; fold counts of the 50 files (6, 5, 4, 9, 6, 6, 3, 4, 4, 3); file list equal to `study_stats.json`. Hash records are consistent with the user's PowerShell output and the uploaded files. Code review of `tune_global_mu.py` found no bugs (constants asserted, selection identical to `run_optimization()`, exception recorder, refuses a second study, hash check in `finally`). Resting on the executor's report: the FxLMS runs themselves (including the 5/5 gate) and `git status` (clean before; afterwards only `tune_global_mu.py` and `results/optuna_global/` untracked). One explanatory line in `global_report.txt` is imprecise (the executor's caveat 4); the numbers are unaffected, and the file is left as it is.

**Files (`results/optuna_global/`):** `global_mu.json`, `global_trials.csv`, `global_per_file.csv`, `global_report.txt`, `pareto_global.png`, `protected_hashes_before.json`, `hash_check.txt`, `run_log.txt`, `console_full_stdout.txt`, `console_full_stderr.txt` (empty). `git status -uall` showed exactly these 10 plus `tune_global_mu.py` as untracked and nothing else; commit commands were given (output not yet reported).

---

### 15.11 Pipeline Design — Settled Decisions (November 27–28, 2026)

All decided by the user, one at a time, before any pipeline run. "Fixed now" means the value is not changed after seeing test-stream results; a later change to the method is disclosed as a revision, developed on data other than the test streams, and the original results are still reported (Section 13).

**1. Classifier input: the reference signal x(n).** The error signal is changed by the controller being tuned. Thesis wording: a feedforward (or hybrid) arrangement with an ideal reference signal is assumed. Because x(n) does not depend on μ, the predictions can be computed once per stream (and hop) and reused in every run.

**2. Decision delay: fixed 15 ms = 240 samples (adjustable).** The window ending at sample t covers samples [t − 16,000, t); its μ applies from sample t + 240. The first decision can take effect at sample 16,240 (1.015 s). P04 checks: a swap log (gap always 240 samples) and a fake-classifier test that checks the μ actually used changes at the right samples; a per-call timing log (median, p95, p99, max, share of calls over 15 ms; one thread), kept separate from the deterministic outputs. Supporting experiment: 0 / 15 / 100 ms (smoothed periodic only), values fixed beforehand. Embedded speed remains untested.

**3. Start-up μ: the tuned global μ until 1.015 s.** Test: every run that starts with it (tuned fixed, one-shot, periodic, unsmoothed periodic, true-class) gives an identical error signal before sample 16,240.

**4. Baselines (option C).** Main: tuned global μ = 0.016242004498666092 (`results/optuna_global/global_mu.json`, Section 15.10). Secondary historical reference: 0.0059 throughout, from sample 0. Same 50 files, method and selection rule as the class table; no adjustment after stream results. The Phase 6 target is judged against the tuned global μ.

**5. True-class run.** Tuned global μ until 1.015 s, then the table μ of the true class, switching exactly at each known boundary with no detection lag and no delay (e.g. B streams switch at 3.975 s and 7.925 s). A diagnostic only: never reported as the method's result, and not guaranteed to be the best possible.

**Runs per test stream (19 streams):**

| # | Run | μ over time | Role |
|---|---|---|---|
| 1 | Fixed 0.0059 | 0.0059 throughout | Secondary reference |
| 2 | Tuned fixed | 0.016242 throughout | **Main baseline** |
| 3 | One-shot | Global μ until 1.015 s, then the μ of the prediction from the window ending at 1.0 s, kept to the end | Original design (Phase 6 comparison) |
| 4 | Periodic | Global μ at start-up; then smoothed predictions every 100 ms, 15 ms delay | **The method** |
| 5 | True-class | As in decision 5 | Diagnostic |
| 6 | Periodic, unsmoothed | As run 4 without smoothing | Supporting |

Supporting experiments, after the main results are recorded: decision delay 0 / 100 ms; hop 50 / 200 ms (each reruns run 4 only).

**6. Divergence (option A): stop the run and record it.**
1. Trigger unchanged: |e| > 10, or a non-finite error or weight.
2. The other runs continue. Only this divergence error is recorded this way; any other error stops the script (unlike `optuna_tuner.py`, which scores every exception as divergence).
3. Divergence counts come first: how many of the 19 streams diverged for each run.
4. Each case is logged: stream, run, time, segment, true class, predicted class (if any), μ in use, time since the last μ change; the error signal up to that point is kept.
5. No substitute scores (no 0 dB, no 1000 ms penalty).
6. The table of the five main runs (1–5) uses only streams that all five completed, with the count stated; periodic vs tuned fixed is also compared on every stream that both completed.
7. If periodic diverges on more streams than tuned fixed, it is not claimed to be better overall, even if its average noise reduction is higher.

Reset-based recovery is future work. A μ cap or normalized FxLMS would change the method: a disclosed revision, developed on data other than the test streams.

**7. Noise reduction (amount).** NR over a span = 10·log10(Σd² / Σe²), with d the primary (ANC-off) signal and e the error (ANC on); higher is better.
- Scored per segment, from one true boundary to the next; the first segment of each stream starts at 1.015 s; the start-up period (0–1.015 s) is reported separately.
- Segment values are averaged with equal weight (73 segments if nothing diverges).
- **Main result (fixed now): the average per-segment NR difference, periodic minus tuned fixed.** Supporting: the median difference; counts of segments better by > 0.5 dB, within ±0.5 dB and worse by > 0.5 dB; periodic minus one-shot (Phase 6); all runs by true class; whole-stream NR from 1.015 s.
- Around boundaries: each of the 54 post-boundary segments is split into a transition part (first 1.0 s) and a settled part (the rest, ≈ 3 s). This shows where gains or losses happen; it does not isolate the cost of a μ change.
- Worse than ANC off: from 1.015 s, in 100 ms blocks; per run, the share of blocks with NR < 0 dB and the worst block; blocks with RMS(d) < 0.001 are skipped and counted.
- Segments in one stream share an adapting filter and some share source recordings, so differences are described without significance claims. 1.0 s, 0.5 dB, 100 ms and 0.001 are practical choices, fixed now. The whole-signal `run_fxlms` metrics (activity threshold at 5% of the global peak) are not used on streams.

**8. Speed (time to a noise-reduction threshold after each boundary).**
- Every 10 ms, NR is computed over the previous 100 ms; the window must lie wholly after the boundary and before the next boundary or the stream end.
- Reached: NR ≥ threshold for 10 consecutive checks; a window with RMS(d) < 0.001 breaks the sequence. Time = from the boundary to the first of those 10 checks (minimum 100 ms). Otherwise "not reached", with no penalty time.
- **Threshold calibration (before any test-stream run):** about 10 calibration streams built like the all5 family from folds 1–8 clips (excluding the 50 tuning files and their recordings; same eligibility filter), ≈ 40 boundaries; only the tuned global μ is run (no classifier). Candidates 3, 5, 8, 10, 12, 15 dB: choose the highest that tuned fixed reaches after ≥ 80% of the calibration boundaries; freeze it and record the calibration results.
- **Backup (condition fixed now):** if tuned fixed does not reach even 3 dB after ≥ 80% of the calibration boundaries, the main speed measure becomes early NR (average NR over the first 500 ms after each boundary; a win needs a 0.5 dB margin). This is decided on the calibration data only; there is no switch after the test runs. Early NR is reported as a supporting result either way.
- **Phase 6 target:** at each of the 54 boundaries, periodic vs tuned fixed. Both reach it and are > 50 ms apart → the earlier wins; ≤ 50 ms → tie; only one reaches it → that one wins; neither → tie, counted separately. Grouped by the true class of the new segment; periodic wins a class with more wins than losses; **the target is met if periodic wins ≥ 3 of 5 classes.** Per class: wins, losses, both kinds of ties and each run's reach rate. The same comparison against 0.0059 and one-shot is supporting. Median times only over boundaries both runs reached (count stated). Reach rates and wins/losses at every candidate threshold are reported as supporting results.
- Limits: ≈ 11 boundaries per class; a count-based target, not proof of significance; not comparable with the Phase 2–3 convergence times; the classifier's delay is part of the method and stays in the result.

**9. Smoothing.** μ changes only after the same new class is predicted 3 times in a row. k = 3 reuses V9's detection-lag rule and was not tuned; it adds ≈ 200 ms at a 100 ms hop, counted against the method. No low-confidence fallback (there is no clean data to set a probability cut-off: the classifier was trained on folds 1–8); each prediction's probabilities are logged for later description. The unsmoothed periodic run is a supporting result. Start-up detail to confirm with P04: 15.8 item 25.

**10. Hop sweep (last).** 100 ms is the pre-specified main result. 50 / 200 ms rerun the smoothed periodic run only, with the same rules (k = 3, 15 ms delay, global μ at start-up); confirmation then takes ≈ 100 / 200 / 400 ms, so the sweep measures the hop and the confirmation time together. Same metrics, plus the number of μ changes per stream. Reporting rule (user): all three hops in one table with equal detail; "better" means a higher average per-segment NR difference against tuned fixed, or more classes won on the speed target; if 50 or 200 ms is better, the results and the conclusion say so with its numbers, plus one sentence that it was found on the test streams.

**Level scaling** was settled earlier: no normalization (Section 15.9).

**Order of work:** P04 (`pipeline.py` + tests) → calibration streams and the tuned-fixed calibration run → freeze the threshold → main runs on the 19 test streams → supporting experiments (delay comparison, hop sweep last).

**P04 must include (Opus 5.5 / High):** its own array-based loop that reproduces `run_fxlms` exactly on 2.0 s input at constant μ; an assertion that the weights are unchanged by a μ swap; the swap-timing and fake-classifier tests; the start-up identity test; the timing log; divergence handling as above; μ_global read from `results/optuna_global/global_mu.json`; classifier and μ table only through `FrozenClassifier` inside `threadpool_limits(1)`.

### 15.12 Pipeline Code (P04) and Audit (November 28, 2026)

Executed by Claude Code (Opus 5.5 / High) from prompt P04; audited in the planner chat; committed and pushed as **41aee60**.

**Files:** `pipeline.py`, `test_pipeline.py`, `results/pipeline/p04_tests/` (`test_report.txt`, `timing.json`, `hashes_before.json`). **8/8 tests PASS.**

- **T1 (exact reproduction):** `simulate()` equals `run_fxlms` exactly (`np.array_equal` on e, W and d_all) in 20/20 cases: 10 tuning clips × (table μ, 0.0059). **T1b:** the divergence of `36263-9-0-13.wav` at μ_global is reproduced at sample 184, |e| = 10.35 (P03 anchor).
- **Swap timing:** the error first changes 6 samples after a μ change (1 sample + the secondary path's 5-sample delay), e.g. at 16246 and 19446. This is correct behaviour, not an off-by-one.
- **Audit:** the loop body was compared line by line with `run_fxlms` (same buffers, order of operations, update expression and guards; μ converted to a Python float); the schedules match 15.11; only `FxLMSDiverged` is caught. The runs themselves rest on the executor's output.
- **Classifier timing in P04** (desktop CPU, one thread, 301 calls): median 11.60 ms, p95 21.52, p99 34.24, max 52.98 ms; 32 of 301 calls (10.6%) over 15 ms. The simulation always uses exactly 15 ms. (P11 later measured a much smaller over-budget share with warm-up calls; see 15.21.) `simulate` runs at ≈ 43,422 samples/s (≈ 7 s per 19.8 s stream run).
- **Public API:** `FxLMSDiverged(.sample, .abs_e, .reason, .e_partial)`; `simulate(x, mu_arr, d_all=None, state=None)`; `load_mu_global()`; `load_mu_table(clf)`; `compute_predictions(x, clf, hop=HOP) -> (preds, timings)`; `schedule_fixed / one_shot / periodic / true_class`; `default_runs()`; `run_all(x, runs, preds, mu_table, mu_global, boundaries=None, seg_classes=None, delay=DELAY)`. A diverged run returns e up to and including the failing sample.
- **Executor notes (accepted, not fixed):** `true_class` always starts at 16240 whatever `delay` is passed; `run_fxlms`'s message prints the signed e; `21187-5-0-0.wav` is 1.22 s long.
- **Start-up under smoothing (user decision, closes 15.8 item 25):** the smoothed periodic run also needs 3 identical predictions for its first switch (windows ending at 1.0, 1.1, 1.2 s; earliest swap 1.215 s); the unsmoothed run can swap at 1.015 s; one-shot uses the 1.0 s prediction from 1.015 s.
- **Finding from the P04 mechanics tests (tuning clips, not a result):** on two concatenated air_conditioner tuning clips (`184805-0-0-104`, `47160-0-0-3`), brief jackhammer predictions put μ = 0.0625 into a filter that had adapted for ≈ 2.5 s, and plain FxLMS diverged quickly: periodic k = 3 swap at 43440 → diverged at 44194 (47 ms); unsmoothed swap at 40240 → 41495 (78 ms); scripted k = 3 swap at 29040 → 33862 (0.30 s). This extended 15.10 Finding 1 (large μ on the wrong sound) to an already-adapted filter and led to the stability check in the calibration step.

### 15.13 Stream Metrics Code (P05) (November 28, 2026)

Executed by Claude Code (Opus 5.5 / High) from prompt P05; audited; committed as **b3f83f8**.

- **Files:** `stream_metrics.py`, `test_stream_metrics.py`, `results/pipeline/p05_tests/test_report.txt`. Pure functions on numpy arrays; synthetic tests only (no streams, no FxLMS, no classifier).
- **Tests: 212/212 cases pass** (M1 nr_db 9; M2 segment spans/NR 13; M3 transition/settled 11; M4 worse-than-off 16; M5 time-to-threshold 29; M6 early NR 5; M7 comparisons 16; M8 class verdicts 10; M9 choose_threshold 7; M10 segment differences 11; M11 evaluate_run 85). Expected answers were computed by hand (e.g. M5: d = 0.1 constant, a 12 dB gain from boundary + 4800 → 10 dB reached at exactly 6400 samples = 400 ms).
- **Constants (fixed, never changed):** START 16240 (WINDOW + DELAY); TRANSITION 16000; DIFF_MARGIN_DB 0.5; BLOCK 1600; RMS_MIN 0.001; NR_WIN 1600; NR_STEP 160; NEED 10; TIE_SAMPLES 800; EARLY 8000; EARLY_MARGIN_DB 0.5; CANDIDATES_DB (3, 5, 8, 10, 12, 15); REACH_RATE 0.80.
- **Functions:** `nr_db`, `segment_spans` / `startup_span`, `segment_nr`, `transition_settled`, `worse_than_off`, `time_to_threshold` → (time_samples, n_checks, stopped_by_divergence), `early_nr`, `compare_times`, `compare_early`, `class_verdicts`, `choose_threshold` → ("threshold", thr) or ("early_nr", None), `segment_differences`, `evaluate_run`.
- **Conventions:** in every comparison "a" is the run being judged (periodic). A diverged run's e ends at the failing sample (inclusive); a span is usable only if it ends at or before that point. Whole-stream NR from 1.015 s = `nr_db(d, e, START, n)`, completed runs only. Partial metrics from a diverged run are logged, never put in result tables.
- **Consequence that became visible later:** `time_to_threshold` cannot return less than NR_WIN = 1600 samples (100 ms), because the first check window must lie wholly after the boundary. On the final engine almost every boundary sits at this floor (15.19, 15.21).

### 15.14 Calibration Streams (P06) (November 28, 2026)

Executed by Claude Code from prompt P06; committed as **49ae9a9** (with a `CLAUDE.md` update).

- **Files:** `build_calibration_streams.py`, `check_calibration_streams.py`, `streams_calib/` (10 `.npz`, `manifest.json`, build log; the `.npz` files are in `.gitignore`).
- **Source clips (folds 1–8 only):** excluded, in order: the 50 tuning files, every clip sharing a recording (fsID) with them (45 recordings), any fsID that also occurs in folds 9–10, clips shorter than 4.0 s, and clips failing the silence filter (same eligibility rule as the test streams). Eligible clips per class: air_conditioner 621 (40 fsIDs), engine_idling 668 (68), jackhammer 457 (25), siren 512 (45), street_music 747 (125).
- **Design:** 10 all5-style streams CAL_00–CAL_09, each 5 segments × 4.0 s (316,800 samples, 19.8 s), boundaries at [63600, 126800, 190000, 253200]. Class orders come from two fixed Latin squares, so each class is the new class at exactly **8 of the 40 boundaries**. 50 distinct clips from 50 distinct recordings (10 per class).
- **Checks:** 6/6 PASS (as for the test streams); protected-file hash check 75/75.
- **Rule:** calibration streams are never run with the classifier (folds 1–8 audio was used to train it). Only fixed-μ runs, the tuned global μ (threshold calibration) and the true-class run are allowed on them.

### 15.15 Calibration Run Stopped (P07) and Stability Diagnostic (P07a) (November 28, 2026)

**P07 stopped** on CAL_01 at the start-up identity check. On CAL_01 the tuned global μ diverged at sample 1501 (94 ms), in both the tuned-fixed and the true-class run, with identical error signals; the check required both runs to reach 16240 samples, so it reported a failure. **This was a false STOP** (both runs agree on their common prefix). The bigger problem it exposed: the main baseline (plain FxLMS, μ_global) had diverged on 2 of the 2 streams run (CAL_00 at 6.04 s, CAL_01 at 0.09 s), and the fixed air_conditioner, jackhammer and siren μ runs diverged within 26 ms on CAL_00. Nothing was chosen or frozen. Output kept in `results/pipeline/p07_calibration_stopped/`.

**P07a (`stability_diagnostic.py`, `results/pipeline/p07a_stability/`)** measured stability before any decision (no classifier, no test audio; identity check fixed to compare on the common prefix):

- **Calibration streams, 7 runs × 10 streams: 42 of 70 runs diverged**, all by |e| > 10. Streams diverged of 10: tuned_fixed (μ_global) 6, true_class 6, fixed air_conditioner μ 9, fixed engine_idling μ 5, fixed jackhammer μ 9, fixed siren μ 7, fixed street_music μ 0. Only CAL_02 completed all 7 runs. Whole-stream NR from 1.015 s on completed runs: tuned_fixed 24.31 dB (4 streams), true_class 26.66 dB (4), street_music μ 20.86 dB (10).
- **Single clips, constant μ, 4 s (calibration clips / tuning files, diverged of 50):** air_conditioner μ 16 / 9; engine_idling μ 5 / 1; jackhammer μ 20 / 12; siren μ 12 / 5; street_music μ 0 / 1; μ_global 6 / 2. μ_global was tuned on these 50 tuning files (2 s), yet diverges on 2/50 of them over 4 s (1/50 within 2 s, matching P03).
- **Level:** no clip with 4 s RMS below 0.03 diverged at any μ, in either set; at RMS ≥ 0.2, 6/6 calibration clips diverged at the air_conditioner, jackhammer and siren μ. Level alone does not separate stable from diverged clips (the ranges overlap for every μ). **Interpretation (planner, consistent with textbook LMS theory, not a separate test):** plain FxLMS stability depends on the product of μ and the filtered-reference power (the classical bound is roughly μ < 2 / (N · P_x′)), so a μ tuned on 2 s clips from an empty filter is not safe on louder audio. Levels: tuning files median 4 s RMS 0.0596 (max 0.433), calibration clips 0.0546 (max 0.380), test segments 0.0616 (max 0.450); clips at RMS ≥ 0.1: 12/50, 17/50 and 15/73.
- **Other checks:** start-up identity 10/10; P03 anchor reproduced (`36263-9-0-13.wav`, sample 184); protected hashes 90/90. Several runs fail on the same stretch of audio (CAL_06 samples 253361–254082; CAL_03 68764–69374); what these stretches share was not established.

Committed together with P08 as **767840a**.

### 15.16 Engine Revision: Power-Normalized FxLMS (Decision, November 28; P08 Engine)

**Decision (user, November 28, 2026; before any test-stream run):** adopt **power-normalized FxLMS (NFxLMS)** as the safeguard and the main engine. Re-tune the class table and the global step size on the same 50 files with the same method; keep the plain-FxLMS design as a supporting reference; a return to plain FxLMS stays allowed only if decided before the main test-stream run (it was not). Alternatives discussed: keep plain FxLMS and report divergences, or cap μ. This is a disclosed revision of 15.11 (decision 6 already named a μ cap or normalized FxLMS as a possible revision, to be developed on data other than the test streams; it was developed on tuning and calibration data only).

**The engine (`nfxlms.py`).** The sample loop mirrors `pipeline.simulate` exactly (paths, buffers, order of operations, divergence guards). Only the weight update changes:

- plain: W ← W + μ · e(n) · x′(n)
- normalized: E = ‖x′(n)‖² (np.dot over the 128-sample filtered-reference history), g = μ̃ / (δ + E), W ← W + g · e(n) · x′(n)
- **δ = DELTA = 128 × (10⁻³)² = 1.28 × 10⁻⁴** (regularizer: 128 taps at RMS 10⁻³), fixed before any tuning. Search range for μ̃: 10⁻⁴ to 1.0 (log-uniform).
- **Zero-power rule:** if δ + E = 0 the update is skipped (reachable only with δ = 0; x′(n) = 0 for n = 0..4 because S_hat[0..4] = 0). With δ = DELTA the formula always runs unchanged. Treated as a definition, not a change of the formula.
- API: `simulate_n(x, mu_arr, d_all=None, state=None, normalize=True, delta=DELTA)`; `run_file_n(filepath, mu, normalize=True, delta=DELTA, filter_length=128, mse_window=200, active_threshold_ratio=0.05)`; `run_all_n(x, runs, preds, mu_table, mu_global, boundaries=None, seg_classes=None, delay=240, normalize=True, delta=DELTA)`. `normalize=False` reproduces `pipeline.simulate` bit for bit.

**P08 tests (`test_nfxlms.py`, `results/pipeline/p08_nfxlms_tests/`): 7/7 groups PASS.** N1 plain mode identical to `pipeline.simulate` (22/22, incl. the CAL_00/CAL_01 divergence samples); N2 `run_file_n` identical to `run_fxlms` in plain mode (21/21, incl. the P03 anchor at sample 184); N3 normalized update equal to an independent reference (12/12, max |Δe| ≤ 2.22e-16); N4 level invariance with δ = 0 (6/6: scaling the input by k leaves the normalized behaviour unchanged); N5 swap invariance on CAL_02 (μ̃ 0.01 → 0.1; first difference at s + 6, 3/3); N6a `run_all_n(normalize=False)` equals `pipeline.run_all` on CAL_00 and CAL_01, with both P07a divergence sets matched (16/16); N6b start-up identity 10/10.

- **N7 sweep (descriptive; calibration streams, whole-stream NR from 1.015 s):** μ̃ = 0.001: 0/10 diverged, mean 15.01 dB; μ̃ = 0.01: 0/10, 24.48 dB; μ̃ = 0.1: 0/10, 36.50 dB; μ̃ = 1.0: 10/10 diverged (within 33–155 samples). Plain μ_global: 6/10 diverged, 24.31 dB on the 4 completed.
- **Cost:** normalized runs take ≈ 1.10× as long as `pipeline.simulate` (33,934 vs 37,233 samples/s, desktop CPU). E is recomputed with a dot product at every sample; a running sum would make it O(1) per sample.
- **How this sits with 4.3 (rejecting VSS-FxLMS):** NFxLMS divides μ̃ by the input power with a fixed formula and one fixed constant δ; it has no heuristic parameters to tune and is the standard textbook remedy for level-dependent stability. Its per-sample cost is one dot product (or a running-sum update). Be ready to explain this distinction at the defense (Section 13).

### 15.17 Normalized Step-Size Tuning (P09) (November 28–29, 2026)

Executed by Claude Code from prompt P09 (`tune_nfxlms.py`, `results/optuna_nfxlms/`); committed as **4d64d99**.

- **Method:** identical to Phase 3 and P03 (same 50 tuning files, 10 per class; 100 trials per study; TPE seed 42; objectives attenuation ↑ and convergence ↓; selection rule "max attenuation with convergence ≤ 200 ms, else minimum convergence"), with the NFxLMS engine and μ̃ ∈ [10⁻⁴, 1.0]. Six studies (5 classes + global).
- **Gate:** G1 (plain engine reproduces every stored class result, difference 0) PASS; G2 (μ_global's stored batch results reproduced exactly, 50/50 per-file rows) PASS; G3 (process pool = no pool on 3 trials) PASS. Protected hashes 92/92.

| Study | μ̃ (full precision) | Trial | Branch | Attenuation (dB, post-hoc) | Convergence (ms) | Diverged files |
|---|---|---|---|---|---|---|
| air_conditioner | 0.16598161435678999 | 72 | constrained | 25.4688 | 56.32 | 0 |
| engine_idling | 0.17822060104691761 | 91 | constrained | 25.8090 | 128.86 | 0 |
| jackhammer | 0.19542367311863307 | 82 | constrained | 24.8810 | 32.49 | 0 |
| siren | 0.18458564742235703 | 61 | constrained | 27.0397 | 32.67 | 0 |
| street_music | 0.18029132161525183 | 79 | constrained | 26.4685 | 24.63 | 0 |
| **global (50 files)** | **0.1788101219120661** | 91 | constrained | 25.8658 | 53.70 | 0 |

- **The key finding:** the five class values lie within a factor of **1.18** of each other (max/min = 1.1774) and close to the global value. Under the plain engine they spanned a factor of ≈ 19 (0.0032–0.0625). Once the step size is normalized by input power, the noise classes no longer need clearly different step sizes. This is a measured spread on tuning files, not a significance test.
- **In-sample comparison (same 50 files; not a test result):** plain table 12.994 dB / 194.19 ms / 0 diverged; normalized table 25.933 dB / 54.99 ms / 0; plain global 11.900 dB / 258.39 ms / 1; normalized global 25.866 dB / 53.70 ms / 0.
- Every study now selects through the constrained branch (siren and street_music used the fallback in Phase 3). Each selected μ̃ sits 1.14–1.39× below the smallest μ̃ in its study that diverged on at least one file. Divergences over all trials: 1637 of 10,000 file-runs, all `error_bound`.
- The secondary reference μ = 0.0059 has no normalized equivalent; it stays a plain-engine reference.

### 15.18 Thesis Reframed as an Evaluation Study (Decision "Option A", November 29, 2026)

**Context.** After P09, the class μ̃ values were nearly identical, so a per-class step-size table was unlikely to beat one tuned μ̃ on the test streams. The user was also concerned that the board could see the project as a cheaper imitation of commercial devices.

**Decision (user): Option A — reframe the thesis as an evaluation study, with no new experiments.** The title already fits ("…: A Simulation-Based Evaluation").

- **Research question:** *Is it worth making the learning rate (step size) of an adaptive FxLMS controller noise-aware, using a lightweight classifier suitable for budget hardware?*
- **Why this is not a copy of commercial devices or SFANC:** commercial devices and SFANC use noise awareness to choose filters or modes; VSS-FxLMS changes the step size every sample with a fixed formula. Neither tests whether the *learning rate itself* is worth making noise-aware. The thesis answers that question with measurements, including when the answer is "very little".
- **What a null or small result means here:** a pre-registered, measured answer. Expected conclusion if the gain is small: noise awareness pays off more when it controls the filter itself or the operating mode than when it controls the learning rate, which agrees with what commercial devices do.
- Everything already built stays: the two-timescale pipeline, the frozen classifier, the streams, the metrics, the pre-registered run set.

### 15.19 Calibration Run with NFxLMS (P10) and the Frozen Threshold (November 29, 2026)

Executed by Claude Code from prompt P10 (`calibrate_n.py`, `results/pipeline/p10_calibration_n/`); committed as **142c493**.

- **Runs:** 7 per calibration stream × 10 (tuned_fixed_n with μ̃_global, true_class_n, and each class μ̃ fixed over the whole stream); no classifier. **0 of 70 runs diverged.** Start-up identity 10/10. Protected hashes 116/116.
- **Frozen threshold:** reach rates of tuned_fixed_n over the 40 calibration boundaries were 40/40 (1.000) at every candidate (3, 5, 8, 10, 12, 15 dB), so `choose_threshold` returned **("threshold", 15)**, the highest candidate. Frozen in `frozen_threshold.json` before any test-stream run, never changed afterwards.
- **Warning visible already here:** the median time to 15 dB was 100.0 ms for every class, i.e. at the metric's floor (15.13). The rule was applied as written; the floor was not used as a reason to change the metric after the fact.
- **Descriptive tables (calibration data, not results):** whole-stream NR from 1.015 s: tuned_fixed_n 39.64 ± 4.68 dB; the five fixed class μ̃ runs 39.24–40.02 dB. Segment NR by μ̃ used × true class varies by at most ≈ 1.2 dB across the five μ̃ values for any class (e.g. jackhammer segments 36.83–37.93 dB, siren 49.67–50.83 dB). true_class_n − tuned_fixed_n: mean +0.172 dB, median +0.161 dB over 50 segments (6 better by > 0.5 dB, 44 within, 0 worse). Plain tuned_fixed on the same streams: 4/10 completed, 24.31 dB.
- **Run set fixed for P11 (CLAUDE.md, committed b8f71ad before P11):** normalized main runs tuned_fixed (μ̃_global), one_shot, periodic (k = 3, hop 100 ms, delay 240), true_class, periodic_unsmoothed; normalized supporting runs periodic with delay 0 / 100 ms and hop 50 / 200 ms; plain-engine references reported separately: fixed_0.0059, plain_tuned_fixed (μ_global), plain_periodic (plain table). The main result is periodic − tuned_fixed on the normalized engine; the Phase 6 target (time to 15 dB, ≥ 3 of 5 classes) is judged against tuned_fixed. This replaces 15.11 decision 4 (plain μ_global as main baseline) and the five-run table of decision 6.6 (which included 0.0059): a disclosed revision made before the test runs.

### 15.20 Paths Feasibility Check (P10a) (December 1, 2026)

**Why it was run.** The test-stream result was expected to be small, so the user asked whether the simulated acoustic paths themselves leave room for noise awareness. A descriptive least-squares check (no FxLMS runs, no test streams) was run before P11. Executed by Claude Code (`paths_check.py`, `results/pipeline/p10a_paths_check/`); committed as **e15b5a6**.

- **Method:** for each path setup, fit the optimal (least-squares, Wiener) 128-tap control filter on 10 FIT clips per class (folds 1–8 calibration clips) and on all 50 pooled, then measure NR on 10 EVAL clips per class (the 50 tuning files; no FIT/EVAL overlap in files or recordings). Loss of the pooled filter = own-class NR − pooled NR (positive = pooled worse).
- **Setups:** *current* (the project's paths: P taps 12:1.0, 13:0.5, 14:0.2; S taps 5:1.0, 6:0.3); *band-pass* (P = 12 zeros + firwin(51, [100, 2500] Hz); S = 5 zeros + firwin(27, [200, 4000] Hz)); *causality-limited* (P taps moved to 3, 4, 5 so the primary path is shorter than the secondary path plus control; S unchanged).
- **Main testbed finding:** with the current paths the optimal filter cancels to **279–293 dB**, i.e. to float64 rounding. P and S are exactly invertible by one 128-tap filter, so the Wiener-optimal filter is the same for every noise type. On this testbed the best filter does not depend on the noise at all, so noise awareness can only change *how the filter adapts*, never *what it adapts to*.
- **Realistic-type setups (dB):**

| Class | Band-pass: own / pooled / loss | Causality-limited: own / pooled / loss |
|---|---|---|
| air_conditioner | 44.20 / 43.94 / +0.26 | 8.53 / 8.17 / +0.37 |
| engine_idling | 43.94 / 43.86 / +0.08 | 7.10 / 6.87 / +0.23 |
| jackhammer | 42.43 / 42.45 / −0.03 | 3.66 / 4.20 / −0.54 |
| siren | 35.34 / 40.65 / −5.32 | −5.17 / 3.72 / −8.89 |
| street_music | 44.78 / 44.28 / +0.50 | 11.73 / 9.88 / +1.85 |
| **mean** | **−0.90** | **−1.40** |

- **Reading:** a single pooled filter nearly matches the own-class filters (mean loss −0.90 / −1.40 dB; without siren +0.21 / +0.48 dB; largest loss +1.85 dB, street_music, causality-limited). The siren own-class filter generalizes worse than the pooled one in both setups (cause not measured; possibly FIT/EVAL siren clips differ more). Applying the **worst wrong-class filter costs 4–10 dB** for the four non-siren classes. So on these setups even filter selection (SFANC-style) would gain little over one pooled filter, but a wrong choice would be expensive.
- **Numerical note:** the pooled fit used a QR-reduced least-squares problem (memory). Against the direct fit: band-pass max |ΔNR| 4.2e-8 dB, causality-limited 1.9e-11 dB, current 9.9 dB (meaningless at ≈ 290 dB). The report's single "max |NR diff| 5.684 dB" line is the maximum over all setups and comes from the current setup.
- **Decision (user, December 1, 2026):** run the main test (P11) on the current setup as pre-registered; do not switch to realistic paths before the defense. Realistic paths are future work (the supervisor suggested refining the thesis after the defense if publishing).

### 15.21 Main Runs on the 19 Test Streams (P11) and Audit (December 2, 2026)

Executed once by Claude Code from prompt P11 (`run_main.py`, `results/pipeline/p11_main/`); audited against the raw files; committed as **5de341b**. Whole script 405.5 s. A dry run on synthetic streams (no test or calibration audio) found one fix before the real run: 5 untimed warm-up classifier calls (the first call had taken 14.4 s). No setting changed after any test-stream output.

**Checks:** 18/18 exact value checks (6 μ̃, 5 plain μ via `FrozenClassifier` and via the json, plain μ_global, frozen threshold); constants as in 15.13 plus DELTA; stream hashes vs manifest 19/19; d identical across the 6 engine calls 19/19; start-up identity of the 7 normalized runs 19/19 (plain pair 19/19 on the shorter overlap where a plain run diverged early); protected hashes 126/126.

**1. Divergence counts (streams of 19):** all 9 normalized runs **0/19**. Plain engine: fixed_0.0059 **3/19** (A_07, B_00, B_02); plain_tuned_fixed **6/19** (A_00, A_07, B_00, B_02, B_03, B_04); plain_periodic **12/19** (A_00, A_01, A_02, A_03, A_05, A_07, A_08, A_09, B_00, B_02, B_03, B_04).

**2. Main result (normalized engine, 19/19 streams, 73 segments): periodic − tuned_fixed = +0.142 dB mean per-segment NR** (median +0.162 dB; 11 segments better by > 0.5 dB, 59 within ±0.5 dB, 3 worse). Cluster-bootstrap 95% interval over streams (P12, descriptive): **[+0.006, +0.246] dB**.

**3. Main table (19/19 streams):**

| Run | Segment NR (73) | Transition (54) | Settled (54) | Whole-stream NR from 1.015 s, mean ± SD |
|---|---|---|---|---|
| tuned_fixed | 48.66 | 51.03 | 57.04 | 39.87 ± 8.47 |
| one_shot | 48.75 | 51.10 | 57.15 | 40.00 ± 8.40 |
| periodic | 48.80 | 51.13 | 57.31 | 39.97 ± 8.40 |
| true_class | 48.92 | 51.34 | 57.43 | 40.01 ± 8.41 |

Worse than ANC off: 0 of 2686 blocks for every run (worst 100 ms block ≈ 12.1–12.3 dB). Segment NR by true class (tuned_fixed / periodic / true_class): air_conditioner 49.97 / 50.06 / 50.17 (13 segments); engine_idling 49.82 / 49.97 / 50.11 (15); jackhammer 36.67 / 36.75 / 36.91 (17); siren 51.61 / 51.82 / 51.84 (16); street_music 58.84 / 59.04 / 59.17 (12).

**4. Phase 6 target (time to 15 dB, periodic vs tuned_fixed, 54 boundaries): NOT MET.** All 54 boundaries tied (0 wins, 0 losses); periodic won **0 of 5** classes. Both runs reached 15 dB at 54/54 boundaries; at **51** of them both times sat at the 100 ms floor (median 100.0 ms each). At every candidate threshold (3–15 dB) periodic wins 0 classes; at 3–12 dB all 54 boundaries are at the floor. On this engine and testbed the speed metric cannot separate the runs.

**5. Supporting comparisons (mean per-segment difference; 95% CI from P12; better/within/worse):**

| Comparison | Streams | Mean (dB) | 95% CI (dB) | B / W / W |
|---|---|---|---|---|
| true_class − tuned_fixed (oracle diagnostic) | 19 | +0.257 | [+0.136, +0.361] | 19 / 54 / 0 |
| periodic − one_shot | 19 | +0.046 | [−0.079, +0.179] | 5 / 66 / 2 |
| periodic_unsmoothed − tuned_fixed | 19 | +0.182 | [+0.059, +0.282] | 13 / 57 / 3 |
| periodic_delay0 − tuned_fixed | 19 | +0.144 | [+0.011, +0.249] | 12 / 58 / 3 |
| periodic_delay100 − tuned_fixed | 19 | +0.131 | [−0.004, +0.236] | 10 / 60 / 3 |
| periodic_hop50 − tuned_fixed | 19 | +0.168 | [+0.047, +0.270] | 13 / 57 / 3 |
| periodic_hop200 − tuned_fixed | 19 | +0.106 | [−0.039, +0.219] | 9 / 61 / 3 |
| periodic − fixed_0.0059 (engine effect) | 16 | +30.388 | [+25.258, +35.296] | 62 / 0 / 0 |
| plain_periodic − plain_tuned_fixed | 7 | +4.328 | [+0.563, +8.394] | 14 / 3 / 4 |

- **Oracle share:** periodic reaches ≈ 55% of the oracle's +0.257 dB.
- **Hop rule (13 / 14):** hop 50 ms had the highest mean (+0.168 dB, 0.026 dB above 100 ms); μ changes per stream 7.21 / 5.95 / 4.74 at hop 50 / 100 / 200 ms. Found on the test streams, not chosen in advance; the three intervals overlap; no test was made.
- **periodic − fixed_0.0059** (+30.39 dB, 5/5 classes won on speed) is the effect of the normalized engine against a plain fixed μ, not of the classifier.
- **Plain pair:** covers only 7 streams; plain_periodic diverged on 12/19 vs 6/19, so under 15.11 decision 6.7 it is **not claimed better**.
- **Early NR (first 500 ms; supporting only):** periodic 10, tuned_fixed 3, ties 41; periodic wins 4/5 classes; means 49.97 vs 49.85 dB.

**6. Plain_periodic's 12 divergences (P12 breakdown):** 6 occurred with a wrong-class μ in use (4 with the jackhammer μ in non-jackhammer segments: A_00, A_01, A_05, A_08; plus A_07 with the air_conditioner μ in an engine_idling segment and A_09 with the siren μ in a jackhammer segment); 4 with the correct class's μ (A_02, A_03, B_00, B_03); 2 at start-up before any μ change (B_02 sample 203, B_04 sample 474, the same samples as plain_tuned_fixed). So misclassification contributes, but the plain engine also diverges with the right μ.

**7. Classifier on the test streams (descriptive):** μ changes per stream 2–12 (mean 5.95). After start-up, periodic uses the true class's μ̃ for **68.9%** of samples (pooled 2,974,480 / 4,320,240; per stream 0.409–0.922). Timing (desktop CPU, one thread, after 5 warm-up calls, 9510 calls): median **10.29 ms**, p95 12.74, p99 14.72, max **71.58 ms**; **0.9%** of calls over the 15 ms budget (hop 200 run: p99 20.07 ms, 2.0% over, 1365 calls).

**Audit (planner):** recomputed from `runs.csv` and `divergences.csv`: whole-stream means, divergence counts, the pooled true-μ share and the plain_periodic breakdown; checked the run specs in `run_main.py` against the committed run set; checked `comparisons.json` against the report. Resting on the executor: the FxLMS runs and predictions themselves, the hashes, the d-identity and start-up checks, the timing.

### 15.22 Report Tables and Figures (P12, P12a) (December 2, 2026)

Executed by Claude Code (Sonnet 5.5 / High) from prompt P12 (`evaluate.py`, `results/report_assets/`); committed as **8449ff4**. Read-only on results: no simulation, no classifier, no engine import. 13 input files hashed before and after (13/13).

- **Gates: 55/55 PASS.** Every P11 number recomputed from the raw CSVs equals both the expected value and `comparisons.json` (floats to 1e-9, counts exactly).
- **Tables (CSV + Markdown):** T1 run summary; T2 comparisons with cluster-bootstrap 95% CIs (resampling streams; 10,000 resamples; `numpy.random.default_rng(12345)`; descriptive only); T3 per class (with the periodic true-μ share per class, rebuilt from `predictions.csv` and reproducing the pooled 0.6885 exactly); T4 threshold sweep; T5 divergences (+ the plain_periodic breakdown); T6 classifier timing by hop.
- **Per-class true-μ share (periodic):** air_conditioner 0.641, engine_idling 0.502, jackhammer 0.778, siren 0.718, street_music 0.779. Per-class periodic − tuned_fixed: +0.093, +0.145, +0.074, +0.206, +0.201 dB; oracle: +0.199, +0.290, +0.240, +0.230, +0.338 dB.
- **Figures (PNG 300 dpi + PDF; Okabe–Ito colours, greyscale-safe):** F1 per-segment differences (periodic and oracle, ±0.5 dB band); F2 per-class bars; F3 hop and delay sensitivity with CIs; F4 classifier timeline for stream A_06 (chosen by a fixed rule: the median per-stream true-μ share, 0.773); F5 divergence counts by engine; F6 timing percentiles vs the 15 ms budget (individual call times were not saved, so not a histogram); F7 P10a pooled-vs-own-class loss.
- **P12a:** F7 redrawn without the current-paths bars (their NR ≈ 280–293 dB is float noise); only F7 and its caption changed (other 29 files' times unchanged). Commit message suggested: "P12a: F7 without current-paths bars" (commit output not yet seen when V11 was written).
- **`numbers.json` (356 entries)** holds every number the report quotes, with units and source file. **Use it as the single source of numbers when writing the chapters.** `captions.md` holds factual captions; two fixes to apply by hand: "causal-limited" → "causality-limited" in F7; add the main CI lower bound (+0.006 dB) and the hop-200 timing tail to T2/T6 captions.
- **What F4 shows (planner reading, an estimate):** after each boundary the class in use switches ≈ 1 s late (the 1.0 s window must fill with the new sound, then 3 identical predictions are needed); inside segments, stray predictions are filtered out by smoothing. With 4 s segments, ≈ 1.1 s of lag per segment would give a true-μ share near 0.72, close to the measured 0.69, so most of the wrong-μ time is probably switching lag rather than misclassification. This is an estimate from one stream plus arithmetic, not a measured breakdown.

### 15.23 Answer to the Research Question (summary for the report)

1. **Stability:** with plain FxLMS, per-class step sizes tuned on 2 s clips are not safe on louder or longer audio (42/70 calibration runs diverged; 12/19 test streams for plain_periodic). Divergence follows μ × input power. Power normalization removes it completely (0 divergences in 70 calibration runs and 171 normalized test runs).
2. **Does the step size need to be noise-aware?** Once normalized, the five tuned class step sizes lie within a factor of 1.18 of each other and of the global value (tuning data). On the 19 test streams, the noise-aware periodic schedule gains **+0.14 dB** mean per-segment NR over one tuned step size (95% CI [+0.006, +0.246] dB), and even a perfect classifier (oracle) gains only **+0.26 dB**. Updating every 100 ms is not distinguishable from choosing once (+0.05 dB, CI includes 0). The Phase 6 speed target was not met (all ties, at the metric's 100 ms floor).
3. **Why so small:** on this testbed the optimal filter is the same for every noise type (exactly invertible paths, 15.20), so only adaptation dynamics can differ, and the normalized engine already adapts fast (mean segment NR ≈ 37–59 dB by class). On band-pass and causality-limited paths a single pooled filter also nearly matches class filters (≤ 1.85 dB), while a wrong-class filter costs 4–10 dB.
4. **Cost:** the classifier is cheap (median 10.3 ms per 100 ms hop on a desktop CPU, 1.89 MB), but ≈ 1% of calls exceed the 15 ms budget, and the 1.0 s context makes μ switching lag about 1 s behind each change of noise.
5. **Conclusion for budget ANC:** making the learning rate noise-aware buys very little once the update is power-normalized; the stability benefit comes from normalization, not from classification. Noise awareness is more likely to pay off when it selects the control filter or the operating mode (as commercial devices do), which needs testing on realistic or measured paths (future work).

---

## 16. Working Environment, Tooling and Repository State

This section records how the project is actually run, so a new session (or the write-up of the methodology) can pick up without rediscovering it.

### 16.1 Environment and standing rules

- **Project root:** `F:\Code\Python\anc_project` (Windows, PowerShell). **Conda environment `anc_env`**; interpreter `D:\Anaconda3\envs\anc_env\python.exe`.
- **A bare `python` in the agent's terminal resolves to the `base` environment** (`D:\Anaconda3\python.exe`, confirmed by screenshot); only the full-path interpreter returns `anc_env`. Standing rule at the top of every agent prompt: *"Always run Python as `D:\Anaconda3\envs\anc_env\python.exe` (for pip: that `python -m pip`). Never use bare `python` or `pip`. Do not install anything into base. Project root: `F:\Code\Python\anc_project`."* Earlier Phase 3 runs used the full path, so their results are not affected. An optional check that `base` is clean is `D:\Anaconda3\python.exe -m pip list` (look for optuna, librosa, scikit-learn); it was suggested but its result has not been reported.
- Windows specifics: multiprocessing code needs the `if __name__ == "__main__":` guard; `.pkl` and `.joblib` are only names — both are written/read with joblib.
- **Data and splits:** UrbanSound8K (metadata CSV with class and fold); 5 target classes; 4,929 clips; leak-free split folds 1–8 train / 9–10 test. The ANC simulation loads each clip with `librosa.load(sr=16000, duration=2.0)` (first 2 s at 16 kHz), N = 128. The μ-tuning files: K = 10 per category, `df[df["class"]==category].sample(n=10, random_state=42)` (the 50 files are listed in `study_stats.json`, `train_files`). The 2.0 s cap applies to μ tuning and classifier features; the test streams load the same way without the cap (first 4.0 s, Section 15.9). The μ-tuning files come from all folds (7 of 50 in folds 9–10).
- **Do not run `optuna_tuner.py` or `run_optimization()`:** they overwrite `results/optuna/optimal_params.json`, `study_stats.json`, `trials_history.csv` and the plots. A backup of `results/optuna/` is at `F:\Code\Python\optuna_backup_P03` (outside the project).

### 16.2 Agent workflow, models and prompt conventions

**Current workflow (from November 27, 2026):**
- A Claude chat is the **planner/auditor** (design decisions with the user, prompts, audits against raw files, documents). **Claude Code in VS Code** is the **executor**; it reads `CLAUDE.md` (project root) at the start of each session. One bounded task per session. The user commits manually after the audit.
- Every prompt states the **model and effort** and carries a **prompt ID** in its first line (new tasks P03, P04, …; follow-ups P02a, …). Issued: P01 (stream inspection, done), P02 (stream build, done), P03 (global μ tuning, done and audited). Next: P04 (`pipeline.py`, Opus 5.5 / High). *(v11: P04–P12a since issued; see the list below.)*
- No usage credits, so Fable models are not an option. Recommended: Sonnet 5.5 / Medium for streams, plots, tables, tests and small fixes; Opus 5.5 / High for writing or reviewing `pipeline.py`; for a hard bug, Opus 5.5 one effort step above High.

**Prompts issued since V10 (v11):** P04 `pipeline.py` (Opus 5.5 / High), P05 `stream_metrics.py` (Opus 5.5 / High), P06 calibration streams, P07 calibration run (stopped), P07a stability diagnostic, P08 `nfxlms.py`, P09 normalized tuning, P10 calibration with NFxLMS, P10a paths check, P11 main runs, P12 `evaluate.py` (Sonnet 5.5 / High), P12a F7 fix (Sonnet 5.5 / Low). Every report was audited against the raw files before the commit; what rested on the executor is recorded in each Section 15 entry.

**Earlier workflow (Antigravity; history):**

- **Coding agent:** Antigravity. Models: Gemini 3.8 Flash (high effort, extended quota) for mechanical work; Claude Sonnet 4.6 Thinking / Opus 4.6 Thinking (limited weekly quota — about 50% left on November 22) reserved for the hard parts, above all `pipeline.py`. For a self-contained problem confined to a few files, the text files can be uploaded to Gemini web / Google AI Studio (a stronger model); such a session can write code but cannot run it on the audio or models, so the result is tested locally. Candidate upload set for `pipeline.py`: `baseline_fxlms.py`, `extract_window_features.py`, `classifier_runtime.py`, `models/final/classifier_config.json`, `models/windowed/feature_columns.json`, `results/optuna/optimal_params.json`, and Sections 4.4/9 of this document. Do not upload models or audio.
- **If a model's quota runs out mid-task:** switch the model in the same chat and send a short resume message (inventory what exists, check for a still-running Python process, check cached files are complete, resume from the first incomplete stage, do not redo finished work). Nothing is lost because work lives in the project folder.
- **Prompt conventions that worked (keep using):** self-contained prompt; environment rule first; a Step 0 safety step (git commit or backup) before editing validated code; "do not modify existing files, write new files only"; "report printed output, not descriptions"; "list other inconsistencies, don't fix them"; "before finishing, list every file you created and confirm each exists"; a final-report length cap; model selection on folds 1–8 only. Sonnet/Opus Thinking for code that edits validated code or has subtle correctness risks; Flash for diagnostics, metrics and tables.
- **`pipeline.py` plan:** Opus 5.5 / High writes it together with its tests (constant μ reproduces the baseline output exactly on 2.0 s input; the weight vector is unchanged across a μ swap; hop sweep last); the code is reviewed before its results are used. Design decisions are settled (Section 15.11). Do not move scripts into subfolders: they import each other from the root (`from baseline_fxlms import run_fxlms`, `from extract_features import …`).
- **Standing preferences of the user for assistants:** prompts delivered one at a time (or each separately), ready to paste; agent prompts do **not** use the "write the code yourself / use AI as a tutor" framing (removed from this document in v7); plain-language explanations when asked; agent reports must be combed through carefully against raw files; thesis decisions (classifier family, context length, hop) are the user's — present options with evidence. The header's spelling of the supervisor's name was left unchanged at the user's instruction.

### 16.3 Repository state (as of November 28, 2026; v11 update at the end of this subsection, December 2, 2026)

- **Project root scripts:** `baseline_fxlms.py`, `classifier.py`, `extract_features.py`, `evaluate_confusion_matrix.py`, `isolate_experiments.py`, `optuna_tuner.py`, `generate_architecture_diagram.py`, `generate_phase4_plots.py`, `diagnose_per_file.py`, `diagnose_feature_parity.py`, `extract_window_features.py`, `window_eval_baseline.py` (+ `window_eval_baseline_v1.py` backup of the buggy version), `window_model_comparison.py`, `window_extra_metrics.py`, `window_rf_constrained.py`, `window_seed_variance.py`, `window_rf_small.py`, `run_feature_audit.py`, `check_feature_columns.py`, `classifier_runtime.py`, `test_classifier_runtime.py`; **empty placeholders:** `pipeline.py`, `evaluate.py`. Phase 3 scratch files (`optuna_tuner_old.py`, `verify_targeted.py`, `run_small_config_comparison.py`, test output folders) are in `temp/`.
- **`features/`:** `mfcc_features.csv` (3.9 MB), `windowed_C0.5_H100.csv` (62.5 MB), `windowed_C1.0_H100.csv` (42.7 MB), `windowed_C2.0_H100.csv` (3.8 MB), `temp/mfcc_features_augmented.csv` (58 MB). All are under GitHub's 100 MB per-file limit; the windowed CSVs are regenerable (extraction took 535 s / 406 s / ~300 s).
- **`models/`:** `classifier.pkl` and `label_encoder.pkl` (the Phase 4 originals, never modified); `windowed/` (24 `.joblib` models + `feature_columns.json`); `final/` (the frozen HGBC and its config, Section 15.5).
- **`results/`:** `baseline/baseline_summary.json`; `optuna/` (`optimal_params.json`, `optimal_params_backup.json` — byte-identical, because the refactor was not meant to change results and the full tuner has not been rerun —, `per_file_diagnostic.csv/.txt`, `plots/` with 25 PNGs: `mu_vs_attenuation_*`, `mu_vs_convergence_*`, `opt_history_*`, `pareto_*`, `slice_*` for the 5 categories); `plots/` (e.g., `architecture_diagram.png`, `jackhammer_baseline_waveform.png`); `windowed/` (`baseline_transfer_eval.*` — invalid, superseded —, `baseline_transfer_v2.csv/.txt`, `feature_parity.txt`, `feature_order_audit.txt`, `skipped_clips_audit.txt`, `model_comparison.csv/.txt`, `extra_metrics_C1.0.csv/.txt`, `rf_constrained.csv/.txt`, `seed_variance.csv/.txt`, `rf_small.csv/.txt`).
- **Added on November 27:** `CLAUDE.md`, `inspect_stream_inputs.py` (committed and pushed with V8 as commit c4a4546; V7 deleted in the same commit); `build_streams.py`, `check_streams.py`, `stream_utils.py`, `stream_diagnostic.py`, `streams/` (Section 15.9). Commit commands for the P02 files, with `.gitignore`, `CLAUDE.md` and `classifier_config.json` changes, were given after `git status` showed the expected list; the commit and push output had not been shown when v9 was written.
- **Also in the root (not listed before v10):** `verify_all_stability.py` (do not cite, 15.7 row 27) and `verify_audio.py` (not reviewed).
- **Added on November 27 (P03):** `tune_global_mu.py` and `results/optuna_global/` (10 files, Section 15.10). The user's listing also shows an empty `results/pipeline/` folder and `temp/SUPERSEDED.pdf`. Backup of `results/optuna/` outside the project: `F:\Code\Python\optuna_backup_P03`.
- **Git (as reported by the user):** commit fec45cb was pushed; V9 and the updated `CLAUDE.md` were committed; for P03, `git status -uall` showed exactly the 11 expected untracked files and commit commands were given (commit output not yet shown).
- **Pending:** a working `pipeline.py` / `evaluate.py` (empty placeholders).

**v11 update (December 2, 2026).** Commits since V10 (all pushed to github.com/Jameu-Git/ANC_PROJECT): 5560ce6 (V10 + `CLAUDE.md`), 41aee60 (P04), b3f83f8 (P05), 49ae9a9 (P06 + `CLAUDE.md`), 767840a (P07 stopped, P07a, P08), 4d64d99 (P09), 142c493 (P10), e15b5a6 (P10a), b8f71ad (`CLAUDE.md` with the P11 run set), 5de341b (P11), 8449ff4 (P12); P12a pending confirmation.
- **New root scripts:** `pipeline.py`, `test_pipeline.py`, `stream_metrics.py`, `test_stream_metrics.py`, `build_calibration_streams.py`, `check_calibration_streams.py`, `calibrate.py` (P07, stopped), `stability_diagnostic.py`, `nfxlms.py`, `test_nfxlms.py`, `tune_nfxlms.py`, `calibrate_n.py`, `paths_check.py`, `run_main.py`, `evaluate.py` (no longer a placeholder).
- **New result folders:** `results/pipeline/` (`p04_tests/`, `p05_tests/`, `p07_calibration_stopped/`, `p07a_stability/`, `p08_nfxlms_tests/`, `p10_calibration_n/`, `p10a_paths_check/`, `p11_main/`), `results/optuna_nfxlms/` (μ̃ table, global μ̃, trials, 18 plots), `results/report_assets/` (tables, figures, `numbers.json`, `captions.md`, logs), `streams_calib/` (the `.npz` files are ignored by git).
- **Supervisor summary:** a progress summary for the supervisor (Claude Doc "FYDP Progress Summary", December 1) with the GitHub link; the supervisor gave no concrete decision, only the advice to refine the thesis after the defense if publishing.
- **Protected-file hashes** grew from 64 (P03) to 126 files (P11); every run since P03 checked them before and after (all PASS).

### 16.4 Model inventory and git hygiene

`models/windowed/` holds **24 models, 660.95 MB in total (693,059,749 bytes)** (MB = bytes/1024²), none deleted so far:

| Family | C=0.5 | C=1.0 | C=2.0 |
|---|---|---|---|
| ExtraTrees (100 trees) | 257.53 MB | 125.39 MB | 22.51 MB |
| Random Forest (100 trees) | 88.62 MB | 45.94 MB | 8.64 MB |
| SVM-RBF | 7.46 MB | 3.78 MB | 1.07 MB |
| HGBC | 1.89 MB | 1.89 MB | 1.87 MB |
| Logistic regression | ≈0.006 MB | ≈0.006 MB | ≈0.006 MB |

Plus `RFc_*` (constrained RFs at C=1.0): 27.98 MB (20_5), 20.01 MB (20_10), 15.04 MB (20_5_ms0.3), 14.60 MB (12_5), 8.84 MB (12_20); and `RFsmall_*` (C=1.0, < 3 MB): 2.39, 2.34, 2.02, 1.13 MB.

- **Git state:** before the fix, `.gitignore` ignored the whole `models/` directory (line 17) and `git ls-files models` was empty, so no model had been committed and `models/final/` could not be tracked. **On November 27, 2026 the user reported the `.gitignore` as fixed**, following the proposal below. The file was shown: it ignores `__pycache__/`, `*.py[cod]`, `.vscode/`, `data/UrbanSound8K/audio/`, `features/temp/`, `results/temp/`, `features/windowed_*.csv` (the regenerable windowed CSVs), `models/classifier.pkl`, `models/label_encoder.pkl`, `models/windowed/*.joblib`, with `!models/final/`. Not ignored (so tracked): `models/windowed/feature_columns.json`, `models/final/*`, and the root `temp/` folder. The `git check-ignore` / `git ls-files models` verification output has not been reported.
- **Proposed `.gitignore` lines (replace the `models/` line; reported as applied):**
  ```
  models/classifier.pkl
  models/label_encoder.pkl
  models/windowed/*.joblib
  !models/final/
  ```
- **v9:** the P01 `git ls-files models` output listed only the two `models/final/` files and `models/windowed/feature_columns.json` (tracked on purpose; `FrozenClassifier` reads it). The user then reported adding `streams/*.npz` and `streams/*.wav` to `.gitignore`; the rest of `streams/` is meant to be tracked.
- **Cautions:** ignoring a file does not untrack it (check `git ls-files models` and `git log --all -- models` before pushing); `ET_C0.5` (257.53 MB) and `ET_C1.0` (125.39 MB) exceed GitHub's 100 MB file limit and must never be committed; keep an out-of-git backup of `models/classifier.pkl` (the Phase 4 deliverable); `models/final/` (≈2 MB) is small enough to track for reproducibility.

### 16.5 Reference values and conventions

**μ lookup table (`results/optuna/optimal_params.json`, N = 128, 10 training files per category, 100 trials, μ ceiling 0.50):**

| Category | Optimal μ (full precision) | Batch-avg attenuation (post-hoc) | Batch-avg convergence | Selection branch |
|---|---|---|---|---|
| air_conditioner | 0.03402584646976291 | 14.0595 dB | 177.04 ms | max attenuation with convergence ≤ 200 ms |
| engine_idling | 0.014035680695928343 | 13.2868 dB | 190.39 ms | max attenuation with convergence ≤ 200 ms |
| jackhammer | 0.06245446210070417 | 17.5469 dB | 96.05 ms | max attenuation with convergence ≤ 200 ms |
| siren | 0.02751804496272084 | 13.0587 dB | 209.31 ms | min convergence (no trial met the threshold) |
| street_music | 0.0032197691575725365 | 7.0161 dB | 298.18 ms | min convergence (no trial met the threshold) |

μ ratios relevant to misclassification cost: siren / street_music ≈ 8.5×; air_conditioner / street_music ≈ 10.6×; jackhammer / air_conditioner ≈ 1.84×.

**Tuned global μ (P03, `results/optuna_global/global_mu.json`):** 0.016242004498666092 (trial 92, fallback branch); on the 50 tuning files 11.8996 dB post-hoc (11.6298 dB search-time), 258.39 ms, 1 diverged file (Section 15.10).

**Normalized step sizes (P09, `results/optuna_nfxlms/optimal_params_n.json` and `global_mu_n.json`; NFxLMS, δ = 1.28 × 10⁻⁴, N = 128, μ̃ range 10⁻⁴ to 1.0):** air_conditioner 0.16598161435678999; engine_idling 0.17822060104691761; jackhammer 0.19542367311863307; siren 0.18458564742235703; street_music 0.18029132161525183; **global 0.1788101219120661** (main baseline and start-up step size since v11). All selected under the ≤ 200 ms constraint; max/min of the class values 1.18.

**Frozen speed threshold (P10, `results/pipeline/p10_calibration_n/frozen_threshold.json`):** 15 dB, from ("threshold", 15).

**Main results (P11; full precision in `results/report_assets/numbers.json`):** periodic − tuned_fixed +0.14179529 dB mean per-segment NR (median +0.16175; 11 / 59 / 3; 95% CI +0.00569 to +0.24638); true_class − tuned_fixed +0.25683 dB; periodic − one_shot +0.04648 dB; divergences normalized 0/19 every run, fixed_0.0059 3/19, plain_tuned_fixed 6/19, plain_periodic 12/19; pooled true-μ share 0.68850; classifier median 10.29 ms (0.9% over 15 ms).

**Stream conventions:** 16 kHz float32 on librosa's nominal [−1, 1] scale (not clipped; a few clips exceed 1); 64,000-sample segments, 800-sample equal-power crossfade, segment step 63,200; boundary = crossfade midpoint (samples ≥ boundary belong to the new class); a window is pure only if wholly inside one segment's pure region; mixed windows take the class of their last sample.

**Conventions to state in the thesis:** sizes in MB = bytes/1024² (Windows Explorer), with decimal equivalents when helpful (frozen HGBC 1,979,720 B = 1.89 MB = 1.98 MB decimal; RF_C1.0 48,176,081 B = 45.94 MB = 48.18 MB decimal); all timings are desktop-CPU, single-window, median of ≥ 200 repetitions, dominated by per-call overhead (not embedded figures); accuracy is window-level unless "clip-level" is stated; report mean ± std over seeds (ddof = 1 unless stated); class order and label mapping 0 air_conditioner, 1 engine_idling, 2 jackhammer, 3 siren, 4 street_music; feature order means-first for all windowed models and interleaved for the Phase 4 model (always go through `FrozenClassifier`).

---

*Document generated: April 2026. Updated: July 2026 — architecture decisions (Sections 4.3–4.4, 14) added following the FxLMS-vs-VSS-FxLMS and filter-length discussions. Updated: August 2026 (v3) — Phase 2 closed out with full debugging history; Phase 3 iteration history (single-file → multi-file batch → multi-objective tuning), the jackhammer generalization/divergence finding, and open diagnostic questions added (Section 15); Phase 4 status, Random Forest rationale, 80%-accuracy-checkpoint rationale, and deferred data-augmentation ordering logged (Sections 13, 14, 15). Updated: August 2026 (v4) — Phase 4 closed out: leak-free-split baseline results, confusion-matrix diagnosis, the bundled augmentation+feature-set attempt, and the controlled 4-configuration ablation study fully logged (Section 15.3); air_conditioner's residual confusion documented as an accepted, investigated limitation feeding into Phase 6 (Section 15.4); new write-up guidance added distinguishing forthright fact-reporting from proportionate emphasis, so negative/limiting findings are always defensible on request without being overrepresented in the narrative (Section 13, Section 14). Updated: August 2026 (v5) — Section 6's real-world motivation generalized from a single named device (QCY HT15) to the broader "budget ANC earbuds" category, with a precisely-scoped claim distinguishing ANC parameter selection (still manual/fixed-mode at this tier) from voice-call ML branding (e.g., "AI-Enhanced ENC"), following a web-search fact-check; an evidentiary-caution note added against citing unverified device-internal specifics at defense (Section 6, Section 14). Updated: November 2026 (v6) — Wording pass only: the repeated "report honestly" / "honest(ly)" phrasing throughout Sections 7, 9, 10, 13, 14, and 15.4 was varied into plainer, less formulaic language (e.g., "state plainly," "be upfront about," "disclose") so the document doesn't read as templated AI phrasing at defense. No facts, decisions, numbers, or structure were changed — this is a pure rewording pass. Updated: November 2026 (v7) — Phase 3 closed out: per-file diagnostic showed the siren/street_music fallback selections are batch-mean artifacts (with a real 2/10 non-convergence on street_music), the redundant recomputation in `optuna_tuner.py` was removed with numbers verified unchanged, and the search-time vs post-hoc attenuation definitions were documented (Sections 9, 10, 13, 14, 15.2, 15.4). New Phase 4b (windowed classifier and model-family comparison) added because the Phase 4 classifier was trained on clip-level features while Phase 5 classifies every 50–100 ms (Sections 4.4, 9, 10, 13, 14); non-stationary test streams added as a Phase 5 prerequisite. Updated: November 26, 2026 (v8) — Phase 4b executed and closed: window extraction at C = 0.5 / 1.0 / 2.0 s with a 100 ms hop (feature parity with Phase 4 verified bit-for-bit), corrected transfer of the Phase 4 model (the first-reported 36–39% was a feature-column-order bug; true 71.9 / 78.0 / 80.1%), five-family model comparison with CV and held-out results, controlled latency and size measurements, constrained and small Random Forests, seed-variance study, and the user's decision to freeze **HGBC at C = 1.0 s / H = 100 ms** (`models/final/`, `FrozenClassifier`, 5 passing tests). New Sections 15.4–15.7 (Phase 4b log, freeze, stream-builder specification, retracted claims table) and Section 16 (environment, agent workflow, repository state, model inventory, reference values); the old open-issues list is now Section 15.8 (previously 15.4; references in older changelog entries above still say 15.4). Sections 2, 4.4, 7, 8, 9, 10, 12, 13, 14 updated. Supervisor header unchanged. Updated: November 27, 2026 (v9) — new workflow (Claude chat as planner/auditor, Claude Code as executor, prompt IDs, model choices); P01 inspection and P02 build of 19 non-stationary test streams logged with the user's decisions, validation results, classifier diagnostic, detection lag and audit scope (new Section 15.9); outdated claims added to 15.7; open issues updated (15.8); Sections 2, 4.4, 8, 9, 10, 13, 14, 15.5, 15.6 and 16 updated. Updated: November 28, 2026 (v10) — P03 tuned a single global μ (0.016242004498666092, fallback branch) as the main fixed-μ baseline, audited against the raw files with protected-file hashes unchanged (new Section 15.10, including the divergence-vs-μ and 1000 ms penalty findings and plot provenance); all Phase 5 pipeline design decisions settled with the user (new Section 15.11: reference-signal input, 15 ms delay, start-up μ, baselines, true-class run, divergence handling, per-segment noise reduction, calibrated speed measure and Phase 6 target, smoothing, hop sweep, order of work); 15.7 rows 26–28; open issues updated (15.8 items 9, 11, 12, 13, 19, 20; new items 22–25); Sections 2, 4.4, 9, 10, 13, 14 and 16 updated. Supervisor header unchanged. Updated: December 2, 2026 (v11) — full update after the pipeline and the evaluation: P04 `pipeline.py` (15.12), P05 `stream_metrics.py` (15.13), P06 calibration streams (15.14), P07 false stop and P07a stability diagnostic (15.15), the engine revision to power-normalized FxLMS and P08 (15.16), P09 normalized step-size tuning (15.17), the evaluation-study reframing "Option A" (15.18), P10 calibration and the frozen 15 dB threshold plus the P11 run set (15.19), P10a paths feasibility check (15.20), P11 main runs and audit (15.21), P12/P12a report tables and figures (15.22) and a one-page answer to the research question (15.23). Sections 1, 2, 3 (new contribution statement; V10 statement kept as history), 4 (notes on 4.1, 4.3, 4.4), 5 (new 5.1), 6 (caution on device figures), 7 (gap status), 8, 9 (Phases 5–7), 10 (Phase 5 met, Phase 6 not met), 12, 13 (new 13.0 framing notes), 14 (14 new decisions), 15.7 (rows 29–37), 15.8 (status and items 26–34) and 16 updated. Supervisor header unchanged. Upload this file at the start of any future chat session to restore full project context.*
