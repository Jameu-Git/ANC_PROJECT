# FYDP Thesis Reference Document
**Preserved State — November 2026 (v6)**
**For: Md. Al Jameu Islam (0242310005101499) & Tasmia Islam (0242310005101493)**
**Supervisor: Md. Aynul Hasan Nahid | Daffodil International University, Dept. of CSE**
**Course: CSE499 — Final Year Design Project (FYDP)**

---

## 1. Thesis Title

**Machine Learning–Assisted Parameter Tuning for Adaptive ANC: A Simulation-Based Evaluation**

---

## 2. Project Summary

This project investigates whether machine-learning–assisted parameter tuning can improve the performance of adaptive Active Noise Cancellation (ANC) algorithms in a controlled simulation environment.

The core implementation:
- A classical **Filtered-x Least Mean Squares (FxLMS)** algorithm as the adaptive ANC engine — chosen over Variable Step-Size FxLMS (VSS-FxLMS) after explicit evaluation; see Section 4.3
- An **Optuna** hyperparameter optimizer to automatically tune the step-size parameter (μ), and optionally filter length (N), per noise category
- A **lightweight noise classifier** (MFCC features + Random Forest) that identifies incoming noise type
- A **two-timescale architecture**: FxLMS runs a fast, per-sample adaptation loop; the classifier runs a slower, periodic reclassification loop (~50–100ms) that hot-swaps μ into the running filter as the acoustic environment changes — see Section 4.4
- Evaluation using **UrbanSound8K** dataset (traffic, sirens, crowds, etc.)
- Performance measured via MSE convergence, convergence time, noise reduction in dB, and switching-transient behavior at reclassification boundaries

---

## 3. Current Novelty Statement

> *"This work proposes a two-timescale, noise-aware ML parameter selection pipeline that periodically reclassifies the acoustic environment (~50–100ms) and dynamically re-assigns category-optimized FxLMS step-size parameters in real time — preserving continuous sample-level adaptation while tracking non-stationary environments — using a lightweight, interpretable, non-neural approach distinct from both SFANC's frozen-filter lookup and VSS-FxLMS's hand-crafted heuristic adaptation."*

**Honest novelty score: ~3.5–4 / 5** (with the classifier + periodic reclassification pipeline included).

Important: the periodic-reclassification layer **strengthens** this existing contribution — it is not a second, independent novelty pillar. Do not present it as a separate pillar in the abstract or introduction.

Without the classifier (Optuna-on-FxLMS only): **2.5 / 5** — incremental, not novel.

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

### 4.2 Why This Is Distinct from VSS-FxLMS

Variable Step-Size FxLMS methods use fixed mathematical heuristics (e.g., error-squared functions) to adjust μ continuously, every sample. They still require manual tuning of the heuristic's own parameters and lack data-driven adaptability. This project uses a data-driven ML optimizer (Optuna) to derive μ from actual acoustic data patterns, rather than a hand-crafted formula.

This project uses **FxLMS, not VSS-FxLMS**, as the underlying engine. See Section 4.3 for why VSS-FxLMS was seriously considered as an upgrade path and rejected.

### 4.3 Architecture Decision: Why FxLMS Was Kept Over VSS-FxLMS

VSS-FxLMS (continuous, per-sample heuristic step-size adaptation) was seriously considered as an upgrade to the ANC engine, since it would remove the "static once picked" criticism of Optuna-only μ tuning. It was rejected for three reasons, given this project's "improved alternative for budget earbuds" framing:

1. **Computational mismatch** — VSS-FxLMS evaluates a heuristic function every audio sample, on top of FxLMS's existing per-sample update. This directly undercuts the "lightweight, interpretable alternative for resource-constrained systems" claim (Section 13).
2. **Doesn't match real premium devices either** — Sony and Apple, the actual premium tier this project is positioned against, do not run continuous per-sample heuristic adaptation. They use periodic reclassification (Sony ~50ms, Apple ~110–130ms; see Section 6.1). VSS-FxLMS chases classical adaptive-filter literature, not what "premium" actually means in this market.
3. **Timeline and defense risk** — a new adaptation law means new stability bounds, a higher-dimensional Optuna search, and more code to defend from scratch at a title defense, for a payoff that isn't clearly worth it given the above.

**Decision:** keep classical FxLMS as the adaptive engine. Use the classifier + Optuna-tuned μ pipeline, made periodic (Section 4.4), to close the adaptivity gap instead.

### 4.4 The Two-Timescale Architecture

The original pipeline design (Phase 5) classified the acoustic environment once, on the opening 0.5–1s window, and held μ fixed for the rest of the file. This is a real limitation: it cannot track a noise environment that changes mid-file, and it makes the ML pipeline's contribution "static once picked" — the same criticism leveled at plain Optuna-on-FxLMS in Section 4.2.

**The fix:** run two loops at different timescales, matching the pattern real premium devices actually use (Section 6.1).

- **Fast loop (unchanged, Phase 2):** FxLMS itself. Primary/secondary path filters, per-sample coefficient update. This is the control, exactly as originally planned.
- **Slow loop (new):** every ~50–100ms, extract MFCC features from the current window, classify, look up the optimal μ for that category, and hot-swap it into the running FxLMS filter. The filter's weight vector is untouched by this — only the step size for future updates changes, so the swap is computationally free and doesn't reset learned state.

**Why ~50–100ms:** this matches Sony's ~50ms and Apple's ~110–130ms context-update cadence (Section 6.1), so it's defensible as approximating what premium tiers actually do. Treat it as a hyperparameter to sweep (e.g., 50 / 100 / 200ms), not a proven-optimal value — see Phase 5/6.

**Computational cost stays low:** MFCC extraction is the same technique embedded wake-word detectors run continuously on microcontroller-class hardware, and Random Forest inference is just tree traversal (microseconds). Running that every 50–100ms is far cheaper than evaluating a VSS heuristic on every single audio sample.

**Framing note:** this strengthens Gap #2 (Section 7) — it is not a second, independent novelty pillar. It's what makes the classifier's output matter continuously through a file, rather than only at t=0.

**Open tension flagged during Phase 3 (see Section 15):** some categories' robust (multi-file-stable) μ values converge slower than this ~50–100ms cadence (e.g., observed batch-average convergence times of 175–300ms for air_conditioner and street_music during Phase 3 batch tuning). Whether this is acceptable (FxLMS simply continues adapting across multiple reclassification hops rather than fully settling within one) or needs architectural reconsideration is an open question to resolve before Phase 5/6 write-up — see Section 15, Open Issues.

---

## 5. Gap Analysis Table (Updated)

| Existing Approach | Identified Gap | This Project's Solution |
|---|---|---|
| Traditional Fixed-Step FxLMS | Static μ fails under changing noise environments | Replaces static μ with a dynamically assigned, category-optimized μ |
| End-to-End Deep Learning ANC (e.g., Deep ANC 2021) | Heavy neural networks, computationally expensive, not suitable for embedded systems | Lightweight approach: FxLMS DSP loop preserved, external ML optimizer for μ only |
| Mathematical VSS-FxLMS (MDPI 2025) | Still requires manual tuning of heuristic boundaries, not data-driven; and even where data-driven, evaluates a heuristic every audio sample | Data-driven Optuna framework finds optimal μ from actual noise data, updated periodically (~50–100ms) rather than continuously — see Section 4.3 |
| SFANC / CNN-based selective filter (Shi et al. 2021) | Selects entire frozen filter banks — no runtime adaptation, poor on unseen noise | Selects only μ, keeping FxLMS fully adaptive; graceful degradation on unseen noise |
| This project's own original design (one-shot classification) | Classified once at file start, froze μ for the whole file — could not track non-stationary acoustic environments within a stream | Periodic reclassification (~50–100ms hop) hot-swaps μ throughout playback — mirrors Sony/Apple's real-world cadence (Section 4.4, Section 6.1) |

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

---

## 7. Proposed Gaps to Address (From Discussion)

### Gap #1 — Multi-Parameter Simultaneous Tuning (RECOMMENDED, WITH CAVEAT)
Tune both μ (step-size) AND filter length (N) simultaneously using Optuna's multi-objective search, per noise category, for offline analysis and the Gap #5 Pareto plot.

**Important caveat:** N is structural, not a hot-swappable scalar like μ — changing N mid-stream requires truncating or zero-padding the filter's weight vector, which discards learned state and creates a switching-transient confound in the live pipeline (it becomes impossible to tell whether a post-switch performance dip is from misclassification or from filter resizing). Therefore:
- Optuna searches N per category for **offline reporting/analysis only**.
- The live Phase 5 pipeline uses a **single fixed N** — set to **N_live = max(N across all categories)** — for the entire run. Only μ hot-swaps during live playback.
- Before building the full μ+N joint search, check whether the simulated primary/secondary path is the same across all noise categories (it likely is, since the path represents mic/speaker/room geometry, not the noise signal). If so, expect N to vary little by category — this is a legitimate null result worth stating plainly rather than treating as a failure, and it still feeds the Pareto plot.

**Status: deferred.** As of Phase 3 (see Section 15), N was temporarily set aside (fixed at 128) to prioritize getting a stable, generalizable μ per category first. Revisit once the μ-tuning pipeline (single-file vs. multi-file batch, see Section 15) is finalized.

### Gap #2 — Noise-Type-Aware μ Selection with Periodic Reclassification (CORE NOVELTY)
The primary contribution. Classify incoming noise category on a hopping window (~50–100ms) throughout playback — not just once at file start — and hot-swap the pre-optimized μ from a lookup table into the running FxLMS filter as the environment changes. Distinct from SFANC (Section 4.1) and from VSS-FxLMS (Sections 4.2–4.3). Implementation: MFCC features + Random Forest classifier, re-run periodically + Optuna-derived μ table.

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
| ML Classifier | scikit-learn (Random Forest) |
| Hyperparameter Optimization | Optuna |
| Dataset | UrbanSound8K (free, pre-labeled, 10 noise categories) |
| ANC Algorithm | FxLMS (custom implementation) |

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

### Phase 3 — Optuna μ (and Optional N) Tuning Per Category (Weeks 2–3) — 🔶 IN PROGRESS
- Write `optuna_tuner.py`: for each noise category, run 100 trials (μ-only) or 200–300 trials (μ+N joint search), minimizing MSE convergence time
- Run for minimum 4–5 categories (siren, engine idling, jackhammer, street music, air conditioner)
- If tuning N jointly: this is an **offline/analysis-only** search — output feeds Section 7 (Gap #1) and the Gap #5 Pareto plot, not the live pipeline directly
- Output: μ lookup table, e.g. `{"siren": 0.0042, "jackhammer": 0.0031, ...}`; if N was jointly tuned, also record N per category for reporting, and separately compute `N_live = max(N across all categories)` for use in Phase 5
- **Status: working multi-file, multi-objective pipeline in place; two open diagnostic questions remain (siren/street_music convergence-constraint failures) before numbers are finalized. Set aside as-is on [1 day before Phase 1 evaluation] to begin Phase 4. See Section 15 for full iteration history and Section 15 Open Issues for what's still outstanding.**

### Phase 4 — Noise Classifier (Weeks 3–4) — ✅ COMPLETE
- Write `classifier.py`: extract 40 MFCC coefficients (mean + std = 80-dim feature vector) per file using librosa
- Train Random Forest on 80/20 split
- Target accuracy: >80% on held-out test set (a **minimum checkpoint, not a ceiling** — see Section 15 for full reasoning on why 80% specifically)
- Save model with joblib
- **Recommended internal ordering (see Section 15):** (1) extract MFCC features, (2) train/validate/test RF and confirm ≥80% checkpoint, (3) save the model, (4) only then apply data augmentation and compare before/after accuracy, (5) keep whichever version performs better feeding into Phase 5.
- Data augmentation (pitch shift, time stretch, background noise at low SNR, small time-shift/crop) deliberately deferred to the end of this phase — see Section 15 for reasoning.
- **Status: closed out.** Leak-free fold split (Folds 1–8 train, 9–10 test) confirmed with 80.22% held-out accuracy on the 80-dim MFCC baseline, clearing the Section 10 checkpoint. A confusion matrix surfaced one weak class (air_conditioner); a controlled ablation study (4 configurations: 80-dim baseline, 88-dim + spectral texture, 240-dim + delta/delta-delta, 240-dim + regularized RF) was run to investigate. The 80-dim baseline outperformed every augmented/expanded alternative on overall accuracy (81.41% on the ablation's unaugmented re-split) and was retained as the final Phase 4 model. Full details, numbers, and write-up framing guidance in Section 15.3 and Section 13.

### Phase 5 — Two-Timescale Pipeline Integration (Week 4)
- Write `pipeline.py` implementing the two-loop design:
  - **Fast loop:** FxLMS running continuously at `N_live` (fixed filter length for the whole run)
  - **Slow loop:** every ~50–100ms, extract MFCC from the current window, classify, look up μ, hot-swap μ into the running FxLMS filter (filter weights persist across the swap — only step size changes)
- Run the same file through the fixed-μ baseline and the original one-shot-classification design in parallel, for comparison
- Sweep the reclassification hop size (e.g., 50ms / 100ms / 200ms) as a small additional experiment
- Three result sets per file: fixed-μ baseline, one-shot ML-assisted (original design), periodic ML-assisted (updated design)

### Phase 6 — Evaluation (Week 5)
- Plot 1: Side-by-side MSE convergence curves per noise category
- Plot 2: Bar chart — convergence time, all methods, all categories
- Plot 3: Bar chart — noise reduction in dB, all methods
- Plot 4: Misclassification cost test — what happens when the wrong μ is assigned; extended to also isolate **switching-transient cost** (the performance dip immediately after a reclassification event, separated from misclassification itself)
- Plot 5 (new): μ-over-time trajectory — shows μ hot-swapping live as a file plays through multiple acoustic environments
- Plot 6 (new, if Gap #1 pursued): convergence–stability Pareto front across μ and N (Gap #5)
- Generalization test: tune on N categories, test on unseen category with fallback μ
- State plainly whether N varied meaningfully by category (Section 7, Gap #1) and whether periodic reclassification measurably outperformed one-shot classification, or whether switching overhead offset the gains

### Phase 7 — Write-Up (Week 6+)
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
| Phase 3 | Different categories produce meaningfully different optimal μ values; if N was jointly tuned, check (and state plainly) whether N varies meaningfully by category or converges to similar values across categories | 🔶 Partially met — μ values do vary meaningfully by category (Section 15); N-tuning deferred (Section 7, Gap #1); two categories' convergence-constraint results still need diagnostic confirmation before being called final |
| Phase 4 | Classifier accuracy >80% on held-out test set | ✅ Met — 80.22% (production model), 81.41% (ablation baseline re-split); see Section 15.3 |
| Phase 5 | Periodic pipeline runs end-to-end without errors; μ hot-swaps correctly during playback without resetting filter weights; at least one hop-size value tested | Not yet started |
| Phase 6 | ML-tuned μ converges faster than fixed μ on at least 3 of 5 categories; periodic reclassification is compared against the original one-shot design, and the result (improvement or null) is stated as it actually came out | Not yet started |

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

**Key principle:** Write every line of code yourself. Use Claude as a tutor to explain concepts and debug errors — not to generate code you cannot defend at your title defense.

---

## 12. Key References (From Proposal + Discussion)

1. Zhang & Wang (2021). Deep ANC: A deep learning approach to active noise control. *Neural Networks.*
2. Luo, Shi & Gan (2022). A Hybrid SFANC-FxNLMS Algorithm for Active Noise Control Based on Deep Learning. *IEEE Signal Processing Letters.* — **Most directly related prior work**
3. Ferrer, de Diego & Gonzalez (2026). Low-Complexity Machine Learning Models for Active Noise Control in Nonlinear Systems. *IEEE Open Journal of Signal Processing.*
4. MDPI (2025). Variable Step-Size FxLMS Algorithm Based on Cooperative Coupling of Double Nonlinear Functions. *Symmetry.*
5. Shi et al. (2021). Selective Fixed-filter Active Noise Control Based on Convolutional Neural Network. *Signal Processing.* — **SFANC baseline to differentiate from**
6. Meta-learning based SFANC System with ResNet Classifier (April 2025). arXiv:2504.19173 — **Most recent SFANC work**

---

## 13. Important Framing Notes for the Paper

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
- **Random Forest choice (Phase 4)** — be ready to explain this was chosen for consistency with the "lightweight, interpretable, non-neural" framing (Section 13, Section 4.3) and because the 5-class MFCC task didn't need a heavier model (e.g., XGBoost) to hit the accuracy target, not because alternatives were shown to underperform. See Section 15 for the full reasoning if pressed at defense.
- **80% classifier accuracy is a floor, not a ceiling** — be ready to explain why it was set there (Section 15): the classifier is a supporting component feeding into an already error-tolerant, self-correcting FxLMS loop (Section 4.1), not the thesis's core contribution.
- **The Phase 4 feature/augmentation ablation study (Section 15.3)** is worth reporting as evidence of rigor: air_conditioner recall stayed in a narrow 50–54% band across four independent configurations (baseline MFCCs, added spectral-texture features, added delta/delta-delta features, augmented training data), and every added complexity slightly *underperformed* the simple 80-dim baseline. Frame this as a systematic, ruled-out investigation that justified keeping the simpler model — not as a confession that the classifier "can't" distinguish a class. The correct framing verb is "we investigated X, ruled out Y and Z, and retained the simpler model because it performed best and matched the project's lightweight framing" — not "our classifier struggles with X."
- **On transparency vs. how much airtime a finding gets** — this thesis's whole approach (see Section 10's recurring emphasis on stating results as they are, and the μ-generalization lesson in Section 15.2/15.3) is to never hide or misrepresent a real finding, especially anything a committee member could ask to see reproduced. But *disclosing the fact* and *how much emphasis/space it occupies in the write-up* are two different decisions. The underlying numbers and methodology should always be reportable and defensible on request. In the actual write-up, however: lead with the strong, passing numbers and the correct methodology; state a negative/limiting finding in one or two confident, forward-looking sentences (what was investigated, what was ruled out, what it fed into next — e.g., Phase 6's misclassification-cost analysis); then move on. Don't let a single weak class or an unresolved diagnostic question become a subsection of its own or dominate a section's word count. This applies to future findings too (e.g., the still-open Phase 3 siren/street_music convergence question, Section 15.3) — resolve them and state the outcome plainly, but keep them proportionate to their actual importance in the overall contribution.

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
| Use Random Forest (not XGBoost or other boosted/neural models) for the Phase 4 classifier | Consistency with the project's stated "lightweight, interpretable, non-neural" framing (Section 13); RF inference is trivial at the ~50–100ms reclassification cadence claimed in Section 4.4; the 5-class MFCC task is a modest tabular problem unlikely to need a heavier model to hit the accuracy target; RF feature importances are easier to explain at defense than boosted-tree internals | Section 15 |
| Set Phase 4 classifier accuracy checkpoint at >80%, not maximized toward ~100% | Classifier accuracy is a supporting metric, not the thesis's core novelty; FxLMS's self-correcting adaptivity (Section 4.1) makes misclassification recoverable rather than catastrophic (unlike SFANC), so the risk profile of a sub-100% classifier differs from a standalone classification thesis; 80% is meaningfully above chance level (20% for 5 classes) and realistic given acoustic overlap between some categories (e.g., engine_idling vs air_conditioner); time is better spent on Phase 5 integration than marginal classifier gains | Section 15 |
| Defer data augmentation to the end of Phase 4, after baseline classifier training | Augmentation is meant to measurably improve an already-trained classifier, not be built in blind; training the plain-MFCC baseline first gives a clean before/after accuracy comparison and de-risks Phase 5 by getting a working, saved model in place early | Section 15 |
| Retain the original 80-dim MFCC feature set (mean+std) and drop augmentation, spectral-texture features, and delta/delta-delta features for the final Phase 4 classifier | A controlled ablation study (Section 15.3) testing 4 configurations against the same leak-free fold split showed every added feature set and augmentation strategy performed equal to or worse than the simple 80-dim baseline, both overall and specifically for the weakest class (air_conditioner). The 80-dim model was fastest, simplest, best- or tied-best-performing on every class, and most consistent with the project's "lightweight, interpretable" framing (Section 13) | Section 15.3 |
| State negative/limiting findings plainly but proportionately — never hide a real result, but control how much emphasis it receives in the write-up | Undergraduate thesis defenses reward demonstrated rigor (running controlled experiments, ruling out causes systematically) far more than they penalize a plainly stated limitation; but dwelling on a weak result at length can misrepresent its actual importance relative to the project's core contribution. Facts must always be reproducible/defensible on request; emphasis and framing are a separate, legitimate editorial decision | Section 13 |
| Generalize real-world motivation from a single named device (QCY HT15) to the broader "budget ANC earbuds" category, and precisely scope the "no ML" claim | A web-search check surfaced marketing claims of "AI-Enhanced ENC" on the HT15 and similar devices. Investigation clarified this ML branding applies to voice-call noise suppression (isolating the wearer's voice), a separate subsystem from ANC parameter selection — the actual gap this thesis targets. The claim was narrowed accordingly and unverifiable internal-architecture specifics (chipset names, neural-network type) were excluded as non-defensible at title defense | Section 6 |

*Add new rows here as further decisions are made in future sessions.*

---

## 15. Implementation Progress Log (Phases 2–4)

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

**Open issue carried into Phase 4 (see 15.4 Open Issues below):** siren and street_music never produced a trial meeting the 200ms convergence constraint across all 100 trials. Not yet diagnosed whether this reflects (a) a genuine per-category property (these noise types are structurally harder for FxLMS to track quickly even with a well-chosen conservative μ), or (b) an artifact of batch-averaging, where one persistently slow/non-converging file among the 10 per category drags the batch average past the threshold regardless of μ, masking what the other 9 files actually look like. A per-file diagnostic breakdown (individual convergence status/time for each of the 10 training files, at the finally-selected μ) was proposed as the next step but had not been run as of the 1-day-before-Phase-1-evaluation checkpoint.

**Decision at the 1-day-before-evaluation checkpoint:** proceed to Phase 4 with Phase 3 left in this intermediate state, rather than delay classifier work to fully resolve the siren/street_music question. Justification: the Phase 3 pipeline already demonstrates meaningfully different, more-generalizable μ per category and directly documents (and fixes) a real instability finding (jackhammer), which satisfies the spirit of the Section 10 checkpoint even though final numbers for two categories are not yet fully explained. Phase 4 (classifier training) is independent of the exact μ values in the lookup table, so it does not need Phase 3 fully closed to begin.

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

### 15.4 Open Issues (carry forward to next session)

1. **Diagnose siren/street_music convergence-constraint failures.** Add a per-file printout for the finally-selected μ in each category — for each of the K=10 training files, print converged-or-not and convergence time individually, not just the batch average. Determine whether this is a batch-averaging artifact (one bad file skewing the average) or a genuine structural finding (these categories are just slower to converge). Either outcome is reportable, but which one it is changes how Phase 3 gets described in the thesis and whether the `MAX_ACCEPTABLE_CONVERGENCE_MS` constraint or the metric itself needs adjusting.
2. **Redundant recomputation in `optuna_tuner.py`.** After `study.optimize()` finishes and `best_trial` is selected, the script re-runs all K training files through `run_fxlms` a second time to get "final" attenuation/convergence numbers — but since `run_fxlms` is deterministic, these will exactly match what's already stored in `best_trial.user_attrs`. This doubles runtime for no new information at production scale (100 trials × 10 files × 5 categories = 5,000 simulations already). Can be simplified by reading directly from the best trial's stored attributes.
3. **`air_conditioner` and `siren` landed on an identical optimal μ** (0.032166937677973885) in Iteration 2 (the 20-trial/5-file verification run). Likely a TPE-sampler startup-phase coincidence given the shared seed, not a real bug, but worth a quick sanity check if it recurs in the full-scale rerun.
4. **Filter length (N) tuning remains deferred** (Gap #1, Section 7) — revisit once the μ-tuning pipeline above is finalized.
5. ~~Phase 4 data augmentation~~ — **Resolved.** Augmentation was carried out, along with an expanded feature-set investigation (spectral texture, delta/delta-delta), and a controlled ablation study (Section 15.3) showed none of it improved on the original 80-dim baseline. The 80-dim baseline was retained as the final Phase 4 model. See Section 13 for how to frame this finding in the write-up (state it plainly, but proportionately).
6. **air_conditioner's residual ~50% recall is an accepted, documented limitation**, not something to keep chasing with further feature engineering (four independent configurations all landed in the same 50–54% band — see Section 15.3). Worth carrying forward as a specific, concrete scenario for Phase 6's misclassification-cost analysis (Plot 4): what does it cost in dB/convergence when an air_conditioner segment gets assigned jackhammer's or street_music's μ instead of its own?

---

*Document generated: April 2026. Updated: July 2026 — architecture decisions (Sections 4.3–4.4, 14) added following the FxLMS-vs-VSS-FxLMS and filter-length discussions. Updated: August 2026 (v3) — Phase 2 closed out with full debugging history; Phase 3 iteration history (single-file → multi-file batch → multi-objective tuning), the jackhammer generalization/divergence finding, and open diagnostic questions added (Section 15); Phase 4 status, Random Forest rationale, 80%-accuracy-checkpoint rationale, and deferred data-augmentation ordering logged (Sections 13, 14, 15). Updated: August 2026 (v4) — Phase 4 closed out: leak-free-split baseline results, confusion-matrix diagnosis, the bundled augmentation+feature-set attempt, and the controlled 4-configuration ablation study fully logged (Section 15.3); air_conditioner's residual confusion documented as an accepted, investigated limitation feeding into Phase 6 (Section 15.4); new write-up guidance added distinguishing forthright fact-reporting from proportionate emphasis, so negative/limiting findings are always defensible on request without being overrepresented in the narrative (Section 13, Section 14). Updated: August 2026 (v5) — Section 6's real-world motivation generalized from a single named device (QCY HT15) to the broader "budget ANC earbuds" category, with a precisely-scoped claim distinguishing ANC parameter selection (still manual/fixed-mode at this tier) from voice-call ML branding (e.g., "AI-Enhanced ENC"), following a web-search fact-check; an evidentiary-caution note added against citing unverified device-internal specifics at defense (Section 6, Section 14). Updated: November 2026 (v6) — Wording pass only: the repeated "report honestly" / "honest(ly)" phrasing throughout Sections 7, 9, 10, 13, 14, and 15.4 was varied into plainer, less formulaic language (e.g., "state plainly," "be upfront about," "disclose") so the document doesn't read as templated AI phrasing at defense. No facts, decisions, numbers, or structure were changed — this is a pure rewording pass. Upload this file at the start of any future chat session to restore full project context.*
