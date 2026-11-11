"""
generate_architecture_diagram.py
--------------------------------
Generates a detailed, thesis-ready system architecture diagram for the
Two-Timescale Noise-Aware Adaptive ANC Engine (Section 3.1).
Saves output to: results/plots/architecture_diagram.png
"""

import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches

PLOT_DIR = os.path.join("results", "plots")
PLOT_PATH = os.path.join(PLOT_DIR, "architecture_diagram.png")


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)

    fig, ax = plt.subplots(figsize=(14, 9.5))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 9.5)
    ax.axis("off")

    # Title
    ax.text(
        7.0,
        9.1,
        "Two-Timescale Noise-Aware Adaptive ANC System Architecture",
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
        color="#1B365D",
    )

    # =========================================================================
    # 1. FAST ADAPTATION LOOP (Per-Sample DSP Rate - 16 kHz)
    # =========================================================================
    fast_box = patches.FancyBboxPatch(
        (0.4, 3.8),
        13.2,
        4.9,
        boxstyle="round,pad=0.2",
        linewidth=2,
        edgecolor="#1f77b4",
        facecolor="#e1f5fe",
        alpha=0.4,
    )
    ax.add_patch(fast_box)
    ax.text(
        0.7,
        8.4,
        "Timescale 1: Fast Adaptive Filtering Loop (Per-Sample Rate @ 16 kHz)",
        fontsize=11,
        fontweight="bold",
        color="#0277bd",
    )

    # Nodes in Fast Loop
    # Reference Signal x(n)
    ax.text(
        1.2,
        6.2,
        "Ref Noise\nx(n)",
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.4", fc="#ffffff", ec="#333333", lw=1.5
        ),
        fontsize=9,
        fontweight="bold",
    )

    # Primary Path P(z)
    ax.text(
        4.0,
        7.5,
        "Primary Acoustic Path\nP(z)",
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="square,pad=0.5", fc="#ffffff", ec="#333333", lw=1.2
        ),
        fontsize=9,
        fontweight="bold",
    )

    # Adaptive Filter W(z)
    ax.text(
        4.0,
        6.2,
        "Adaptive Control Filter\nW(z)",
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="square,pad=0.5", fc="#ffffff", ec="#0277bd", lw=2
        ),
        fontsize=9,
        fontweight="bold",
    )

    # Secondary Path S(z)
    ax.text(
        6.8,
        6.2,
        "Secondary Path\nS(z)",
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="square,pad=0.5", fc="#ffffff", ec="#333333", lw=1.2
        ),
        fontsize=9,
        fontweight="bold",
    )

    # Summing Junction (Acoustic Superposition)
    sum_circle = plt.Circle(
        (9.5, 6.2), 0.35, color="#ffffff", ec="#333333", lw=2
    )
    ax.add_patch(sum_circle)
    ax.text(
        9.5,
        6.2,
        "Σ",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
    )
    ax.text(9.1, 6.4, "+", fontsize=10, fontweight="bold")
    ax.text(9.5, 5.6, "-", fontsize=12, fontweight="bold")

    # Error Sensor e(n)
    ax.text(
        12.2,
        6.2,
        "Error Mic\ne(n)",
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.4", fc="#ffffff", ec="#d32f2f", lw=1.5
        ),
        fontsize=9,
        fontweight="bold",
    )

    # Estimated Secondary Path S^(z)
    ax.text(
        4.0,
        4.7,
        "Plant Estimate Model\nŜ(z)",
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="square,pad=0.5", fc="#ffffff", ec="#555555", lw=1.2
        ),
        fontsize=9,
    )

    # FxLMS Weight Adaptation Block
    ax.text(
        8.0,
        4.7,
        "FxLMS Weight Update Block\nw(n+1) = w(n) + μ(t) · e(n) · x'(n)",
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.5", fc="#ffffff", ec="#0277bd", lw=2
        ),
        fontsize=9.5,
        fontweight="bold",
    )

    # Fast Loop Arrows
    ax.annotate(
        "",
        xy=(3.1, 7.5),
        xytext=(2.0, 6.2),
        arrowprops=dict(arrowstyle="->", lw=1.5, color="#333333"),
    )
    ax.annotate(
        "",
        xy=(3.1, 6.2),
        xytext=(1.9, 6.2),
        arrowprops=dict(arrowstyle="->", lw=1.5, color="#333333"),
    )
    ax.annotate(
        "",
        xy=(3.1, 4.7),
        xytext=(2.0, 6.2),
        arrowprops=dict(arrowstyle="->", lw=1.5, color="#333333"),
    )

    ax.annotate(
        "",
        xy=(9.15, 6.2),
        xytext=(4.9, 7.5),
        arrowprops=dict(
            arrowstyle="->",
            lw=1.5,
            color="#333333",
            connectionstyle="arc3,rad=-0.2",
        ),
    )
    ax.text(7.0, 7.4, "Desired d(n)", fontsize=8, fontweight="bold")

    ax.annotate(
        "",
        xy=(5.9, 6.2),
        xytext=(4.9, 6.2),
        arrowprops=dict(arrowstyle="->", lw=1.5, color="#333333"),
    )
    ax.annotate(
        "",
        xy=(9.15, 6.2),
        xytext=(7.7, 6.2),
        arrowprops=dict(arrowstyle="->", lw=1.5, color="#333333"),
    )
    ax.text(8.3, 6.4, "Anti-Noise y'(n)", fontsize=8)

    ax.annotate(
        "",
        xy=(11.5, 6.2),
        xytext=(9.85, 6.2),
        arrowprops=dict(arrowstyle="->", lw=2, color="#d32f2f"),
    )

    # Feedback e(n) to weight update (Fixed: arrowstyle="-" instead of "none")
    ax.annotate(
        "",
        xy=(10.5, 4.7),
        xytext=(10.5, 6.2),
        arrowprops=dict(arrowstyle="-", lw=1.5, color="#333333"),
    )
    ax.annotate(
        "",
        xy=(10.0, 4.7),
        xytext=(10.5, 4.7),
        arrowprops=dict(arrowstyle="->", lw=1.5, color="#333333"),
    )

    # Filtered ref x'(n) to weight update
    ax.annotate(
        "",
        xy=(6.0, 4.7),
        xytext=(4.9, 4.7),
        arrowprops=dict(arrowstyle="->", lw=1.5, color="#333333"),
    )
    ax.text(5.4, 4.9, "x'(n)", fontsize=8.5, fontweight="bold")

    # Weight feedback loop W(z)
    ax.annotate(
        "",
        xy=(4.0, 5.6),
        xytext=(8.0, 4.1),
        arrowprops=dict(
            arrowstyle="->",
            lw=1.5,
            color="#0277bd",
            connectionstyle="arc3,rad=0.3",
        ),
    )
    ax.text(
        5.8,
        3.95,
        "Updated Weights w(n+1)",
        fontsize=8.5,
        fontweight="bold",
        color="#0277bd",
    )

    # =========================================================================
    # 2. SLOW RECLASSIFICATION LOOP (~50-150 ms Cadence)
    # =========================================================================
    slow_box = patches.FancyBboxPatch(
        (0.4, 0.4),
        13.2,
        3.0,
        boxstyle="round,pad=0.2",
        linewidth=2,
        edgecolor="#fbc02d",
        facecolor="#fff9c4",
        alpha=0.4,
    )
    ax.add_patch(slow_box)
    ax.text(
        0.7,
        3.1,
        "Timescale 2: Slow Reclassification & Control Loop (~50–150 ms Cadence)",
        fontsize=11,
        fontweight="bold",
        color="#f57f17",
    )

    # Audio Buffer
    ax.text(
        1.8,
        1.6,
        "Sliding Audio Buffer\n(50–150 ms Window @ 16kHz)",
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.4", fc="#ffffff", ec="#fbc02d", lw=1.5
        ),
        fontsize=8.5,
        fontweight="bold",
    )

    # Feature Extractor
    ax.text(
        5.2,
        1.6,
        "Feature Extraction Engine\n• 40 MFCC Means\n• 40 MFCC Stds\n[80-dim Feature Vector]",
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.5", fc="#ffffff", ec="#fbc02d", lw=1.5
        ),
        fontsize=8.5,
    )

    # Random Forest
    ax.text(
        8.8,
        1.6,
        "Random Forest Classifier\n→ Predicted Class Ĉ",
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.5", fc="#ffffff", ec="#fbc02d", lw=1.5
        ),
        fontsize=8.5,
    )

    # Optuna Table Lookup
    ax.text(
        12.0,
        1.6,
        "Offline Optuna\nμ Lookup Table\n[AC, ENG, JACK,\n SIR, MUS] → μ_opt",
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.4", fc="#ffffff", ec="#d32f2f", lw=1.5
        ),
        fontsize=8.5,
        fontweight="bold",
    )

    # Slow Loop Flow Arrows
    ax.annotate(
        "",
        xy=(1.8, 2.3),
        xytext=(1.2, 5.5),
        arrowprops=dict(
            arrowstyle="->", lw=1.5, linestyle="--", color="#555555"
        ),
    )
    ax.annotate(
        "",
        xy=(3.8, 1.6),
        xytext=(3.1, 1.6),
        arrowprops=dict(arrowstyle="->", lw=1.5, color="#555555"),
    )
    ax.annotate(
        "",
        xy=(7.4, 1.6),
        xytext=(6.6, 1.6),
        arrowprops=dict(arrowstyle="->", lw=1.5, color="#555555"),
    )
    ax.annotate(
        "",
        xy=(10.9, 1.6),
        xytext=(10.2, 1.6),
        arrowprops=dict(arrowstyle="->", lw=1.5, color="#555555"),
    )

    # =========================================================================
    # 3. DYNAMIC STEP-SIZE HOT-SWAP INJECTION
    # =========================================================================
    ax.annotate(
        "",
        xy=(8.0, 4.0),
        xytext=(12.0, 2.5),
        arrowprops=dict(
            arrowstyle="->",
            lw=2.5,
            color="#d32f2f",
            connectionstyle="arc3,rad=-0.2",
        ),
    )
    ax.text(
        10.9,
        3.5,
        "Hot-Swap Dynamic Step-Size μ(t)\n(Modulates adaptation rate;\nfilter weights w(n) remain intact)",
        ha="center",
        va="center",
        fontsize=9,
        fontweight="bold",
        color="#d32f2f",
        bbox=dict(
            boxstyle="round,pad=0.4", fc="#ffffff", ec="#d32f2f", lw=1.5
        ),
    )

    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=300, bbox_inches="tight")
    plt.close()

    print("=" * 70)
    print(
        f"[✓] Detailed System Architecture schematic generated -> {PLOT_PATH}"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()