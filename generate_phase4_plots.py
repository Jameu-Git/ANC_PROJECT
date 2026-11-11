"""
generate_phase4_plots.py
------------------------
Generates publication-ready thesis figures:
1. `classifier_report_table.png` (Precision, Recall, F1-Score Table)
2. `classifier_learning_curve.png` (Convergence / Learning Curve across n_estimators)
"""

import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

FEATURE_CSV = os.path.join("features", "mfcc_features.csv")
PLOT_DIR = os.path.join("results", "plots")
REPORT_PATH = os.path.join(PLOT_DIR, "classifier_report_table.png")
CURVE_PATH = os.path.join(PLOT_DIR, "classifier_learning_curve.png")


def main():
    if not os.path.exists(FEATURE_CSV):
        print(f"Error: Could not find feature CSV at {FEATURE_CSV}.")
        print("Please run extract_features.py first!")
        return

    print("=" * 70)
    print("GENERATING THESIS PLOTS (REPORT TABLE & CONVERGENCE CURVE)")
    print("=" * 70)

    df = pd.read_csv(FEATURE_CSV)
    label_encoder = LabelEncoder()
    df["label"] = label_encoder.fit_transform(df["class"])
    class_names = label_encoder.classes_
    feature_cols = [c for c in df.columns if c.startswith("mfcc_")]

    train_df = df[df["fold"].isin(range(1, 9))]
    test_df = df[df["fold"].isin([9, 10])]

    X_train, y_train = train_df[feature_cols], train_df["label"]
    X_test, y_test = test_df[feature_cols], test_df["label"]

    os.makedirs(PLOT_DIR, exist_ok=True)

    # -------------------------------------------------------------
    # 1. GENERATE VISUAL CLASSIFICATION REPORT TABLE
    # -------------------------------------------------------------
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    total_support = len(y_test)
    acc_score = accuracy_score(y_test, y_pred)

    report_dict = classification_report(
        y_test,
        y_pred,
        target_names=[c.replace("_", " ").title() for c in class_names],
        output_dict=True,
    )

    row_headers = []
    cell_text = []

    # Category rows
    for cls_name in class_names:
        formatted_name = cls_name.replace("_", " ").title()
        metrics = report_dict[formatted_name]
        row_headers.append(formatted_name)
        cell_text.append(
            [
                f"{metrics['precision']:.3f}",
                f"{metrics['recall']:.3f}",
                f"{metrics['f1-score']:.3f}",
                f"{int(metrics['support'])}",
            ]
        )

    # Overall Accuracy row
    row_headers.append("Overall Accuracy")
    cell_text.append(["-", "-", f"{acc_score:.3f}", f"{total_support}"])

    # Macro Average row
    macro_m = report_dict["macro avg"]
    row_headers.append("Macro Average")
    cell_text.append(
        [
            f"{macro_m['precision']:.3f}",
            f"{macro_m['recall']:.3f}",
            f"{macro_m['f1-score']:.3f}",
            f"{int(macro_m['support'])}",
        ]
    )

    # Weighted Average row
    weighted_m = report_dict["weighted avg"]
    row_headers.append("Weighted Average")
    cell_text.append(
        [
            f"{weighted_m['precision']:.3f}",
            f"{weighted_m['recall']:.3f}",
            f"{weighted_m['f1-score']:.3f}",
            f"{int(weighted_m['support'])}",
        ]
    )

    col_labels = ["Precision", "Recall", "F1-Score", "Support"]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.axis("tight")
    ax.axis("off")

    table = ax.table(
        cellText=cell_text,
        rowLabels=row_headers,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)

    # Styling colors
    header_color = "#1B365D"  # Deep Navy
    summary_bg = "#E9ECEF"    # Light Gray
    alt_row_bg = "#F8F9FA"    # Soft Zebra Striping

    for (r, c), cell in table.get_celld().items():
        cell.set_linewidth(0.8)
        # Header Row
        if r == 0:
            cell.set_facecolor(header_color)
            cell.set_text_props(color="white", fontweight="bold")
        # Row Labels
        elif c == -1:
            if r > len(class_names):
                cell.set_facecolor(summary_bg)
                cell.set_text_props(fontweight="bold")
            else:
                cell.set_facecolor("#FFFFFF" if r % 2 != 0 else alt_row_bg)
                cell.set_text_props(fontweight="bold")
        # Data Cells
        else:
            if r > len(class_names):
                cell.set_facecolor(summary_bg)
                cell.set_text_props(fontweight="bold")
            else:
                cell.set_facecolor("#FFFFFF" if r % 2 != 0 else alt_row_bg)

    plt.title(
        "Noise Classifier Performance Metrics",
        fontsize=13,
        pad=12,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(REPORT_PATH, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [✓] Classification Report Table saved to : {REPORT_PATH}")

    # -------------------------------------------------------------
    # 2. GENERATE LEARNING / CONVERGENCE CURVE (Trees vs. Accuracy)
    # -------------------------------------------------------------
    tree_range = range(1, 101, 2)
    train_accs = []
    test_accs = []

    print(
        "  [+] Computing model convergence across n_estimators (1 to 100 trees)..."
    )
    for n in tree_range:
        rf = RandomForestClassifier(n_estimators=n, random_state=42, n_jobs=-1)
        rf.fit(X_train, y_train)
        train_accs.append(accuracy_score(y_train, rf.predict(X_train)) * 100)
        test_accs.append(accuracy_score(y_test, rf.predict(X_test)) * 100)

    plt.figure(figsize=(8, 5))
    plt.plot(
        list(tree_range),
        train_accs,
        label="Train Accuracy (Folds 1–8)",
        color="#1f77b4",
        linewidth=2,
    )
    plt.plot(
        list(tree_range),
        test_accs,
        label="Test Accuracy (Folds 9–10)",
        color="#ff7f0e",
        linewidth=2,
        linestyle="--",
    )
    plt.xlabel("Number of Decision Trees (n_estimators)", fontsize=11)
    plt.ylabel("Accuracy (%)", fontsize=11)
    plt.title(
        "Random Forest Convergence & Learning Curve",
        fontsize=12,
        pad=15,
        fontweight="bold",
    )
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right", fontsize=10)
    plt.tight_layout()
    plt.savefig(CURVE_PATH, dpi=300)
    plt.close()
    print(f"  [✓] Convergence / Learning Curve saved to : {CURVE_PATH}")

    print("=" * 70)
    print("[✓] ALL THESIS PLOTS GENERATED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    main()