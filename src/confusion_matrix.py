import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix

from src.config import (
    CLASS_NAMES,
    NUM_CLASSES,
    METRICS_DIR,
    PLOTS_DIR
)


# ==============================
# Input File
# ==============================

PREDICTIONS_PATH = (
    METRICS_DIR /
    "baseline_test_predictions.csv"
)


# ==============================
# Load Saved Test Predictions
# ==============================

def load_test_predictions():

    if not PREDICTIONS_PATH.exists():

        raise FileNotFoundError(
            f"Predictions file not found: "
            f"{PREDICTIONS_PATH}\n"
            "Complete Step 15 first."
        )

    predictions_df = pd.read_csv(
        PREDICTIONS_PATH
    )

    required_columns = [
        "Image Index",
        "Actual Class ID",
        "Predicted Class ID"
    ]

    for column in required_columns:

        if column not in predictions_df.columns:

            raise ValueError(
                f"Missing column: {column}"
            )

    assert len(predictions_df) == 10000

    assert predictions_df[
        "Image Index"
    ].is_unique

    assert predictions_df[
        required_columns
    ].notna().all().all()

    labels = predictions_df[
        "Actual Class ID"
    ].to_numpy()

    predictions = predictions_df[
        "Predicted Class ID"
    ].to_numpy()

    assert np.isin(
        labels,
        np.arange(NUM_CLASSES)
    ).all()

    assert np.isin(
        predictions,
        np.arange(NUM_CLASSES)
    ).all()

    labels = labels.astype(np.int64)

    predictions = predictions.astype(np.int64)

    print("\nTEST PREDICTIONS LOADED")
    print("-" * 50)

    print(
        f"Total Images: "
        f"{len(predictions_df):,}"
    )

    return labels, predictions


# ==============================
# Generate Raw Confusion Matrix
# ==============================

def generate_confusion_matrix(
    labels,
    predictions
):

    matrix = confusion_matrix(
        labels,
        predictions,
        labels=list(range(NUM_CLASSES))
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    )

    matrix_df.index.name = "Actual Class"

    save_path = (
        METRICS_DIR /
        "baseline_confusion_matrix.csv"
    )

    matrix_df.to_csv(save_path)

    print("\nRAW CONFUSION MATRIX")
    print("=" * 80)

    print(matrix_df.to_string())

    print(f"\nMatrix saved: {save_path}")

    return matrix


# ==============================
# Verify Confusion Matrix
# ==============================

def verify_confusion_matrix(
    matrix,
    labels,
    predictions
):

    assert matrix.shape == (
        NUM_CLASSES,
        NUM_CLASSES
    )

    assert matrix.sum() == len(labels)

    assert np.all(
        matrix.sum(axis=1) == 1000
    )

    correct_predictions = int(
        np.trace(matrix)
    )

    incorrect_predictions = int(
        matrix.sum() - correct_predictions
    )

    assert correct_predictions == int(
        np.sum(labels == predictions)
    )

    assert incorrect_predictions == int(
        np.sum(labels != predictions)
    )

    accuracy = (
        correct_predictions
        / matrix.sum()
        * 100
    )

    print("\nCONFUSION MATRIX VERIFICATION")
    print("-" * 50)

    print(f"Matrix Shape: {matrix.shape}")

    print(f"Total Images: {matrix.sum():,}")

    print(
        f"Correct Predictions: "
        f"{correct_predictions:,}"
    )

    print(
        f"Incorrect Predictions: "
        f"{incorrect_predictions:,}"
    )

    print(
        f"Calculated Accuracy: "
        f"{accuracy:.2f}%"
    )

    print("Confusion matrix verified successfully!")

    return (
        correct_predictions,
        incorrect_predictions,
        accuracy
    )


# ==============================
# Normalize Confusion Matrix
# ==============================

def normalize_confusion_matrix(matrix):

    row_totals = matrix.sum(
        axis=1,
        keepdims=True
    )

    normalized_matrix = np.divide(
        matrix,
        row_totals,
        out=np.zeros_like(
            matrix,
            dtype=float
        ),
        where=row_totals != 0
    ) * 100

    assert np.allclose(
        normalized_matrix.sum(axis=1),
        100.0
    )

    normalized_df = pd.DataFrame(
        normalized_matrix,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    )

    normalized_df.index.name = (
        "Actual Class"
    )

    save_path = (
        METRICS_DIR /
        "baseline_normalized_confusion_matrix.csv"
    )

    normalized_df.to_csv(
        save_path,
        float_format="%.4f"
    )

    print(
        f"\nNormalized matrix saved: "
        f"{save_path}"
    )

    return normalized_matrix


# ==============================
# Plot Raw Confusion Matrix
# ==============================

def plot_confusion_matrix(
    matrix,
    accuracy
):

    fig, ax = plt.subplots(
        figsize=(13, 10)
    )

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={
            "label": "Number of Images"
        },
        square=True,
        ax=ax
    )

    ax.set_title(
        "Fashion-MNIST — Baseline CNN\n"
        f"Confusion Matrix | "
        f"Test Accuracy: {accuracy:.2f}%",
        fontsize=17,
        fontweight="bold",
        pad=20
    )

    ax.set_xlabel(
        "Predicted Class",
        fontsize=13,
        fontweight="bold"
    )

    ax.set_ylabel(
        "Actual Class",
        fontsize=13,
        fontweight="bold"
    )

    plt.xticks(
        rotation=45,
        ha="right"
    )

    plt.yticks(rotation=0)

    fig.tight_layout()

    save_path = (
        PLOTS_DIR /
        "baseline_confusion_matrix.png"
    )

    fig.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"\nPlot saved: {save_path}")

    plt.close(fig)


# ==============================
# Plot Normalized Matrix
# ==============================

def plot_normalized_confusion_matrix(
    normalized_matrix
):

    fig, ax = plt.subplots(
        figsize=(13, 10)
    )

    annotations = np.array([
        [
            f"{value:.1f}%"
            for value in row
        ]
        for row in normalized_matrix
    ])

    sns.heatmap(
        normalized_matrix,
        annot=annotations,
        fmt="",
        cmap="YlGnBu",
        vmin=0,
        vmax=100,
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={
            "label": "Percentage (%)"
        },
        square=True,
        ax=ax
    )

    ax.set_title(
        "Fashion-MNIST — Baseline CNN\n"
        "Normalized Confusion Matrix",
        fontsize=17,
        fontweight="bold",
        pad=20
    )

    ax.set_xlabel(
        "Predicted Class",
        fontsize=13,
        fontweight="bold"
    )

    ax.set_ylabel(
        "Actual Class",
        fontsize=13,
        fontweight="bold"
    )

    plt.xticks(
        rotation=45,
        ha="right"
    )

    plt.yticks(rotation=0)

    fig.tight_layout()

    save_path = (
        PLOTS_DIR /
        "baseline_normalized_confusion_matrix.png"
    )

    fig.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"\nPlot saved: {save_path}")

    plt.close(fig)


# ==============================
# Plot Misclassification Matrix
# ==============================

def plot_error_matrix(matrix):

    error_matrix = matrix.copy()

    # Remove correct predictions
    np.fill_diagonal(
        error_matrix,
        0
    )

    diagonal_mask = np.eye(
        NUM_CLASSES,
        dtype=bool
    )

    fig, ax = plt.subplots(
        figsize=(13, 10)
    )

    sns.heatmap(
        error_matrix,
        annot=True,
        fmt="d",
        cmap="Reds",
        vmin=0,
        vmax=max(
            1,
            int(error_matrix.max())
        ),
        mask=diagonal_mask,
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={
            "label": "Incorrect Predictions"
        },
        square=True,
        ax=ax
    )

    ax.set_title(
        "Fashion-MNIST — Baseline CNN\n"
        "Misclassification Matrix",
        fontsize=17,
        fontweight="bold",
        pad=20
    )

    ax.set_xlabel(
        "Predicted Class",
        fontsize=13,
        fontweight="bold"
    )

    ax.set_ylabel(
        "Actual Class",
        fontsize=13,
        fontweight="bold"
    )

    plt.xticks(
        rotation=45,
        ha="right"
    )

    plt.yticks(rotation=0)

    fig.tight_layout()

    save_path = (
        PLOTS_DIR /
        "baseline_error_matrix.png"
    )

    fig.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"\nPlot saved: {save_path}")

    plt.close(fig)


# ==============================
# Analyze Class Confusion
# ==============================

def analyze_class_confusion(matrix):

    records = []

    total_errors = int(
        matrix.sum() - np.trace(matrix)
    )

    for actual_id in range(NUM_CLASSES):

        actual_total = int(
            matrix[actual_id].sum()
        )

        for predicted_id in range(NUM_CLASSES):

            if actual_id == predicted_id:
                continue

            error_count = int(
                matrix[actual_id, predicted_id]
            )

            if error_count == 0:
                continue

            error_rate = (
                error_count / actual_total * 100
            )

            error_contribution = (
                error_count / total_errors * 100
                if total_errors > 0
                else 0.0
            )

            records.append({

                "Actual Class":
                    CLASS_NAMES[actual_id],

                "Predicted Class":
                    CLASS_NAMES[predicted_id],

                "Misclassified Images":
                    error_count,

                "Actual Class Images":
                    actual_total,

                "Class Error Percentage":
                    error_rate,

                "Contribution to Total Errors":
                    error_contribution
            })

    columns = [
        "Actual Class",
        "Predicted Class",
        "Misclassified Images",
        "Actual Class Images",
        "Class Error Percentage",
        "Contribution to Total Errors"
    ]

    confusion_df = pd.DataFrame(
        records,
        columns=columns
    )

    confusion_df = confusion_df.sort_values(
        by="Misclassified Images",
        ascending=False,
        kind="stable"
    ).reset_index(drop=True)

    confusion_df.insert(
        0,
        "Rank",
        np.arange(
            1,
            len(confusion_df) + 1
        )
    )

    save_path = (
        METRICS_DIR /
        "baseline_class_confusion_analysis.csv"
    )

    confusion_df.to_csv(
        save_path,
        index=False,
        float_format="%.4f"
    )

    print("\nTOP 10 CLASS CONFUSIONS")
    print("=" * 80)

    if confusion_df.empty:

        print("No misclassifications found.")

    else:

        print(
            confusion_df.head(10).to_string(
                index=False
            )
        )

    print(f"\nAnalysis saved: {save_path}")

    return confusion_df


# ==============================
# Plot Top Class Confusions
# ==============================

def plot_top_confusions(confusion_df):

    if confusion_df.empty:

        print(
            "No errors available for "
            "top confusion chart."
        )

        return

    top_confusions = (
        confusion_df.head(10)
        .sort_values(
            "Misclassified Images",
            ascending=True
        )
    )

    pair_labels = (
        top_confusions["Actual Class"]
        + " → "
        + top_confusions["Predicted Class"]
    )

    counts = top_confusions[
        "Misclassified Images"
    ]

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    bars = ax.barh(
        pair_labels,
        counts,
        color="#DC2626",
        alpha=0.85
    )

    ax.bar_label(
        bars,
        padding=5,
        fontsize=11
    )

    ax.set_xlim(
        0,
        max(counts) * 1.18
    )

    ax.set_title(
        "Top 10 Clothing Class Confusions\n"
        "Fashion-MNIST — Baseline CNN",
        fontsize=16,
        fontweight="bold",
        pad=15
    )

    ax.set_xlabel(
        "Number of Misclassified Images",
        fontsize=12
    )

    ax.set_ylabel(
        "Actual Class → Predicted Class",
        fontsize=12
    )

    ax.grid(
        axis="x",
        alpha=0.2
    )

    ax.set_axisbelow(True)

    sns.despine(ax=ax)

    fig.tight_layout()

    save_path = (
        PLOTS_DIR /
        "baseline_top_class_confusions.png"
    )

    fig.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"\nPlot saved: {save_path}")

    plt.close(fig)


# ==============================
# Generate Confusion Summary
# ==============================

def save_confusion_summary(
    matrix,
    correct_predictions,
    incorrect_predictions,
    accuracy,
    confusion_df
):

    class_recall = (
        np.diag(matrix)
        / matrix.sum(axis=1)
        * 100
    )

    best_class_id = int(
        np.argmax(class_recall)
    )

    worst_class_id = int(
        np.argmin(class_recall)
    )

    summary = {

        "Model":
            "BaselineCNN",

        "Total Images":
            int(matrix.sum()),

        "Correct Predictions":
            correct_predictions,

        "Incorrect Predictions":
            incorrect_predictions,

        "Test Accuracy Percentage":
            accuracy,

        "Error Percentage":
            100 - accuracy,

        "Best Performing Class":
            CLASS_NAMES[best_class_id],

        "Best Class Recall Percentage":
            float(class_recall[best_class_id]),

        "Lowest Performing Class":
            CLASS_NAMES[worst_class_id],

        "Lowest Class Recall Percentage":
            float(class_recall[worst_class_id])
    }

    if not confusion_df.empty:

        top_error = confusion_df.iloc[0]

        summary["Most Confused Actual Class"] = (
            top_error["Actual Class"]
        )

        summary["Most Confused Predicted Class"] = (
            top_error["Predicted Class"]
        )

        summary["Highest Confusion Count"] = int(
            top_error["Misclassified Images"]
        )

    summary_df = pd.DataFrame(
        [summary]
    )

    save_path = (
        METRICS_DIR /
        "baseline_confusion_summary.csv"
    )

    summary_df.to_csv(
        save_path,
        index=False
    )

    print("\nCONFUSION ANALYSIS SUMMARY")
    print("=" * 60)

    for key, value in summary.items():

        if isinstance(value, float):

            print(f"{key}: {value:.4f}")

        else:

            print(f"{key}: {value}")

    print(f"\nSummary saved: {save_path}")

    return summary_df


# ==============================
# Main Confusion Matrix Pipeline
# ==============================

def run_confusion_analysis():

    sns.set_theme(
        style="white",
        font_scale=1.0
    )

    print("\n" + "=" * 65)
    print("BASELINE CNN CONFUSION MATRIX ANALYSIS")
    print("=" * 65)

    # Load saved predictions
    labels, predictions = (
        load_test_predictions()
    )

    # Generate raw confusion matrix
    matrix = generate_confusion_matrix(
        labels,
        predictions
    )

    # Verify confusion matrix
    (
        correct_predictions,
        incorrect_predictions,
        accuracy
    ) = verify_confusion_matrix(
        matrix,
        labels,
        predictions
    )

    # Generate normalized matrix
    normalized_matrix = (
        normalize_confusion_matrix(matrix)
    )

    # Generate heatmaps
    plot_confusion_matrix(
        matrix,
        accuracy
    )

    plot_normalized_confusion_matrix(
        normalized_matrix
    )

    plot_error_matrix(matrix)

    # Analyze class confusions
    confusion_df = analyze_class_confusion(
        matrix
    )

    # Plot top confusion pairs
    plot_top_confusions(
        confusion_df
    )

    # Save final summary
    save_confusion_summary(
        matrix,
        correct_predictions,
        incorrect_predictions,
        accuracy,
        confusion_df
    )

    print("\n" + "=" * 65)
    print("CONFUSION MATRIX ANALYSIS COMPLETED")
    print("=" * 65)

    return matrix, normalized_matrix, confusion_df


# ==============================
# Main Execution
# ==============================

if __name__ == "__main__":

    run_confusion_analysis()