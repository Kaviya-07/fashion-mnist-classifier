import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    CLASS_NAMES,
    NUM_CLASSES,
    METRICS_DIR,
    PLOTS_DIR,
    RANDOM_SEED
)

from src.visualize_predictions import (
    load_prediction_data,
    plot_prediction_grid
)


HIGH_CONFIDENCE_THRESHOLD = 90.0


# ==============================
# Common Plot Saving Function
# ==============================

def save_plot(fig, filename):

    save_path = PLOTS_DIR / filename

    fig.tight_layout()

    fig.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Plot saved: {save_path}")


# ==============================
# Extract Misclassified Images
# ==============================

def extract_misclassified_predictions(
    predictions_df
):

    errors_df = predictions_df[
        ~predictions_df["Correct Prediction"]
    ].copy()

    errors_df = errors_df.sort_values(
        "Confidence Percentage",
        ascending=False
    ).reset_index(drop=True)

    errors_df.insert(
        0,
        "Error Rank",
        np.arange(1, len(errors_df) + 1)
    )

    errors_df["High Confidence Error"] = (
        errors_df["Confidence Percentage"]
        >= HIGH_CONFIDENCE_THRESHOLD
    )

    save_path = (
        METRICS_DIR /
        "baseline_misclassified_predictions.csv"
    )

    errors_df.to_csv(
        save_path,
        index=False
    )

    print("\nMISCLASSIFIED PREDICTIONS")
    print("-" * 55)

    print(
        f"Total Predictions: "
        f"{len(predictions_df):,}"
    )

    print(
        f"Incorrect Predictions: "
        f"{len(errors_df):,}"
    )

    print(
        f"Overall Error Rate: "
        f"{len(errors_df) / len(predictions_df) * 100:.2f}%"
    )

    print(f"Report saved: {save_path}")

    return errors_df


# ==============================
# Class-wise Error Analysis
# ==============================

def calculate_class_errors(predictions_df):

    records = []

    for class_id in range(NUM_CLASSES):

        class_df = predictions_df[
            predictions_df["Actual Class ID"]
            == class_id
        ]

        total = len(class_df)

        correct = int(
            class_df["Correct Prediction"].sum()
        )

        incorrect = total - correct

        error_rate = (
            incorrect / total * 100
            if total > 0
            else 0.0
        )

        class_accuracy = (
            correct / total * 100
            if total > 0
            else 0.0
        )

        high_confidence_errors = int(
            (
                ~class_df["Correct Prediction"]
                & (
                    class_df["Confidence Percentage"]
                    >= HIGH_CONFIDENCE_THRESHOLD
                )
            ).sum()
        )

        records.append({

            "Class ID": class_id,

            "Class Name": CLASS_NAMES[class_id],

            "Total Images": total,

            "Correct Predictions": correct,

            "Incorrect Predictions": incorrect,

            "Class Accuracy Percentage":
                class_accuracy,

            "Error Percentage": error_rate,

            "High Confidence Errors":
                high_confidence_errors
        })

    class_errors_df = pd.DataFrame(records)

    class_errors_df = class_errors_df.sort_values(
        "Error Percentage",
        ascending=False
    ).reset_index(drop=True)

    assert (
        class_errors_df["Total Images"].sum()
        == len(predictions_df)
    )

    assert (
        class_errors_df["Incorrect Predictions"].sum()
        == (~predictions_df["Correct Prediction"]).sum()
    )

    save_path = (
        METRICS_DIR /
        "baseline_class_error_analysis.csv"
    )

    class_errors_df.to_csv(
        save_path,
        index=False,
        float_format="%.4f"
    )

    print("\nCLASS-WISE ERROR ANALYSIS")
    print("=" * 80)

    print(
        class_errors_df.to_string(
            index=False
        )
    )

    print(f"\nReport saved: {save_path}")

    return class_errors_df


# ==============================
# Plot Class-wise Error Rates
# ==============================

def plot_class_error_rates(class_errors_df):

    plot_df = class_errors_df.sort_values(
        "Error Percentage",
        ascending=True
    )

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    bars = ax.barh(
        plot_df["Class Name"],
        plot_df["Error Percentage"],
        color="#DC2626",
        alpha=0.85
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=5
    )

    maximum = plot_df[
        "Error Percentage"
    ].max()

    ax.set_xlim(
        0,
        max(1, maximum * 1.20)
    )

    ax.set_title(
        "Baseline CNN — Class-wise Error Rates",
        fontsize=16,
        fontweight="bold"
    )

    ax.set_xlabel("Error Percentage (%)")

    ax.set_ylabel("Clothing Category")

    ax.grid(
        axis="x",
        alpha=0.2
    )

    ax.set_axisbelow(True)

    save_plot(
        fig,
        "baseline_class_error_rates.png"
    )


# ==============================
# High Confidence Error Analysis
# ==============================

def analyze_high_confidence_errors(errors_df):

    high_confidence_df = errors_df[
        errors_df["Confidence Percentage"]
        >= HIGH_CONFIDENCE_THRESHOLD
    ].copy()

    save_path = (
        METRICS_DIR /
        "baseline_high_confidence_errors.csv"
    )

    high_confidence_df.to_csv(
        save_path,
        index=False
    )

    print("\nHIGH CONFIDENCE ERRORS")
    print("-" * 55)

    print(
        f"Confidence Threshold: "
        f"{HIGH_CONFIDENCE_THRESHOLD:.0f}%"
    )

    print(
        f"High Confidence Errors: "
        f"{len(high_confidence_df):,}"
    )

    if not errors_df.empty:

        percentage = (
            len(high_confidence_df)
            / len(errors_df)
            * 100
        )

        print(
            f"Percentage of Total Errors: "
            f"{percentage:.2f}%"
        )

    print(f"Report saved: {save_path}")

    return high_confidence_df


# ==============================
# Plot Confidence Distribution
# ==============================

def plot_confidence_distribution(predictions_df):

    correct = predictions_df.loc[
        predictions_df["Correct Prediction"],
        "Confidence Percentage"
    ]

    incorrect = predictions_df.loc[
        ~predictions_df["Correct Prediction"],
        "Confidence Percentage"
    ]

    bins = np.linspace(0, 100, 21)

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    if not correct.empty:

        ax.hist(
            correct,
            bins=bins,
            weights=np.ones(len(correct)) / len(correct) * 100,
            alpha=0.55,
            color="#16A34A",
            label="Correct Predictions"
        )

    if not incorrect.empty:

        ax.hist(
            incorrect,
            bins=bins,
            weights=np.ones(len(incorrect)) / len(incorrect) * 100,
            alpha=0.55,
            color="#DC2626",
            label="Incorrect Predictions"
        )

    ax.axvline(
        HIGH_CONFIDENCE_THRESHOLD,
        color="#D97706",
        linestyle="--",
        label="High Confidence Threshold"
    )

    ax.set_title(
        "Confidence Distribution — Correct vs Incorrect",
        fontsize=16,
        fontweight="bold"
    )

    ax.set_xlabel("Prediction Confidence (%)")

    ax.set_ylabel(
        "Percentage Within Prediction Group"
    )

    ax.set_xlim(0, 100)

    ax.legend()

    ax.grid(alpha=0.2)

    save_plot(
        fig,
        "baseline_confidence_distribution.png"
    )


# ==============================
# Plot Confidence Boxplot
# ==============================

def plot_confidence_boxplot(predictions_df):

    plot_df = predictions_df.copy()

    plot_df["Prediction Status"] = np.where(
        plot_df["Correct Prediction"],
        "Correct",
        "Incorrect"
    )

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    sns.boxplot(
        data=plot_df,
        x="Prediction Status",
        y="Confidence Percentage",
        order=["Correct", "Incorrect"],
        color="#93C5FD",
        ax=ax
    )

    ax.set_title(
        "Prediction Confidence Comparison",
        fontsize=16,
        fontweight="bold"
    )

    ax.set_xlabel("Prediction Status")

    ax.set_ylabel("Confidence (%)")

    ax.set_ylim(0, 105)

    ax.grid(
        axis="y",
        alpha=0.2
    )

    save_plot(
        fig,
        "baseline_confidence_boxplot.png"
    )


# ==============================
# Confidence Interval Analysis
# ==============================

def analyze_confidence_intervals(predictions_df):

    confidence_df = predictions_df.copy()

    bins = [
        0, 20, 40, 60, 80, 90, 100
    ]

    labels = [
        "0-20%",
        "20-40%",
        "40-60%",
        "60-80%",
        "80-90%",
        "90-100%"
    ]

    confidence_df["Confidence Range"] = pd.cut(
        confidence_df["Confidence Percentage"],
        bins=bins,
        labels=labels,
        include_lowest=True,
        right=False
    )

    # Include confidence values equal to 100%
    confidence_df.loc[
        confidence_df["Confidence Percentage"] == 100,
        "Confidence Range"
    ] = "90-100%"

    records = []

    for confidence_range in labels:

        group = confidence_df[
            confidence_df["Confidence Range"]
            == confidence_range
        ]

        total = len(group)

        correct = int(
            group["Correct Prediction"].sum()
        )

        incorrect = total - correct

        accuracy = (
            correct / total * 100
            if total > 0
            else np.nan
        )

        records.append({

            "Confidence Range":
                confidence_range,

            "Total Predictions": total,

            "Correct Predictions": correct,

            "Incorrect Predictions": incorrect,

            "Observed Accuracy Percentage":
                accuracy
        })

    interval_df = pd.DataFrame(records)

    assert (
        interval_df["Total Predictions"].sum()
        == len(predictions_df)
    )

    save_path = (
        METRICS_DIR /
        "baseline_confidence_interval_analysis.csv"
    )

    interval_df.to_csv(
        save_path,
        index=False,
        float_format="%.4f"
    )

    print("\nCONFIDENCE INTERVAL ANALYSIS")

    print(
        interval_df.to_string(
            index=False
        )
    )

    print(f"\nReport saved: {save_path}")

    return interval_df


# ==============================
# Plot Confidence Interval Counts
# ==============================

def plot_confidence_intervals(interval_df):

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    ax.bar(
        interval_df["Confidence Range"],
        interval_df["Correct Predictions"],
        color="#16A34A",
        label="Correct Predictions"
    )

    ax.bar(
        interval_df["Confidence Range"],
        interval_df["Incorrect Predictions"],
        bottom=interval_df["Correct Predictions"],
        color="#DC2626",
        label="Incorrect Predictions"
    )

    ax.set_title(
        "Prediction Counts by Confidence Range",
        fontsize=16,
        fontweight="bold"
    )

    ax.set_xlabel("Confidence Range")

    ax.set_ylabel("Number of Predictions")

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.2
    )

    ax.set_axisbelow(True)

    save_plot(
        fig,
        "baseline_confidence_interval_analysis.png"
    )


# ==============================
# Analyze Top Confusion Pairs
# ==============================

def analyze_confusion_pairs(errors_df):

    pairs_df = (
        errors_df.groupby(
            [
                "Actual Class ID",
                "Predicted Class ID"
            ]
        )
        .size()
        .reset_index(
            name="Error Count"
        )
        .sort_values(
            "Error Count",
            ascending=False
        )
        .reset_index(drop=True)
    )

    pairs_df["Actual Class"] = (
        pairs_df["Actual Class ID"].map(
            dict(enumerate(CLASS_NAMES))
        )
    )

    pairs_df["Predicted Class"] = (
        pairs_df["Predicted Class ID"].map(
            dict(enumerate(CLASS_NAMES))
        )
    )

    save_path = (
        METRICS_DIR /
        "baseline_error_confusion_pairs.csv"
    )

    pairs_df.to_csv(
        save_path,
        index=False
    )

    print("\nTOP CONFUSION PAIRS")

    print(
        pairs_df.head(10).to_string(
            index=False
        )
    )

    print(f"\nReport saved: {save_path}")

    return pairs_df


# ==============================
# Visualize Most Confused Pair
# ==============================

def visualize_top_confusion_pair(
    test_dataset,
    errors_df,
    pairs_df
):

    if pairs_df.empty:

        print("No confusion pairs available.")

        return

    top_pair = pairs_df.iloc[0]

    actual_id = int(
        top_pair["Actual Class ID"]
    )

    predicted_id = int(
        top_pair["Predicted Class ID"]
    )

    pair_errors = errors_df[
        (
            errors_df["Actual Class ID"]
            == actual_id
        )
        & (
            errors_df["Predicted Class ID"]
            == predicted_id
        )
    ]

    samples = pair_errors.sample(
        n=min(20, len(pair_errors)),
        random_state=RANDOM_SEED
    )

    plot_prediction_grid(
        test_dataset,
        samples,
        (
            f"Most Confused Pair: "
            f"{CLASS_NAMES[actual_id]} "
            f"to {CLASS_NAMES[predicted_id]}"
        ),
        "baseline_top_confusion_pair_images.png",
        columns=5
    )


# ==============================
# Save Final Error Summary
# ==============================

def save_error_summary(
    predictions_df,
    errors_df,
    class_errors_df,
    high_confidence_df,
    pairs_df
):

    total = len(predictions_df)

    total_errors = len(errors_df)

    total_correct = total - total_errors

    correct_df = predictions_df[
        predictions_df["Correct Prediction"]
    ]

    summary = {

        "Model": "BaselineCNN",

        "Total Test Images": total,

        "Correct Predictions": total_correct,

        "Incorrect Predictions": total_errors,

        "Test Accuracy Percentage":
            total_correct / total * 100,

        "Overall Error Percentage":
            total_errors / total * 100,

        "High Confidence Threshold":
            HIGH_CONFIDENCE_THRESHOLD,

        "High Confidence Errors":
            len(high_confidence_df),

        "High Confidence Error Share":
            (
                len(high_confidence_df)
                / total_errors * 100
                if total_errors > 0
                else None
            ),

        "Average Correct Prediction Confidence":
            (
                float(
                    correct_df["Confidence Percentage"].mean()
                )
                if not correct_df.empty
                else None
            ),

        "Average Incorrect Prediction Confidence":
            (
                float(
                    errors_df["Confidence Percentage"].mean()
                )
                if not errors_df.empty
                else None
            ),

        "Highest Error Rate Class":
            (
                class_errors_df.iloc[0]["Class Name"]
                if total_errors > 0
                else None
            ),

        "Highest Class Error Percentage":
            float(
                class_errors_df.iloc[0]["Error Percentage"]
            ),

        "Lowest Error Rate Class":
            class_errors_df.iloc[-1]["Class Name"],

        "Lowest Class Error Percentage":
            float(
                class_errors_df.iloc[-1]["Error Percentage"]
            )
    }

    if not pairs_df.empty:

        top_pair = pairs_df.iloc[0]

        summary["Most Confused Actual Class"] = (
            top_pair["Actual Class"]
        )

        summary["Most Confused Predicted Class"] = (
            top_pair["Predicted Class"]
        )

        summary["Most Confused Pair Error Count"] = (
            int(top_pair["Error Count"])
        )

    csv_path = (
        METRICS_DIR /
        "baseline_error_analysis_summary.csv"
    )

    json_path = (
        METRICS_DIR /
        "baseline_error_analysis_summary.json"
    )

    pd.DataFrame([summary]).to_csv(
        csv_path,
        index=False
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    print("\nFINAL ERROR ANALYSIS SUMMARY")
    print("=" * 65)

    for key, value in summary.items():

        if isinstance(value, float):

            print(f"{key}: {value:.4f}")

        else:

            print(f"{key}: {value}")

    print(f"\nCSV saved: {csv_path}")

    print(f"JSON saved: {json_path}")

    return summary


# ==============================
# Main Error Analysis Pipeline
# ==============================

def run_error_analysis():

    sns.set_theme(
        style="whitegrid"
    )

    print("\n" + "=" * 65)
    print("BASELINE CNN DETAILED ERROR ANALYSIS")
    print("=" * 65)

    test_dataset, predictions_df = (
        load_prediction_data()
    )

    errors_df = (
        extract_misclassified_predictions(
            predictions_df
        )
    )

    class_errors_df = (
        calculate_class_errors(
            predictions_df
        )
    )

    high_confidence_df = (
        analyze_high_confidence_errors(
            errors_df
        )
    )

    interval_df = (
        analyze_confidence_intervals(
            predictions_df
        )
    )

    pairs_df = (
        analyze_confusion_pairs(
            errors_df
        )
    )

    # Generate analysis charts
    plot_class_error_rates(
        class_errors_df
    )

    plot_confidence_distribution(
        predictions_df
    )

    plot_confidence_boxplot(
        predictions_df
    )

    plot_confidence_intervals(
        interval_df
    )

    # Visualize high-confidence errors
    plot_prediction_grid(
        test_dataset,
        high_confidence_df.head(20),
        "Baseline CNN — High Confidence Errors",
        "baseline_high_confidence_errors.png",
        columns=5
    )

    # Visualize most frequently confused pair
    visualize_top_confusion_pair(
        test_dataset,
        errors_df,
        pairs_df
    )

    summary = save_error_summary(
        predictions_df,
        errors_df,
        class_errors_df,
        high_confidence_df,
        pairs_df
    )

    print("\n" + "=" * 65)
    print("DETAILED ERROR ANALYSIS COMPLETED")
    print("=" * 65)

    return summary


if __name__ == "__main__":

    run_error_analysis()