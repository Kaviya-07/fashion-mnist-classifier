import math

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

from src.dataset import download_dataset


# ==============================
# File Paths
# ==============================

PREDICTIONS_PATH = (
    METRICS_DIR /
    "baseline_test_predictions.csv"
)


# ==============================
# Load Test Images and Predictions
# ==============================

def load_prediction_data():

    if not PREDICTIONS_PATH.exists():

        raise FileNotFoundError(
            "Test predictions not found. "
            "Complete Step 15 first."
        )

    # Load original, unnormalized images
    _, test_dataset = download_dataset(
        normalize=False
    )

    predictions_df = pd.read_csv(
        PREDICTIONS_PATH
    )

    required_columns = [
        "Image Index",
        "Actual Class ID",
        "Actual Class",
        "Predicted Class ID",
        "Predicted Class",
        "Confidence Percentage"
    ]

    required_columns += [
        f"Probability_{i}"
        for i in range(NUM_CLASSES)
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in predictions_df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    predictions_df = predictions_df.sort_values(
        "Image Index"
    ).reset_index(drop=True)

    assert len(predictions_df) == len(test_dataset)

    assert predictions_df[
        "Image Index"
    ].is_unique

    assert np.array_equal(
        predictions_df["Image Index"].to_numpy(),
        np.arange(len(test_dataset))
    )

    actual_labels = (
        test_dataset.targets.cpu().numpy()
    )

    assert np.array_equal(
        actual_labels,
        predictions_df[
            "Actual Class ID"
        ].to_numpy()
    ), "Dataset labels do not match saved predictions."

    assert predictions_df[
        "Predicted Class ID"
    ].isin(range(NUM_CLASSES)).all()

    assert predictions_df[
        "Confidence Percentage"
    ].between(0, 100).all()

    # Recalculate prediction status
    predictions_df["Correct Prediction"] = (
        predictions_df["Actual Class ID"]
        == predictions_df["Predicted Class ID"]
    )

    print("\nPREDICTION DATA LOADED")
    print("-" * 55)

    print(
        f"Test Images: {len(test_dataset):,}"
    )

    print(
        f"Saved Predictions: "
        f"{len(predictions_df):,}"
    )

    print(
        "Image indices and labels verified!"
    )

    return test_dataset, predictions_df


# ==============================
# Select Random Samples
# ==============================

def select_random_samples(
    predictions_df,
    sample_count=25
):

    return predictions_df.sample(
        n=min(
            sample_count,
            len(predictions_df)
        ),
        random_state=RANDOM_SEED
    ).reset_index(drop=True)


# ==============================
# Select Class-wise Samples
# ==============================

def select_classwise_samples(
    predictions_df,
    samples_per_class=3
):

    samples = []

    for class_id in range(NUM_CLASSES):

        class_df = predictions_df[
            predictions_df["Actual Class ID"]
            == class_id
        ]

        if class_df.empty:
            continue

        selected = class_df.sample(
            n=min(
                samples_per_class,
                len(class_df)
            ),
            random_state=RANDOM_SEED + class_id
        )

        samples.append(selected)

    if not samples:

        return predictions_df.iloc[0:0].copy()

    return pd.concat(
        samples,
        ignore_index=True
    )


# ==============================
# Select Correct Predictions
# ==============================

def select_correct_predictions(
    predictions_df,
    sample_count=20
):

    correct_df = predictions_df[
        predictions_df["Correct Prediction"]
    ]

    return correct_df.sample(
        n=min(
            sample_count,
            len(correct_df)
        ),
        random_state=RANDOM_SEED
    ).reset_index(drop=True)


# ==============================
# Select Incorrect Predictions
# ==============================

def select_incorrect_predictions(
    predictions_df,
    sample_count=20
):

    incorrect_df = predictions_df[
        ~predictions_df["Correct Prediction"]
    ]

    return incorrect_df.sample(
        n=min(
            sample_count,
            len(incorrect_df)
        ),
        random_state=RANDOM_SEED
    ).reset_index(drop=True)


# ==============================
# Common Image Grid Function
# ==============================

def plot_prediction_grid(
    test_dataset,
    samples_df,
    title,
    filename,
    columns=5
):

    if samples_df.empty:

        print(
            f"No samples available: {title}"
        )

        return

    sample_count = len(samples_df)

    rows = math.ceil(
        sample_count / columns
    )

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(
            columns * 3,
            rows * 3.3
        ),
        squeeze=False
    )

    axes = axes.flatten()

    for ax in axes:
        ax.axis("off")

    for position, (_, record) in enumerate(
        samples_df.iterrows()
    ):

        ax = axes[position]

        image_index = int(
            record["Image Index"]
        )

        image, actual_label = (
            test_dataset[image_index]
        )

        predicted_label = int(
            record["Predicted Class ID"]
        )

        actual_name = CLASS_NAMES[
            actual_label
        ]

        predicted_name = CLASS_NAMES[
            predicted_label
        ]

        confidence = float(
            record["Confidence Percentage"]
        )

        is_correct = (
            actual_label == predicted_label
        )

        title_color = (
            "#15803D"
            if is_correct
            else "#DC2626"
        )

        status = (
            "Correct"
            if is_correct
            else "Incorrect"
        )

        ax.imshow(
            image.squeeze().cpu().numpy(),
            cmap="gray",
            vmin=0,
            vmax=1
        )

        ax.set_title(
            f"Actual: {actual_name}\n"
            f"Predicted: {predicted_name}\n"
            f"Confidence: {confidence:.2f}%\n"
            f"{status} | Index: {image_index}",
            fontsize=10,
            color=title_color,
            fontweight="medium",
            pad=10
        )

    fig.suptitle(
        title,
        fontsize=19,
        fontweight="bold"
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    save_path = PLOTS_DIR / filename

    fig.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"Plot saved: {save_path}")


# ==============================
# Plot Individual Class Probabilities
# ==============================

def plot_class_probabilities(
    test_dataset,
    record
):

    image_index = int(
        record["Image Index"]
    )

    image, actual_label = (
        test_dataset[image_index]
    )

    predicted_label = int(
        record["Predicted Class ID"]
    )

    probabilities = np.array([
        float(
            record[f"Probability_{class_id}"]
        ) * 100

        for class_id in range(NUM_CLASSES)
    ])

    assert np.isfinite(probabilities).all()

    assert np.isclose(
        probabilities.sum(),
        100,
        atol=0.01
    )

    colors = []

    for class_id in range(NUM_CLASSES):

        if class_id == predicted_label:

            if predicted_label == actual_label:

                colors.append("#16A34A")

            else:

                colors.append("#DC2626")

        elif class_id == actual_label:

            colors.append("#2563EB")

        else:

            colors.append("#CBD5E1")

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 6),
        gridspec_kw={
            "width_ratios": [1, 2]
        }
    )

    # Display original image
    axes[0].imshow(
        image.squeeze().cpu().numpy(),
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[0].set_title(
        f"Actual: {CLASS_NAMES[actual_label]}\n"
        f"Predicted: {CLASS_NAMES[predicted_label]}\n"
        f"Image Index: {image_index}",
        fontsize=13,
        fontweight="bold"
    )

    axes[0].axis("off")

    # Display class probabilities
    bars = axes[1].barh(
        CLASS_NAMES,
        probabilities,
        color=colors
    )

    axes[1].bar_label(
        bars,
        labels=[
            f"{value:.2f}%"
            for value in probabilities
        ],
        padding=4,
        fontsize=10
    )

    axes[1].invert_yaxis()

    axes[1].set_xlim(0, 112)

    axes[1].set_xlabel(
        "Predicted Probability (%)"
    )

    axes[1].set_title(
        "Class Probability Distribution",
        fontsize=14,
        fontweight="bold"
    )

    axes[1].grid(
        axis="x",
        alpha=0.2
    )

    axes[1].set_axisbelow(True)

    fig.suptitle(
        "Fashion-MNIST — Individual Prediction Analysis",
        fontsize=17,
        fontweight="bold"
    )

    fig.tight_layout()

    save_path = (
        PLOTS_DIR /
        "baseline_individual_prediction.png"
    )

    fig.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Plot saved: {save_path}")


# ==============================
# Save Sample Prediction Reports
# ==============================

def save_sample_reports(sample_groups):

    reports = []

    for group_name, samples_df in (
        sample_groups.items()
    ):

        group_df = samples_df.copy()

        group_df.insert(
            0,
            "Sample Group",
            group_name
        )

        reports.append(group_df)

    combined_df = pd.concat(
        reports,
        ignore_index=True
    )

    save_path = (
        METRICS_DIR /
        "baseline_sample_predictions.csv"
    )

    combined_df.to_csv(
        save_path,
        index=False,
        float_format="%.6f"
    )

    print(
        f"\nSample predictions saved: "
        f"{save_path}"
    )

    return combined_df


# ==============================
# Generate Confidence Summary
# ==============================

def generate_confidence_summary(
    predictions_df
):

    correct_df = predictions_df[
        predictions_df["Correct Prediction"]
    ]

    incorrect_df = predictions_df[
        ~predictions_df["Correct Prediction"]
    ]

    groups = {
        "All Predictions": predictions_df,
        "Correct Predictions": correct_df,
        "Incorrect Predictions": incorrect_df
    }

    records = []

    for group_name, group_df in groups.items():

        confidence = group_df[
            "Confidence Percentage"
        ]

        records.append({

            "Prediction Group":
                group_name,

            "Total Images":
                len(group_df),

            "Average Confidence":
                confidence.mean(),

            "Median Confidence":
                confidence.median(),

            "Minimum Confidence":
                confidence.min(),

            "Maximum Confidence":
                confidence.max(),

            "Confidence Above 90 Percent":
                int((confidence > 90).sum())
        })

    summary_df = pd.DataFrame(
        records
    )

    save_path = (
        METRICS_DIR /
        "baseline_prediction_confidence_summary.csv"
    )

    summary_df.to_csv(
        save_path,
        index=False,
        float_format="%.4f"
    )

    print("\nPREDICTION CONFIDENCE SUMMARY")
    print("=" * 70)

    print(
        summary_df.to_string(
            index=False
        )
    )

    print(f"\nSummary saved: {save_path}")

    return summary_df


# ==============================
# Main Visualization Pipeline
# ==============================

def run_prediction_visualization():

    sns.set_theme(
        style="white"
    )

    print("\n" + "=" * 65)
    print("BASELINE CNN SAMPLE PREDICTION VISUALIZATION")
    print("=" * 65)

    test_dataset, predictions_df = (
        load_prediction_data()
    )

    # Select sample groups
    random_samples = select_random_samples(
        predictions_df,
        sample_count=25
    )

    classwise_samples = select_classwise_samples(
        predictions_df,
        samples_per_class=3
    )

    correct_samples = select_correct_predictions(
        predictions_df,
        sample_count=20
    )

    incorrect_samples = select_incorrect_predictions(
        predictions_df,
        sample_count=20
    )

    highest_confidence = (
        predictions_df.nlargest(
            10,
            "Confidence Percentage"
        )
    )

    lowest_confidence = (
        predictions_df.nsmallest(
            10,
            "Confidence Percentage"
        )
    )

    # Plot random samples
    plot_prediction_grid(
        test_dataset,
        random_samples,
        "Baseline CNN — Random Sample Predictions",
        "baseline_random_predictions.png",
        columns=5
    )

    # Plot class-wise samples
    plot_prediction_grid(
        test_dataset,
        classwise_samples,
        "Baseline CNN — Class-wise Predictions",
        "baseline_classwise_predictions.png",
        columns=3
    )

    # Plot correct predictions
    plot_prediction_grid(
        test_dataset,
        correct_samples,
        "Baseline CNN — Correct Predictions",
        "baseline_correct_predictions.png",
        columns=5
    )

    # Plot incorrect predictions
    plot_prediction_grid(
        test_dataset,
        incorrect_samples,
        "Baseline CNN — Incorrect Predictions",
        "baseline_incorrect_predictions.png",
        columns=5
    )

    # Plot highest-confidence predictions
    plot_prediction_grid(
        test_dataset,
        highest_confidence,
        "Baseline CNN — Highest Confidence Predictions",
        "baseline_high_confidence_predictions.png",
        columns=5
    )

    # Plot lowest-confidence predictions
    plot_prediction_grid(
        test_dataset,
        lowest_confidence,
        "Baseline CNN — Lowest Confidence Predictions",
        "baseline_low_confidence_predictions.png",
        columns=5
    )

    # Analyze one reproducible random prediction
    selected_record = random_samples.iloc[0]

    plot_class_probabilities(
        test_dataset,
        selected_record
    )

    # Save selected sample reports
    sample_groups = {
        "Random": random_samples,
        "Class-wise": classwise_samples,
        "Correct": correct_samples,
        "Incorrect": incorrect_samples,
        "High Confidence": highest_confidence,
        "Low Confidence": lowest_confidence
    }

    save_sample_reports(
        sample_groups
    )

    generate_confidence_summary(
        predictions_df
    )

    print("\n" + "=" * 65)
    print("SAMPLE PREDICTION VISUALIZATION COMPLETED")
    print("=" * 65)

    return predictions_df


# ==============================
# Main Execution
# ==============================

if __name__ == "__main__":

    run_prediction_visualization()