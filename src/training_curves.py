import json
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    METRICS_DIR,
    PLOTS_DIR,
    MODEL_DIR
)


# ==============================
# File Paths
# ==============================

HISTORY_PATH = (
    METRICS_DIR /
    "baseline_training_history.csv"
)

METADATA_PATH = (
    MODEL_DIR /
    "baseline_model_metadata.json"
)


# ==============================
# Load Training History
# ==============================

def load_training_history():

    if not HISTORY_PATH.exists():

        raise FileNotFoundError(
            f"Training history not found: "
            f"{HISTORY_PATH}\n"
            "Complete Step 13 first."
        )

    history = pd.read_csv(HISTORY_PATH)

    # Standardize column names
    history.columns = [
        re.sub(
            r"[^a-z0-9]+",
            "_",
            str(column).strip().lower()
        ).strip("_")
        for column in history.columns
    ]

    # Support different history column names
    aliases = {
        "epoch": [
            "epoch",
            "epoch_number"
        ],

        "train_loss": [
            "train_loss",
            "training_loss"
        ],

        "val_loss": [
            "val_loss",
            "validation_loss"
        ],

        "train_accuracy": [
            "train_accuracy",
            "training_accuracy",
            "train_acc",
            "training_acc",
            "train_accuracy_percentage",
            "training_accuracy_percentage",
            "train_accuracy_percent",
            "training_accuracy_percent"
        ],

        "val_accuracy": [
            "val_accuracy",
            "validation_accuracy",
            "val_acc",
            "validation_acc",
            "val_accuracy_percentage",
            "validation_accuracy_percentage",
            "val_accuracy_percent",
            "validation_accuracy_percent"
        ],

        "epoch_time": [
            "epoch_time",
            "epoch_time_seconds",
            "epoch_time_sec",
            "epoch_time_s",
            "epoch_duration",
            "epoch_duration_seconds",
            "epoch_duration_sec",
            "epoch_duration_s",
            "duration_seconds",
            "duration",
            "time_seconds",
            "total_epoch_time_seconds",
            "total_time_seconds"
        ]
    }

    rename_map = {}

    for standard_name, candidates in aliases.items():

        for candidate in candidates:

            if candidate in history.columns:

                rename_map[candidate] = standard_name
                break

    history = history.rename(
        columns=rename_map
    )

    required_columns = [
        "epoch",
        "train_loss",
        "val_loss",
        "train_accuracy",
        "val_accuracy"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in history.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing history columns: "
            f"{missing_columns}\n"
            f"Available columns: "
            f"{history.columns.tolist()}"
        )

    numeric_columns = required_columns.copy()

    if "epoch_time" in history.columns:

        numeric_columns.append(
            "epoch_time"
        )

    for column in numeric_columns:

        history[column] = pd.to_numeric(
            history[column],
            errors="raise"
        )

    history = history.sort_values(
        "epoch"
    ).reset_index(drop=True)

    if history.empty:

        raise ValueError(
            "Training history is empty."
        )

    # Support accuracy stored as 0-1
    # or as percentage values
    accuracy_columns = [
        "train_accuracy",
        "val_accuracy"
    ]

    if history[accuracy_columns].max().max() <= 1:

        history[accuracy_columns] *= 100

    print("\nTRAINING HISTORY LOADED")
    print("-" * 55)

    print(
        f"Total Epochs: {len(history)}"
    )

    print(
        f"Available Columns: "
        f"{history.columns.tolist()}"
    )

    print(history.head().to_string(index=False))

    return history


# ==============================
# Verify Training History
# ==============================

def verify_training_history(history):

    assert history["epoch"].is_unique

    assert np.all(
        history["epoch"] % 1 == 0
    )

    assert np.array_equal(
        history["epoch"].to_numpy(),
        np.arange(1, len(history) + 1)
    )

    required_columns = [
        "train_loss",
        "val_loss",
        "train_accuracy",
        "val_accuracy"
    ]

    assert np.isfinite(
        history[required_columns].to_numpy()
    ).all()

    assert (
        history["train_loss"] >= 0
    ).all()

    assert (
        history["val_loss"] >= 0
    ).all()

    for column in [
        "train_accuracy",
        "val_accuracy"
    ]:

        assert history[column].between(
            0, 100
        ).all()

    if "epoch_time" in history.columns:

        assert np.isfinite(
            history["epoch_time"]
        ).all()

        assert (
            history["epoch_time"] >= 0
        ).all()

    print(
        "\nTraining history verified successfully!"
    )


# ==============================
# Identify Best Epoch
# ==============================

def identify_best_epoch(history):

    best_accuracy_row = history.loc[
        history["val_accuracy"].idxmax()
    ]

    best_loss_row = history.loc[
        history["val_loss"].idxmin()
    ]

    best_epoch = int(
        best_accuracy_row["epoch"]
    )

    # Use exported checkpoint metadata
    # to preserve the actual selected epoch
    if METADATA_PATH.exists():

        with open(
            METADATA_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        saved_epoch = metadata.get(
            "best_epoch"
        )

        if saved_epoch is not None:

            best_epoch = int(saved_epoch)

    selected_rows = history[
        history["epoch"] == best_epoch
    ]

    if selected_rows.empty:

        raise ValueError(
            "Saved best epoch is missing "
            "from training history."
        )

    selected_row = selected_rows.iloc[0]

    print("\nBEST EPOCH ANALYSIS")
    print("-" * 55)

    print(
        f"Selected Model Epoch: "
        f"{best_epoch}"
    )

    print(
        f"Selected Validation Accuracy: "
        f"{selected_row['val_accuracy']:.2f}%"
    )

    print(
        f"Highest Validation Accuracy: "
        f"{best_accuracy_row['val_accuracy']:.2f}%"
    )

    print(
        f"Minimum Validation Loss Epoch: "
        f"{int(best_loss_row['epoch'])}"
    )

    print(
        f"Minimum Validation Loss: "
        f"{best_loss_row['val_loss']:.4f}"
    )

    return (
        selected_row,
        best_accuracy_row,
        best_loss_row
    )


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
# Plot Training and Validation Loss
# ==============================

def plot_loss_curves(
    history,
    best_loss_row
):

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    ax.plot(
        history["epoch"],
        history["train_loss"],
        color="#2563EB",
        marker="o",
        linewidth=2,
        label="Training Loss"
    )

    ax.plot(
        history["epoch"],
        history["val_loss"],
        color="#0D9488",
        marker="s",
        linewidth=2,
        label="Validation Loss"
    )

    best_epoch = int(
        best_loss_row["epoch"]
    )

    ax.axvline(
        best_epoch,
        color="#D97706",
        linestyle="--",
        label=f"Minimum Val Loss: Epoch {best_epoch}"
    )

    ax.scatter(
        best_epoch,
        best_loss_row["val_loss"],
        color="#D97706",
        s=100,
        zorder=5
    )

    ax.set_title(
        "Baseline CNN — Training and Validation Loss",
        fontsize=16,
        fontweight="bold"
    )

    ax.set_xlabel("Epoch")

    ax.set_ylabel("Cross-Entropy Loss")

    ax.set_xticks(history["epoch"])

    ax.legend()

    ax.grid(alpha=0.25)

    save_plot(
        fig,
        "baseline_loss_curve.png"
    )


# ==============================
# Plot Accuracy Curves
# ==============================

def plot_accuracy_curves(
    history,
    selected_row
):

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    ax.plot(
        history["epoch"],
        history["train_accuracy"],
        color="#2563EB",
        marker="o",
        linewidth=2,
        label="Training Accuracy"
    )

    ax.plot(
        history["epoch"],
        history["val_accuracy"],
        color="#0D9488",
        marker="s",
        linewidth=2,
        label="Validation Accuracy"
    )

    best_epoch = int(
        selected_row["epoch"]
    )

    ax.axvline(
        best_epoch,
        color="#D97706",
        linestyle="--",
        label=f"Selected Model: Epoch {best_epoch}"
    )

    ax.scatter(
        best_epoch,
        selected_row["val_accuracy"],
        color="#D97706",
        s=100,
        zorder=5
    )

    ax.set_title(
        "Baseline CNN — Training and Validation Accuracy",
        fontsize=16,
        fontweight="bold"
    )

    ax.set_xlabel("Epoch")

    ax.set_ylabel("Accuracy (%)")

    ax.set_xticks(history["epoch"])

    ax.legend()

    ax.grid(alpha=0.25)

    save_plot(
        fig,
        "baseline_accuracy_curve.png"
    )


# ==============================
# Calculate Generalization Gaps
# ==============================

def calculate_generalization_gaps(history):

    history = history.copy()

    history["accuracy_gap"] = (
        history["train_accuracy"]
        - history["val_accuracy"]
    )

    history["loss_gap"] = (
        history["val_loss"]
        - history["train_loss"]
    )

    gap_df = history[[
        "epoch",
        "train_accuracy",
        "val_accuracy",
        "accuracy_gap",
        "train_loss",
        "val_loss",
        "loss_gap"
    ]]

    save_path = (
        METRICS_DIR /
        "baseline_generalization_gap.csv"
    )

    gap_df.to_csv(
        save_path,
        index=False,
        float_format="%.6f"
    )

    print(
        f"\nGeneralization gap saved: "
        f"{save_path}"
    )

    return history


# ==============================
# Plot Accuracy Gap
# ==============================

def plot_accuracy_gap(history):

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    ax.plot(
        history["epoch"],
        history["accuracy_gap"],
        color="#7C3AED",
        marker="o",
        linewidth=2,
        label="Accuracy Gap"
    )

    ax.fill_between(
        history["epoch"],
        history["accuracy_gap"],
        0,
        color="#7C3AED",
        alpha=0.12
    )

    ax.axhline(
        0,
        color="gray",
        linestyle="--"
    )

    ax.axhline(
        5,
        color="#DC2626",
        linestyle="--",
        label="5 pp — Illustrative Reference"
    )

    ax.set_title(
        "Baseline CNN — Accuracy Generalization Gap",
        fontsize=16,
        fontweight="bold"
    )

    ax.set_xlabel("Epoch")

    ax.set_ylabel(
        "Accuracy Gap (Percentage Points)"
    )

    ax.set_xticks(history["epoch"])

    ax.legend()

    ax.grid(alpha=0.25)

    save_plot(
        fig,
        "baseline_accuracy_gap.png"
    )


# ==============================
# Plot Loss Gap
# ==============================

def plot_loss_gap(history):

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    ax.plot(
        history["epoch"],
        history["loss_gap"],
        color="#DC2626",
        marker="o",
        linewidth=2,
        label="Validation Loss - Training Loss"
    )

    ax.fill_between(
        history["epoch"],
        history["loss_gap"],
        0,
        color="#DC2626",
        alpha=0.10
    )

    ax.axhline(
        0,
        color="gray",
        linestyle="--"
    )

    ax.set_title(
        "Baseline CNN — Loss Generalization Gap",
        fontsize=16,
        fontweight="bold"
    )

    ax.set_xlabel("Epoch")

    ax.set_ylabel("Loss Gap")

    ax.set_xticks(history["epoch"])

    ax.legend()

    ax.grid(alpha=0.25)

    save_plot(
        fig,
        "baseline_loss_gap.png"
    )


# ==============================
# Plot Epoch Duration
# ==============================

def plot_epoch_duration(history):

    if "epoch_time" not in history.columns:

        print(
            "\nEpoch duration column not found. "
            "Duration chart skipped."
        )

        return

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    average_time = history[
        "epoch_time"
    ].mean()

    ax.bar(
        history["epoch"],
        history["epoch_time"],
        color="#2563EB",
        alpha=0.85
    )

    ax.axhline(
        average_time,
        color="#DC2626",
        linestyle="--",
        label=f"Average: {average_time:.2f} seconds"
    )

    ax.set_title(
        "Baseline CNN — Training Duration per Epoch",
        fontsize=16,
        fontweight="bold"
    )

    ax.set_xlabel("Epoch")

    ax.set_ylabel("Duration (Seconds)")

    ax.set_xticks(history["epoch"])

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.25
    )

    save_plot(
        fig,
        "baseline_epoch_duration.png"
    )


# ==============================
# Plot Combined Training Dashboard
# ==============================

def plot_training_dashboard(
    history,
    selected_row,
    best_loss_row
):

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(16, 11)
    )

    epochs = history["epoch"]

    selected_epoch = int(
        selected_row["epoch"]
    )

    # Loss curves
    axes[0, 0].plot(
        epochs,
        history["train_loss"],
        marker="o",
        color="#2563EB",
        label="Training"
    )

    axes[0, 0].plot(
        epochs,
        history["val_loss"],
        marker="s",
        color="#0D9488",
        label="Validation"
    )

    axes[0, 0].axvline(
        best_loss_row["epoch"],
        color="#D97706",
        linestyle="--",
        label="Minimum Validation Loss"
    )

    axes[0, 0].set_title(
        "Training and Validation Loss"
    )

    axes[0, 0].set_ylabel("Loss")

    axes[0, 0].legend()

    # Accuracy curves
    axes[0, 1].plot(
        epochs,
        history["train_accuracy"],
        marker="o",
        color="#2563EB",
        label="Training"
    )

    axes[0, 1].plot(
        epochs,
        history["val_accuracy"],
        marker="s",
        color="#0D9488",
        label="Validation"
    )

    axes[0, 1].axvline(
        selected_epoch,
        color="#D97706",
        linestyle="--",
        label="Selected Model Epoch"
    )

    axes[0, 1].set_title(
        "Training and Validation Accuracy"
    )

    axes[0, 1].set_ylabel("Accuracy (%)")

    axes[0, 1].legend()

    # Accuracy gap
    axes[1, 0].plot(
        epochs,
        history["accuracy_gap"],
        marker="o",
        color="#7C3AED"
    )

    axes[1, 0].axhline(
        0,
        color="gray",
        linestyle="--"
    )

    axes[1, 0].set_title(
        "Accuracy Generalization Gap"
    )

    axes[1, 0].set_ylabel(
        "Percentage Points"
    )

    # Loss gap
    axes[1, 1].plot(
        epochs,
        history["loss_gap"],
        marker="o",
        color="#DC2626"
    )

    axes[1, 1].axhline(
        0,
        color="gray",
        linestyle="--"
    )

    axes[1, 1].set_title(
        "Loss Generalization Gap"
    )

    axes[1, 1].set_ylabel("Loss Difference")

    for ax in axes.flatten():

        ax.set_xlabel("Epoch")

        ax.set_xticks(epochs)

        ax.grid(alpha=0.2)

    fig.suptitle(
        "Fashion-MNIST — Baseline CNN Training Dashboard",
        fontsize=20,
        fontweight="bold"
    )

    save_plot(
        fig,
        "baseline_training_dashboard.png"
    )


# ==============================
# Analyze Possible Overfitting
# ==============================

def analyze_overfitting(
    history,
    selected_row,
    best_loss_row
):

    first_row = history.iloc[0]

    final_row = history.iloc[-1]

    final_accuracy_gap = float(
        final_row["accuracy_gap"]
    )

    final_loss_gap = float(
        final_row["loss_gap"]
    )

    selected_epoch = int(
        selected_row["epoch"]
    )

    selected_history_row = history.loc[
        history["epoch"] == selected_epoch
    ].iloc[0]

    validation_loss_increase = float(
        final_row["val_loss"]
        - best_loss_row["val_loss"]
    )

    # Heuristic analysis only
    if (
        final_accuracy_gap > 5
        and validation_loss_increase > 0.02
        and final_row["train_loss"]
        < best_loss_row["train_loss"]
    ):

        assessment = (
            "Possible overfitting: training performance "
            "improves while validation loss increases."
        )

    elif final_accuracy_gap > 5:

        assessment = (
            "Noticeable generalization gap. "
            "Review training and validation curves."
        )

    elif final_accuracy_gap < -5:

        assessment = (
            "Validation accuracy exceeds training "
            "accuracy substantially. Review training "
            "conditions and metric calculations."
        )

    else:

        assessment = (
            "No strong overfitting signal detected "
            "by the selected heuristic."
        )

    summary = {

        "Model": "BaselineCNN",

        "Total Epochs":
            int(len(history)),

        "Selected Model Epoch":
            selected_epoch,

        "Selected Validation Accuracy":
            float(selected_row["val_accuracy"]),

        "Selected Validation Loss":
            float(selected_row["val_loss"]),

        "Selected Epoch Accuracy Gap":
            float(selected_history_row["accuracy_gap"]),

        "Minimum Validation Loss Epoch":
            int(best_loss_row["epoch"]),

        "Minimum Validation Loss":
            float(best_loss_row["val_loss"]),

        "Initial Training Accuracy":
            float(first_row["train_accuracy"]),

        "Final Training Accuracy":
            float(final_row["train_accuracy"]),

        "Initial Validation Accuracy":
            float(first_row["val_accuracy"]),

        "Final Validation Accuracy":
            float(final_row["val_accuracy"]),

        "Training Accuracy Improvement":
            float(
                final_row["train_accuracy"]
                - first_row["train_accuracy"]
            ),

        "Validation Accuracy Improvement":
            float(
                final_row["val_accuracy"]
                - first_row["val_accuracy"]
            ),

        "Final Accuracy Gap":
            final_accuracy_gap,

        "Final Loss Gap":
            final_loss_gap,

        "Maximum Accuracy Gap":
            float(history["accuracy_gap"].max()),

        "Average Accuracy Gap":
            float(history["accuracy_gap"].mean()),

        "Validation Loss Increase From Minimum":
            validation_loss_increase,

        "Overfitting Assessment":
            assessment
    }

    if "epoch_time" in history.columns:

        summary["Total Training Epoch Time Seconds"] = (
            float(history["epoch_time"].sum())
        )

        summary["Average Epoch Time Seconds"] = (
            float(history["epoch_time"].mean())
        )

    summary_df = pd.DataFrame(
        [summary]
    )

    csv_path = (
        METRICS_DIR /
        "baseline_training_analysis.csv"
    )

    json_path = (
        METRICS_DIR /
        "baseline_training_analysis.json"
    )

    summary_df.to_csv(
        csv_path,
        index=False,
        float_format="%.6f"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nTRAINING PERFORMANCE ANALYSIS")
    print("=" * 65)

    for key, value in summary.items():

        if isinstance(value, float):

            print(f"{key}: {value:.4f}")

        else:

            print(f"{key}: {value}")

    print(f"\nAnalysis CSV saved: {csv_path}")

    print(f"Analysis JSON saved: {json_path}")

    return summary


# ==============================
# Main Training Curve Pipeline
# ==============================

def run_training_curve_analysis():

    sns.set_theme(
        style="whitegrid"
    )

    print("\n" + "=" * 65)
    print("BASELINE CNN TRAINING CURVE ANALYSIS")
    print("=" * 65)

    # Load training history
    history = load_training_history()

    # Verify data
    verify_training_history(history)

    # Identify best epochs
    (
        selected_row,
        best_accuracy_row,
        best_loss_row
    ) = identify_best_epoch(history)

    # Calculate generalization gaps
    history = calculate_generalization_gaps(
        history
    )

    # Generate individual plots
    plot_loss_curves(
        history,
        best_loss_row
    )

    plot_accuracy_curves(
        history,
        selected_row
    )

    plot_accuracy_gap(history)

    plot_loss_gap(history)

    plot_epoch_duration(history)

    # Generate combined dashboard
    plot_training_dashboard(
        history,
        selected_row,
        best_loss_row
    )

    # Generate training analysis
    summary = analyze_overfitting(
        history,
        selected_row,
        best_loss_row
    )

    print("\n" + "=" * 65)
    print("TRAINING CURVE ANALYSIS COMPLETED")
    print("=" * 65)

    return history, summary


# ==============================
# Main Execution
# ==============================

if __name__ == "__main__":

    run_training_curve_analysis()
