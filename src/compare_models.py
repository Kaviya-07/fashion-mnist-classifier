"""Build a like-for-like test-set comparison of the two trained CNNs."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import CLASS_NAMES, METRICS_DIR, MODEL_DIR, PLOTS_DIR


def _read_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Required evaluation file is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _read_first_row(path):
    if not path.exists():
        raise FileNotFoundError(f"Required summary file is missing: {path}")
    return pd.read_csv(path).iloc[0].to_dict()


def compare_models():
    baseline_test = _read_json(METRICS_DIR / "baseline_evaluation_summary.json")
    improved_test = _read_json(METRICS_DIR / "improved_test_evaluation_summary.json")
    baseline_training = _read_first_row(METRICS_DIR / "baseline_training_summary.csv")
    improved_training = _read_first_row(METRICS_DIR / "improved_training_summary.csv")
    baseline_metadata = _read_json(MODEL_DIR / "baseline_model_metadata.json")
    improved_metadata = _read_json(MODEL_DIR / "improved_model_metadata.json")

    models = [
        ("BaselineCNN", baseline_test, baseline_training, baseline_metadata),
        ("ImprovedCNN", improved_test, improved_training, improved_metadata),
    ]
    rows = []
    for name, test, training, metadata in models:
        rows.append({
            "Model": name,
            "Test Images": int(test["Test Images"]),
            "Test Accuracy (%)": float(test["Test Accuracy Percentage"]),
            "Test Loss": float(test["Test Loss"]),
            "Macro Precision (%)": float(test["Macro Precision"] * 100),
            "Macro Recall (%)": float(test["Macro Recall"] * 100),
            "Macro F1 (%)": float(test["Macro F1 Score"] * 100),
            "Weighted F1 (%)": float(test["Weighted F1 Score"] * 100),
            "Validation Accuracy (%)": float(metadata["best_validation_accuracy"]),
            "Best Epoch": int(metadata["best_epoch"]),
            "Epochs Completed": int(training["Epochs Completed"]),
            "Trainable Parameters": int(metadata["trainable_parameters"]),
            "Training Time (minutes)": float(training["Total Training Time Minutes"]),
            "Evaluation Time (seconds)": float(test["Evaluation Time Seconds"]),
        })

    comparison = pd.DataFrame(rows)
    output_csv = METRICS_DIR / "model_performance_comparison.csv"
    comparison.to_csv(output_csv, index=False, float_format="%.4f")

    colors = ["#91A0B5", "#4B91E2"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    x = np.arange(len(comparison))
    width = 0.34
    axes[0].bar(x - width / 2, comparison["Test Accuracy (%)"], width, label="Accuracy", color=colors[0])
    axes[0].bar(x + width / 2, comparison["Macro F1 (%)"], width, label="Macro F1", color=colors[1])
    axes[0].set_xticks(x, comparison["Model"])
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Score (%)")
    axes[0].set_title("Held-out Test Performance")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=0.2)
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.2f", padding=2, fontsize=8)

    axes[1].bar(comparison["Model"], comparison["Trainable Parameters"] / 1000, color=colors)
    axes[1].set_ylabel("Parameters (thousands)")
    axes[1].set_title("Model Size")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].grid(axis="y", alpha=0.2)
    axes[2].bar(comparison["Model"], comparison["Training Time (minutes)"], color=colors)
    axes[2].set_ylabel("Minutes")
    axes[2].set_title("Training Time")
    axes[2].tick_params(axis="x", rotation=15)
    axes[2].grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "model_performance_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    axes[0].bar(comparison["Model"], comparison["Trainable Parameters"] / 1000, color=colors)
    axes[0].set_ylabel("Parameters (thousands)")
    axes[0].set_title("Trainable Parameters")
    axes[0].tick_params(axis="x", rotation=12)
    axes[0].grid(axis="y", alpha=0.2)
    axes[1].bar(comparison["Model"], comparison["Training Time (minutes)"], color=colors)
    axes[1].set_ylabel("Minutes")
    axes[1].set_title("Training Time")
    axes[1].tick_params(axis="x", rotation=12)
    axes[1].grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "model_efficiency_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    baseline_class = pd.read_csv(METRICS_DIR / "baseline_classification_report.csv", index_col="Class")
    improved_class = pd.read_csv(METRICS_DIR / "improved_test_classification_report.csv", index_col="Class")
    classes = [name for name in CLASS_NAMES if name in baseline_class.index and name in improved_class.index]
    classwise = pd.DataFrame({
        "Class": classes,
        "BaselineCNN F1 (%)": baseline_class.loc[classes, "f1-score"].to_numpy() * 100,
        "ImprovedCNN F1 (%)": improved_class.loc[classes, "f1-score"].to_numpy() * 100,
    })
    classwise.to_csv(METRICS_DIR / "model_classwise_f1_comparison.csv", index=False, float_format="%.4f")
    fig, ax = plt.subplots(figsize=(11, 5.4))
    y = np.arange(len(classes))
    ax.barh(y - width / 2, classwise["BaselineCNN F1 (%)"], height=width, label="BaselineCNN", color=colors[0])
    ax.barh(y + width / 2, classwise["ImprovedCNN F1 (%)"], height=width, label="ImprovedCNN", color=colors[1])
    ax.set_yticks(y, classes)
    ax.set_xlim(0, 105)
    ax.set_xlabel("F1 score (%)")
    ax.set_title("Per-class F1 on the Held-out Test Set")
    ax.legend(frameon=False)
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "model_classwise_f1_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(comparison.to_string(index=False))
    print(f"Saved: {output_csv}")
    return comparison


if __name__ == "__main__":
    compare_models()
