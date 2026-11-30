"""Evaluate the selected ImprovedCNN on Fashion-MNIST's held-out test set."""

import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch import nn

from src.config import (
    BEST_MODEL_PATH,
    CLASS_NAMES,
    DEVICE,
    METRICS_DIR,
    MODEL_DIR,
    NUM_CLASSES,
    PLOTS_DIR,
    RANDOM_SEED,
)
from src.dataloader import create_dataloaders
from src.evaluate import evaluate_model, verify_evaluation_results
from src.improved_model import ImprovedCNN
from src.utils import count_parameters, set_seed


def load_improved_model():
    metadata_path = MODEL_DIR / "best_model_metadata.json"
    if not BEST_MODEL_PATH.exists() or not metadata_path.exists():
        raise FileNotFoundError("Selected model weights and metadata are required.")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    selected_name = metadata.get("selected_model", metadata.get("model_name"))
    if selected_name != "ImprovedCNN":
        raise ValueError(
            f"Expected selected ImprovedCNN, found {selected_name}. "
            "Select the improved model before evaluating it."
        )

    model = ImprovedCNN()
    state = torch.load(BEST_MODEL_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(DEVICE).eval(), metadata


def evaluate_improved():
    set_seed(RANDOM_SEED)
    model, metadata = load_improved_model()
    _, _, test_loader = create_dataloaders(augment=False)
    if len(test_loader.dataset) != 10000:
        raise ValueError(f"Expected 10,000 test images, got {len(test_loader.dataset)}")

    started = time.perf_counter()
    loss, labels, predictions, confidences, probabilities = evaluate_model(
        model, test_loader, nn.CrossEntropyLoss(), device=DEVICE
    )
    elapsed = time.perf_counter() - started
    verify_evaluation_results(
        loss, labels, predictions, confidences, probabilities,
        expected_samples=len(test_loader.dataset),
    )

    class_ids = list(range(NUM_CLASSES))
    accuracy = accuracy_score(labels, predictions)
    metrics = {
        "Model": "ImprovedCNN",
        "Test Images": int(len(labels)),
        "Correct Predictions": int((labels == predictions).sum()),
        "Incorrect Predictions": int((labels != predictions).sum()),
        "Test Accuracy": float(accuracy),
        "Test Accuracy Percentage": float(accuracy * 100),
        "Test Loss": float(loss),
        "Macro Precision": float(precision_score(labels, predictions, labels=class_ids, average="macro", zero_division=0)),
        "Macro Recall": float(recall_score(labels, predictions, labels=class_ids, average="macro", zero_division=0)),
        "Macro F1 Score": float(f1_score(labels, predictions, labels=class_ids, average="macro", zero_division=0)),
        "Weighted Precision": float(precision_score(labels, predictions, labels=class_ids, average="weighted", zero_division=0)),
        "Weighted Recall": float(recall_score(labels, predictions, labels=class_ids, average="weighted", zero_division=0)),
        "Weighted F1 Score": float(f1_score(labels, predictions, labels=class_ids, average="weighted", zero_division=0)),
        "Evaluation Time Seconds": float(elapsed),
        "Images Per Second": float(len(labels) / max(elapsed, 1e-9)),
        "Device": str(DEVICE),
        "Best Epoch": metadata.get("best_epoch"),
        "Best Validation Accuracy": metadata.get("best_validation_accuracy"),
        "Trainable Parameters": count_parameters(model),
    }

    summary_path = METRICS_DIR / "improved_test_evaluation_summary.json"
    summary_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame([metrics]).to_csv(
        METRICS_DIR / "improved_test_evaluation_summary.csv", index=False
    )

    report = classification_report(
        labels, predictions, labels=class_ids, target_names=CLASS_NAMES,
        output_dict=True, zero_division=0,
    )
    report_rows = pd.DataFrame.from_dict(
        {name: report[name] for name in CLASS_NAMES + ["macro avg", "weighted avg"]},
        orient="index",
    )
    report_rows.index.name = "Class"
    report_rows.index.name = "Class"
    report_rows.to_csv(METRICS_DIR / "improved_test_classification_report.csv", float_format="%.6f")

    matrix = confusion_matrix(labels, predictions, labels=class_ids)
    pd.DataFrame(matrix, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
        METRICS_DIR / "improved_test_confusion_matrix.csv"
    )
    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set(
        xticks=class_ids, yticks=class_ids,
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
        xlabel="Predicted label", ylabel="True label",
        title="ImprovedCNN Confusion Matrix (Test Set)",
    )
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")
    threshold = matrix.max() / 2
    for row in range(NUM_CLASSES):
        for col in range(NUM_CLASSES):
            ax.text(col, row, f"{matrix[row, col]}", ha="center", va="center",
                    color="white" if matrix[row, col] > threshold else "#172033", fontsize=8)
    fig.colorbar(image, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "improved_test_confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    predictions_frame = pd.DataFrame({
        "Image Index": np.arange(len(labels)),
        "Actual Class ID": labels,
        "Actual Class": [CLASS_NAMES[i] for i in labels],
        "Predicted Class ID": predictions,
        "Predicted Class": [CLASS_NAMES[i] for i in predictions],
        "Confidence": confidences,
        "Correct Prediction": labels == predictions,
    })
    predictions_frame.to_csv(METRICS_DIR / "improved_test_predictions.csv", index=False, float_format="%.6f")

    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    evaluate_improved()
