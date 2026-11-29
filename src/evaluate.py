import json
import time

import torch
import torch.nn as nn
import numpy as np
import pandas as pd

from tqdm import tqdm

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_score,
    recall_score,
    f1_score
)

from src.config import (
    DEVICE,
    NUM_CLASSES,
    CLASS_NAMES,
    METRICS_DIR,
    RANDOM_SEED,
    BASELINE_MODEL_PATH
)

from src.dataloader import create_dataloaders

from src.save_model import load_baseline_model

from src.utils import set_seed


# ==============================
# Output File Paths
# ==============================

CLASSIFICATION_REPORT_PATH = (
    METRICS_DIR /
    "baseline_classification_report.csv"
)

EVALUATION_SUMMARY_PATH = (
    METRICS_DIR /
    "baseline_evaluation_summary.csv"
)

EVALUATION_JSON_PATH = (
    METRICS_DIR /
    "baseline_evaluation_summary.json"
)

PREDICTIONS_PATH = (
    METRICS_DIR /
    "baseline_test_predictions.csv"
)

CLASS_ACCURACY_PATH = (
    METRICS_DIR /
    "baseline_class_accuracy.csv"
)

METADATA_PATH = (
    BASELINE_MODEL_PATH.parent /
    "baseline_model_metadata.json"
)


# ==============================
# Display Evaluation Configuration
# ==============================

def display_evaluation_config(
    model,
    test_loader
):

    print("\n" + "=" * 65)
    print("FASHION-MNIST BASELINE CNN EVALUATION")
    print("=" * 65)

    print(
        f"Model          : "
        f"{model.__class__.__name__}"
    )

    print(f"Device         : {DEVICE}")

    print(
        f"Model File     : "
        f"{BASELINE_MODEL_PATH.name}"
    )

    print(
        f"Test Images    : "
        f"{len(test_loader.dataset):,}"
    )

    print(
        f"Batch Size     : "
        f"{test_loader.batch_size}"
    )

    print(
        f"Test Batches   : "
        f"{len(test_loader)}"
    )

    print(f"Classes        : {NUM_CLASSES}")

    print(f"Training Mode  : {model.training}")

    print("=" * 65)


# ==============================
# Evaluate Model
# ==============================

def evaluate_model(
    model,
    test_loader,
    criterion,
    device=DEVICE
):
    """
    Evaluate a trained model on test data.

    Returns:
        Test loss, true labels, predicted labels,
        confidence scores and probabilities.
    """

    model.eval()

    running_loss = 0.0

    total_samples = 0

    all_labels = []

    all_predictions = []

    all_confidences = []

    all_probabilities = []

    progress_bar = tqdm(
        test_loader,
        desc="Testing",
        leave=True
    )

    with torch.inference_mode():

        for images, labels in progress_bar:

            images = images.to(device)

            labels = labels.to(device)

            # Forward propagation
            logits = model(images)

            # Calculate test loss
            loss = criterion(
                logits,
                labels
            )

            if not torch.isfinite(loss).item():

                raise RuntimeError(
                    "Non-finite test loss detected."
                )

            # Convert logits to probabilities
            probabilities = torch.softmax(
                logits,
                dim=1
            )

            # Find predicted class and confidence
            confidences, predictions = (
                probabilities.max(dim=1)
            )

            batch_size = labels.size(0)

            running_loss += (
                loss.item() * batch_size
            )

            total_samples += batch_size

            # Store evaluation results
            all_labels.extend(
                labels.cpu().tolist()
            )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_confidences.extend(
                confidences.cpu().tolist()
            )

            all_probabilities.append(
                probabilities.cpu().numpy()
            )

            progress_bar.set_postfix(
                loss=f"{running_loss / total_samples:.4f}"
            )

    if total_samples == 0:

        raise RuntimeError(
            "Test DataLoader is empty."
        )

    test_loss = (
        running_loss / total_samples
    )

    all_labels = np.asarray(
        all_labels,
        dtype=np.int64
    )

    all_predictions = np.asarray(
        all_predictions,
        dtype=np.int64
    )

    all_confidences = np.asarray(
        all_confidences,
        dtype=np.float32
    )

    all_probabilities = np.concatenate(
        all_probabilities,
        axis=0
    )

    return (
        test_loss,
        all_labels,
        all_predictions,
        all_confidences,
        all_probabilities
    )


# ==============================
# Verify Evaluation Results
# ==============================

def verify_evaluation_results(
    test_loss,
    labels,
    predictions,
    confidences,
    probabilities,
    expected_samples
):

    assert len(labels) == expected_samples

    assert len(predictions) == expected_samples

    assert len(confidences) == expected_samples

    assert probabilities.shape == (
        expected_samples,
        NUM_CLASSES
    )

    assert np.isfinite(test_loss)

    assert test_loss >= 0

    assert np.isfinite(probabilities).all()

    assert np.all(labels >= 0)

    assert np.all(labels < NUM_CLASSES)

    assert np.all(predictions >= 0)

    assert np.all(predictions < NUM_CLASSES)

    assert np.all(confidences >= 0)

    assert np.all(confidences <= 1)

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-6
    )

    print("\nEVALUATION VERIFICATION")
    print("-" * 50)

    print(
        f"Actual Labels Shape : "
        f"{labels.shape}"
    )

    print(
        f"Predictions Shape   : "
        f"{predictions.shape}"
    )

    print(
        f"Probabilities Shape : "
        f"{probabilities.shape}"
    )

    print(
        f"Confidence Shape    : "
        f"{confidences.shape}"
    )

    print(
        "Evaluation results verified successfully!"
    )


# ==============================
# Calculate Overall Metrics
# ==============================

def calculate_metrics(
    labels,
    predictions,
    test_loss,
    evaluation_time
):

    class_ids = list(
        range(NUM_CLASSES)
    )

    accuracy = accuracy_score(
        labels,
        predictions
    )

    macro_precision = precision_score(
        labels,
        predictions,
        labels=class_ids,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        labels,
        predictions,
        labels=class_ids,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        labels,
        predictions,
        labels=class_ids,
        average="macro",
        zero_division=0
    )

    weighted_precision = precision_score(
        labels,
        predictions,
        labels=class_ids,
        average="weighted",
        zero_division=0
    )

    weighted_recall = recall_score(
        labels,
        predictions,
        labels=class_ids,
        average="weighted",
        zero_division=0
    )

    weighted_f1 = f1_score(
        labels,
        predictions,
        labels=class_ids,
        average="weighted",
        zero_division=0
    )

    correct_predictions = int(
        np.sum(labels == predictions)
    )

    incorrect_predictions = int(
        np.sum(labels != predictions)
    )

    metrics = {
        "Model": "BaselineCNN",

        "Test Images":
            int(len(labels)),

        "Correct Predictions":
            correct_predictions,

        "Incorrect Predictions":
            incorrect_predictions,

        "Test Accuracy":
            float(accuracy),

        "Test Accuracy Percentage":
            float(accuracy * 100),

        "Test Loss":
            float(test_loss),

        "Macro Precision":
            float(macro_precision),

        "Macro Recall":
            float(macro_recall),

        "Macro F1 Score":
            float(macro_f1),

        "Weighted Precision":
            float(weighted_precision),

        "Weighted Recall":
            float(weighted_recall),

        "Weighted F1 Score":
            float(weighted_f1),

        "Evaluation Time Seconds":
            float(evaluation_time),

        "Images Per Second":
            float(
                len(labels) /
                max(evaluation_time, 1e-9)
            ),

        "Device":
            str(DEVICE)
    }

    # Include training metadata if available
    if METADATA_PATH.exists():

        with open(
            METADATA_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        metrics["Best Epoch"] = (
            metadata.get("best_epoch")
        )

        metrics["Best Validation Accuracy"] = (
            metadata.get(
                "best_validation_accuracy"
            )
        )

    return metrics


# ==============================
# Generate Classification Report
# ==============================

def generate_classification_report(
    labels,
    predictions
):

    class_ids = list(
        range(NUM_CLASSES)
    )

    report_text = classification_report(
        labels,
        predictions,
        labels=class_ids,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0
    )

    print("\nCLASSIFICATION REPORT")
    print("=" * 70)

    print(report_text)

    report_dict = classification_report(
        labels,
        predictions,
        labels=class_ids,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    # Keep class and average rows
    row_names = (
        CLASS_NAMES +
        ["macro avg", "weighted avg"]
    )

    report_df = pd.DataFrame.from_dict(
        {
            name: report_dict[name]

            for name in row_names
        },
        orient="index"
    )

    report_df.index.name = "Class"

    report_df["support"] = (
        report_df["support"].astype(int)
    )

    report_df.to_csv(
        CLASSIFICATION_REPORT_PATH,
        float_format="%.6f"
    )

    print(
        f"Classification report saved: "
        f"{CLASSIFICATION_REPORT_PATH}"
    )

    return report_df


# ==============================
# Calculate Per-Class Accuracy
# ==============================

def calculate_class_accuracy(
    labels,
    predictions
):

    records = []

    for class_id, class_name in enumerate(
        CLASS_NAMES
    ):

        class_mask = (
            labels == class_id
        )

        total_images = int(
            class_mask.sum()
        )

        correct_images = int(
            np.sum(
                predictions[class_mask]
                == class_id
            )
        )

        incorrect_images = (
            total_images - correct_images
        )

        class_accuracy = (
            correct_images / total_images * 100

            if total_images > 0

            else 0.0
        )

        records.append({
            "Class ID":
                class_id,

            "Class Name":
                class_name,

            "Total Images":
                total_images,

            "Correct Predictions":
                correct_images,

            "Incorrect Predictions":
                incorrect_images,

            "Class Accuracy Percentage":
                class_accuracy
        })

    class_accuracy_df = pd.DataFrame(
        records
    )

    class_accuracy_df.to_csv(
        CLASS_ACCURACY_PATH,
        index=False,
        float_format="%.4f"
    )

    print("\nPER-CLASS ACCURACY")
    print("=" * 70)

    print(
        class_accuracy_df.to_string(
            index=False
        )
    )

    print(
        f"\nClass accuracy saved: "
        f"{CLASS_ACCURACY_PATH}"
    )

    return class_accuracy_df


# ==============================
# Save Individual Predictions
# ==============================

def save_test_predictions(
    labels,
    predictions,
    confidences,
    probabilities
):

    predictions_df = pd.DataFrame({

        "Image Index":
            np.arange(len(labels)),

        "Actual Class ID":
            labels,

        "Actual Class":
            [
                CLASS_NAMES[label]
                for label in labels
            ],

        "Predicted Class ID":
            predictions,

        "Predicted Class":
            [
                CLASS_NAMES[prediction]
                for prediction in predictions
            ],

        "Confidence":
            confidences,

        "Confidence Percentage":
            confidences * 100,

        "Correct Prediction":
            labels == predictions
    })

    # Save probabilities for all 10 classes
    for class_id in range(NUM_CLASSES):

        predictions_df[
            f"Probability_{class_id}"
        ] = probabilities[:, class_id]

    predictions_df.to_csv(
        PREDICTIONS_PATH,
        index=False,
        float_format="%.6f"
    )

    print(
        f"\nTest predictions saved: "
        f"{PREDICTIONS_PATH}"
    )

    print(
        f"Total predictions saved: "
        f"{len(predictions_df):,}"
    )

    return predictions_df


# ==============================
# Display Overall Results
# ==============================

def display_evaluation_results(
    metrics,
    class_accuracy_df
):

    print("\n" + "=" * 65)
    print("BASELINE CNN TEST RESULTS")
    print("=" * 65)

    print(
        f"Test Images          : "
        f"{metrics['Test Images']:,}"
    )

    print(
        f"Correct Predictions  : "
        f"{metrics['Correct Predictions']:,}"
    )

    print(
        f"Incorrect Predictions: "
        f"{metrics['Incorrect Predictions']:,}"
    )

    print(
        f"Test Accuracy        : "
        f"{metrics['Test Accuracy Percentage']:.2f}%"
    )

    print(
        f"Test Loss            : "
        f"{metrics['Test Loss']:.4f}"
    )

    print(
        f"Macro Precision      : "
        f"{metrics['Macro Precision']:.4f}"
    )

    print(
        f"Macro Recall         : "
        f"{metrics['Macro Recall']:.4f}"
    )

    print(
        f"Macro F1 Score       : "
        f"{metrics['Macro F1 Score']:.4f}"
    )

    print(
        f"Weighted Precision   : "
        f"{metrics['Weighted Precision']:.4f}"
    )

    print(
        f"Weighted Recall      : "
        f"{metrics['Weighted Recall']:.4f}"
    )

    print(
        f"Weighted F1 Score    : "
        f"{metrics['Weighted F1 Score']:.4f}"
    )

    print(
        f"Evaluation Time      : "
        f"{metrics['Evaluation Time Seconds']:.2f} seconds"
    )

    print(
        f"Images Per Second    : "
        f"{metrics['Images Per Second']:.2f}"
    )

    best_class = class_accuracy_df.loc[
        class_accuracy_df[
            "Class Accuracy Percentage"
        ].idxmax()
    ]

    worst_class = class_accuracy_df.loc[
        class_accuracy_df[
            "Class Accuracy Percentage"
        ].idxmin()
    ]

    print("\nCLASS PERFORMANCE SUMMARY")
    print("-" * 50)

    print(
        f"Best Performing Class : "
        f"{best_class['Class Name']} "
        f"({best_class['Class Accuracy Percentage']:.2f}%)"
    )

    print(
        f"Lowest Performing Class: "
        f"{worst_class['Class Name']} "
        f"({worst_class['Class Accuracy Percentage']:.2f}%)"
    )

    print("=" * 65)


# ==============================
# Save Evaluation Summary
# ==============================

def save_evaluation_summary(metrics):

    summary_df = pd.DataFrame(
        [metrics]
    )

    summary_df.to_csv(
        EVALUATION_SUMMARY_PATH,
        index=False,
        float_format="%.6f"
    )

    with open(
        EVALUATION_JSON_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    print(
        f"\nEvaluation summary CSV saved: "
        f"{EVALUATION_SUMMARY_PATH}"
    )

    print(
        f"Evaluation summary JSON saved: "
        f"{EVALUATION_JSON_PATH}"
    )

    return summary_df


# ==============================
# Main Evaluation Pipeline
# ==============================

def evaluate_baseline():

    set_seed(RANDOM_SEED)

    # Load trained baseline model
    model = load_baseline_model()

    # Load reserved test dataset
    _, _, test_loader = (
        create_dataloaders(
            augment=False
        )
    )

    assert len(test_loader.dataset) == 10000

    # Initialize loss function
    criterion = nn.CrossEntropyLoss()

    display_evaluation_config(
        model,
        test_loader
    )

    start_time = time.perf_counter()

    # Evaluate all test images
    (
        test_loss,
        labels,
        predictions,
        confidences,
        probabilities
    ) = evaluate_model(
        model,
        test_loader,
        criterion,
        device=DEVICE
    )

    evaluation_time = (
        time.perf_counter()
        - start_time
    )

    # Verify evaluation results
    verify_evaluation_results(
        test_loss,
        labels,
        predictions,
        confidences,
        probabilities,
        expected_samples=len(
            test_loader.dataset
        )
    )

    # Calculate overall metrics
    metrics = calculate_metrics(
        labels,
        predictions,
        test_loss,
        evaluation_time
    )

    # Generate classification report
    generate_classification_report(
        labels,
        predictions
    )

    # Calculate class-level accuracy
    class_accuracy_df = (
        calculate_class_accuracy(
            labels,
            predictions
        )
    )

    # Save individual predictions
    save_test_predictions(
        labels,
        predictions,
        confidences,
        probabilities
    )

    # Display final results
    display_evaluation_results(
        metrics,
        class_accuracy_df
    )

    # Save evaluation summary
    save_evaluation_summary(
        metrics
    )

    print("\n" + "=" * 65)
    print("BASELINE CNN EVALUATION COMPLETED")
    print("=" * 65)

    return metrics


# ==============================
# Main Execution
# ==============================

if __name__ == "__main__":

    evaluate_baseline()
