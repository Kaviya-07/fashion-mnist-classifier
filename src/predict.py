import argparse
import json
import time

import torch
import pandas as pd
import matplotlib.pyplot as plt

from src.config import (
    DEVICE,
    MODEL_DIR,
    BEST_MODEL_PATH,
    CLASS_NAMES,
    NUM_CLASSES,
    IMAGE_SIZE,
    INPUT_CHANNELS,
    MEAN,
    STD,
    PLOTS_DIR,
    METRICS_DIR
)

from src.model import BaselineCNN
from src.improved_model import ImprovedCNN
from src.preprocess import preprocess_image


# ==============================
# Configuration
# ==============================

METADATA_PATH = MODEL_DIR / "best_model_metadata.json"

MODEL_ARCHITECTURES = {
    "BaselineCNN": BaselineCNN,
    "ImprovedCNN": ImprovedCNN
}


# ==============================
# Load Model Metadata
# ==============================

def load_model_metadata():

    if not METADATA_PATH.exists():

        raise FileNotFoundError(
            f"Model metadata not found: {METADATA_PATH}"
        )

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    model_name = metadata.get(
        "selected_model",
        metadata.get("model_name")
    )

    if model_name not in MODEL_ARCHITECTURES:

        raise ValueError(
            f"Unsupported model architecture: {model_name}"
        )

    if metadata["class_names"] != CLASS_NAMES:

        raise ValueError(
            "Model class names do not match configuration."
        )

    if metadata["image_size"] != IMAGE_SIZE:

        raise ValueError(
            "Model image size does not match configuration."
        )

    if metadata["input_channels"] != INPUT_CHANNELS:

        raise ValueError(
            "Model input channels do not match configuration."
        )

    if metadata["num_classes"] != NUM_CLASSES:

        raise ValueError(
            "Model class count does not match configuration."
        )

    if metadata["normalization_mean"] != list(MEAN):

        raise ValueError(
            "Normalization mean does not match."
        )

    if metadata["normalization_std"] != list(STD):

        raise ValueError(
            "Normalization standard deviation does not match."
        )

    return metadata


# ==============================
# Load Best Trained Model
# ==============================

def load_prediction_model(device=DEVICE):

    device = torch.device(device)

    metadata = load_model_metadata()

    if not BEST_MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model weights not found: {BEST_MODEL_PATH}"
        )

    model_name = metadata.get(
        "selected_model",
        metadata.get("model_name")
    )

    architecture = MODEL_ARCHITECTURES[model_name]

    model = architecture()

    state_dict = torch.load(
        BEST_MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model = model.to(device)

    model.eval()

    return model, metadata


# ==============================
# Predict from Input Tensor
# ==============================

def predict_tensor(model, tensor, top_k=3):

    if not 1 <= top_k <= NUM_CLASSES:

        raise ValueError(
            f"top_k must be between 1 and {NUM_CLASSES}."
        )

    expected_shape = (
        1,
        INPUT_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE
    )

    if tuple(tensor.shape) != expected_shape:

        raise ValueError(
            f"Expected tensor shape {expected_shape}, "
            f"received {tuple(tensor.shape)}."
        )

    if tensor.dtype != torch.float32:

        raise ValueError(
            "Input tensor must be float32."
        )

    if not torch.isfinite(tensor).all():

        raise ValueError(
            "Input tensor contains invalid values."
        )

    device = next(model.parameters()).device

    tensor = tensor.to(device)

    model.eval()

    if device.type == "cuda":

        torch.cuda.synchronize(device)

    start_time = time.perf_counter()

    with torch.inference_mode():

        logits = model(tensor)

        if tuple(logits.shape) != (1, NUM_CLASSES):

            raise RuntimeError(
                "Unexpected model output shape."
            )

        probabilities = torch.softmax(
            logits,
            dim=1
        )

    if device.type == "cuda":

        torch.cuda.synchronize(device)

    inference_time_ms = (
        time.perf_counter() - start_time
    ) * 1000

    probabilities = probabilities.squeeze(0).cpu()

    if not torch.isfinite(probabilities).all():

        raise RuntimeError(
            "Model returned invalid probabilities."
        )

    if not torch.isclose(
        probabilities.sum(),
        torch.tensor(1.0),
        atol=1e-6
    ):

        raise RuntimeError(
            "Class probabilities do not sum to 1."
        )

    top_probabilities, top_indices = torch.topk(
        probabilities,
        k=top_k
    )

    predicted_class_id = top_indices[0].item()

    confidence = top_probabilities[0].item()

    top_predictions = []

    for rank, (class_id, probability) in enumerate(
        zip(
            top_indices.tolist(),
            top_probabilities.tolist()
        ),
        start=1
    ):

        top_predictions.append({

            "rank": rank,

            "class_id": class_id,

            "class_name": CLASS_NAMES[class_id],

            "confidence": probability,

            "confidence_percentage":
                probability * 100
        })

    all_probabilities = [

        {
            "class_id": class_id,

            "class_name": class_name,

            "probability":
                probabilities[class_id].item(),

            "probability_percentage":
                probabilities[class_id].item() * 100
        }

        for class_id, class_name in enumerate(
            CLASS_NAMES
        )
    ]

    return {

        "predicted_class_id": predicted_class_id,

        "predicted_class":
            CLASS_NAMES[predicted_class_id],

        "confidence": confidence,

        "confidence_percentage":
            confidence * 100,

        "top_predictions": top_predictions,

        "all_probabilities": all_probabilities,

        "inference_time_ms": inference_time_ms,

        "device": str(device)
    }


# ==============================
# Complete Prediction Pipeline
# ==============================

def predict_image(
    image_source,
    model=None,
    metadata=None,
    background_mode="auto",
    fashion_mnist_input=False,
    top_k=3
):

    total_start_time = time.perf_counter()

    if model is None:

        model, metadata = load_prediction_model()

    elif metadata is None:

        metadata = load_model_metadata()

    device = next(model.parameters()).device

    preprocessing_start = time.perf_counter()

    tensor, processed_image, stages = preprocess_image(

        image_source,

        background_mode=background_mode,

        device=device,

        fashion_mnist_input=fashion_mnist_input
    )

    if device.type == "cuda":

        torch.cuda.synchronize(device)

    preprocessing_time_ms = (
        time.perf_counter() - preprocessing_start
    ) * 1000

    result = predict_tensor(
        model,
        tensor,
        top_k=top_k
    )

    result["model_name"] = metadata.get(
        "selected_model",
        metadata.get("model_name")
    )

    result["preprocessing_time_ms"] = (
        preprocessing_time_ms
    )

    result["total_time_ms"] = (
        time.perf_counter() - total_start_time
    ) * 1000

    result["input_shape"] = list(tensor.shape)

    return result, processed_image, stages


# ==============================
# Display Prediction Results
# ==============================

def display_prediction_results(result):

    print("\n" + "=" * 60)

    print("FASHION-MNIST PREDICTION RESULT")

    print("=" * 60)

    print(f"Model: {result['model_name']}")

    print(
        f"Predicted Class: "
        f"{result['predicted_class']}"
    )

    print(
        f"Confidence: "
        f"{result['confidence_percentage']:.2f}%"
    )

    print(f"Device: {result['device']}")

    print(f"Input Shape: {result['input_shape']}")

    print(
        f"Preprocessing Time: "
        f"{result['preprocessing_time_ms']:.2f} ms"
    )

    print(
        f"Inference Time: "
        f"{result['inference_time_ms']:.2f} ms"
    )

    print(
        f"Total Time: "
        f"{result['total_time_ms']:.2f} ms"
    )

    print("\nTOP PREDICTIONS")
    print("-" * 60)

    for prediction in result["top_predictions"]:

        print(
            f"{prediction['rank']}. "
            f"{prediction['class_name']}: "
            f"{prediction['confidence_percentage']:.2f}%"
        )

    print("\nALL CLASS PROBABILITIES")
    print("-" * 60)

    for item in result["all_probabilities"]:

        print(
            f"{item['class_name']:<15} "
            f"{item['probability_percentage']:.2f}%"
        )

    if result["confidence_percentage"] < 60:

        print(
            "\nWarning: Low model confidence. "
            "Try a clearer clothing image."
        )


# ==============================
# Visualize Prediction
# ==============================

def visualize_prediction(result, processed_image, stages):

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(17, 5)
    )

    # Original image
    axes[0].imshow(
        stages["Original"]
    )

    axes[0].set_title("Original Image")

    axes[0].axis("off")

    # Processed image
    axes[1].imshow(
        processed_image,
        cmap="gray",
        vmin=0,
        vmax=255,
        interpolation="nearest"
    )

    axes[1].set_title(
        "Processed Image (28 x 28)"
    )

    axes[1].axis("off")

    # Class probabilities
    probabilities = sorted(
        result["all_probabilities"],
        key=lambda item: item["probability"],
        reverse=True
    )

    names = [
        item["class_name"]
        for item in probabilities
    ]

    values = [
        item["probability_percentage"]
        for item in probabilities
    ]

    colors = [
        "#2563EB" if index == 0 else "#CBD5E1"
        for index in range(len(names))
    ]

    bars = axes[2].barh(
        names,
        values,
        color=colors
    )

    axes[2].invert_yaxis()

    axes[2].set_xlim(0, 115)

    axes[2].set_xlabel("Probability (%)")

    axes[2].set_title("Class Probabilities")

    axes[2].bar_label(
        bars,
        fmt="%.2f%%",
        padding=3,
        fontsize=9
    )

    fig.suptitle(

        f"Prediction: {result['predicted_class']} | "
        f"Confidence: "
        f"{result['confidence_percentage']:.2f}%",

        fontsize=17,

        fontweight="bold"
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.92]
    )

    save_path = (
        PLOTS_DIR / "inference_prediction.png"
    )

    fig.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"\nPrediction plot saved: {save_path}")


# ==============================
# Save Prediction Results
# ==============================

def save_prediction_results(result):

    json_path = (
        METRICS_DIR / "inference_result.json"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            indent=4,
            allow_nan=False
        )

    probabilities_df = pd.DataFrame(
        result["all_probabilities"]
    )

    probabilities_df = probabilities_df.sort_values(
        "probability",
        ascending=False
    )

    csv_path = (
        METRICS_DIR / "inference_probabilities.csv"
    )

    probabilities_df.to_csv(
        csv_path,
        index=False
    )

    print(f"Prediction JSON saved: {json_path}")

    print(f"Probability CSV saved: {csv_path}")


# ==============================
# Command Line Execution
# ==============================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Fashion-MNIST Clothing Prediction"
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to input clothing image"
    )

    parser.add_argument(
        "--background",
        choices=["auto", "light", "dark"],
        default="auto"
    )

    parser.add_argument(
        "--fashion-mnist",
        action="store_true"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3
    )

    args = parser.parse_args()

    model, metadata = load_prediction_model()

    result, processed_image, stages = predict_image(

        args.image,

        model=model,

        metadata=metadata,

        background_mode=args.background,

        fashion_mnist_input=args.fashion_mnist,

        top_k=args.top_k
    )

    display_prediction_results(result)

    visualize_prediction(
        result,
        processed_image,
        stages
    )

    save_prediction_results(result)

    print("\n" + "=" * 60)

    print("PREDICTION COMPLETED SUCCESSFULLY")

    print("=" * 60)
