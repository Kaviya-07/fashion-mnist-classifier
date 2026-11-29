import json

import torch
import pandas as pd

from src.config import (
    DEVICE,
    MODEL_DIR,
    METRICS_DIR,
    BASELINE_MODEL_PATH,
    INPUT_CHANNELS,
    IMAGE_SIZE,
    NUM_CLASSES,
    CLASS_NAMES,
    MEAN,
    STD,
    RANDOM_SEED
)

from src.model import BaselineCNN

from src.dataloader import create_dataloaders

from src.utils import (
    set_seed,
    count_parameters
)


# ==============================
# File Paths
# ==============================

BEST_CHECKPOINT_PATH = (
    MODEL_DIR / "baseline_best_checkpoint.pt"
)

METADATA_PATH = (
    MODEL_DIR / "baseline_model_metadata.json"
)

VERIFICATION_PATH = (
    METRICS_DIR / "model_export_verification.csv"
)


# ==============================
# Load Best Training Checkpoint
# ==============================

def load_best_checkpoint():

    if not BEST_CHECKPOINT_PATH.exists():

        raise FileNotFoundError(
            f"Checkpoint not found: "
            f"{BEST_CHECKPOINT_PATH}\n"
            "Complete Step 13 before exporting."
        )

    checkpoint = torch.load(
        BEST_CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    required_keys = [
        "model_name",
        "model_state_dict",
        "epoch",
        "best_epoch",
        "best_val_accuracy",
        "best_val_loss"
    ]

    for key in required_keys:

        if key not in checkpoint:

            raise KeyError(
                f"Missing checkpoint key: {key}"
            )

    if checkpoint["model_name"] != "BaselineCNN":

        raise ValueError(
            "Checkpoint architecture is not BaselineCNN."
        )

    if checkpoint["epoch"] != checkpoint["best_epoch"]:

        raise ValueError(
            "Checkpoint does not contain the best epoch."
        )

    print("\nBEST CHECKPOINT INFORMATION")
    print("-" * 50)

    print(
        f"Model: "
        f"{checkpoint['model_name']}"
    )

    print(
        f"Best Epoch: "
        f"{checkpoint['best_epoch']}"
    )

    print(
        f"Best Validation Accuracy: "
        f"{checkpoint['best_val_accuracy']:.2f}%"
    )

    print(
        f"Best Validation Loss: "
        f"{checkpoint['best_val_loss']:.4f}"
    )

    return checkpoint


# ==============================
# Export Model Weights
# ==============================

def export_model_weights(checkpoint):

    model = BaselineCNN()

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.eval()

    # Save using a temporary file
    temporary_path = (
        BASELINE_MODEL_PATH.with_suffix(".tmp")
    )

    torch.save(
        model.state_dict(),
        temporary_path
    )

    temporary_path.replace(
        BASELINE_MODEL_PATH
    )

    print("\nMODEL EXPORT")
    print("-" * 50)

    print(
        f"Model weights saved: "
        f"{BASELINE_MODEL_PATH}"
    )

    print(
        f"Trainable Parameters: "
        f"{count_parameters(model):,}"
    )

    return model


# ==============================
# Load Exported Model
# ==============================

def load_baseline_model(
    model_path=BASELINE_MODEL_PATH,
    device=DEVICE
):

    if not model_path.exists():

        raise FileNotFoundError(
            f"Model weights not found: "
            f"{model_path}"
        )

    model = BaselineCNN()

    state_dict = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model = model.to(device)

    model.eval()

    return model


# ==============================
# Verify Model Parameters
# ==============================

def verify_model_parameters(
    original_model,
    loaded_model
):

    original_state = (
        original_model.state_dict()
    )

    loaded_state = (
        loaded_model.state_dict()
    )

    assert (
        original_state.keys()
        == loaded_state.keys()
    ), "Model parameter keys do not match."

    verified_tensors = 0

    for name in original_state:

        original_tensor = (
            original_state[name].detach().cpu()
        )

        loaded_tensor = (
            loaded_state[name].detach().cpu()
        )

        assert torch.equal(
            original_tensor,
            loaded_tensor
        ), f"Parameter mismatch: {name}"

        verified_tensors += 1

    print("\nMODEL PARAMETER VERIFICATION")
    print("-" * 50)

    print(
        f"Verified Parameter Tensors: "
        f"{verified_tensors}"
    )

    print("All model parameters match exactly!")

    return verified_tensors


# ==============================
# Verify Model Predictions
# ==============================

def verify_model_predictions(
    original_model,
    loaded_model
):

    original_model = (
        original_model.to(DEVICE)
    )

    loaded_model = (
        loaded_model.to(DEVICE)
    )

    original_model.eval()

    loaded_model.eval()

    # Generate identical dummy input
    dummy_input = torch.randn(
        16,
        INPUT_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=DEVICE
    )

    with torch.inference_mode():

        original_output = (
            original_model(dummy_input)
        )

        loaded_output = (
            loaded_model(dummy_input)
        )

    assert original_output.shape == (
        16,
        NUM_CLASSES
    )

    assert torch.isfinite(
        original_output
    ).all().item()

    assert torch.isfinite(
        loaded_output
    ).all().item()

    assert torch.allclose(
        original_output,
        loaded_output,
        atol=1e-6,
        rtol=1e-5
    ), "Model predictions do not match."

    max_difference = (
        original_output - loaded_output
    ).abs().max().item()

    print("\nPREDICTION VERIFICATION")
    print("-" * 50)

    print(
        f"Original Output Shape: "
        f"{original_output.shape}"
    )

    print(
        f"Loaded Output Shape: "
        f"{loaded_output.shape}"
    )

    print(
        f"Maximum Logit Difference: "
        f"{max_difference:.10f}"
    )

    print("Prediction verification successful!")

    return max_difference


# ==============================
# Verify Real Validation Images
# ==============================

def verify_real_images(
    original_model,
    loaded_model
):

    _, val_loader, _ = (
        create_dataloaders(
            augment=False
        )
    )

    images, labels = next(
        iter(val_loader)
    )

    images = images.to(DEVICE)

    labels = labels.to(DEVICE)

    original_model.eval()

    loaded_model.eval()

    with torch.inference_mode():

        original_logits = (
            original_model(images)
        )

        loaded_logits = (
            loaded_model(images)
        )

        original_predictions = (
            original_logits.argmax(dim=1)
        )

        loaded_predictions = (
            loaded_logits.argmax(dim=1)
        )

    assert torch.allclose(
        original_logits,
        loaded_logits,
        atol=1e-6,
        rtol=1e-5
    ), "Validation logits do not match."

    assert torch.equal(
        original_predictions,
        loaded_predictions
    ), "Validation predictions do not match."

    matching_predictions = (
        original_predictions
        == loaded_predictions
    ).sum().item()

    total_images = labels.size(0)

    correct_predictions = (
        loaded_predictions == labels
    ).sum().item()

    batch_accuracy = (
        correct_predictions
        / total_images
        * 100
    )

    print("\nREAL IMAGE VERIFICATION")
    print("-" * 50)

    print(f"Images Verified: {total_images}")

    print(
        f"Matching Predictions: "
        f"{matching_predictions}/{total_images}"
    )

    print(
        f"Validation Batch Accuracy: "
        f"{batch_accuracy:.2f}%"
    )

    print("\nSample Predictions:")

    for index in range(
        min(5, total_images)
    ):

        actual = CLASS_NAMES[
            labels[index].item()
        ]

        predicted = CLASS_NAMES[
            loaded_predictions[index].item()
        ]

        print(
            f"Image {index + 1}: "
            f"Actual = {actual}, "
            f"Predicted = {predicted}"
        )

    print("\nReal image verification successful!")

    return total_images, matching_predictions, batch_accuracy


# ==============================
# Save Model Metadata
# ==============================

def save_model_metadata(checkpoint):

    metadata = {
        "model_name": "BaselineCNN",

        "model_file": BASELINE_MODEL_PATH.name,

        "dataset": "Fashion-MNIST",

        "input_channels": INPUT_CHANNELS,

        "image_size": IMAGE_SIZE,

        "num_classes": NUM_CLASSES,

        "class_names": CLASS_NAMES,

        "normalization_mean": list(MEAN),

        "normalization_std": list(STD),

        "best_epoch": checkpoint["best_epoch"],

        "best_validation_accuracy":
            checkpoint["best_val_accuracy"],

        "best_validation_loss":
            checkpoint["best_val_loss"],

        "trainable_parameters": 421642,

        "output_type": "logits",

        "random_seed": RANDOM_SEED,

        "pytorch_version": str(torch.__version__)
    }

    with open(
        METADATA_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print(
        f"\nModel metadata saved: "
        f"{METADATA_PATH}"
    )

    return metadata


# ==============================
# Compare File Sizes
# ==============================

def compare_file_sizes():

    checkpoint_size = (
        BEST_CHECKPOINT_PATH.stat().st_size
    )

    model_size = (
        BASELINE_MODEL_PATH.stat().st_size
    )

    checkpoint_mib = (
        checkpoint_size / (1024 ** 2)
    )

    model_mib = (
        model_size / (1024 ** 2)
    )

    reduction = (
        1 - model_size / checkpoint_size
    ) * 100

    print("\nMODEL FILE SIZE COMPARISON")
    print("-" * 50)

    print(
        f"Checkpoint Size: "
        f"{checkpoint_mib:.2f} MiB"
    )

    print(
        f"Exported Model Size: "
        f"{model_mib:.2f} MiB"
    )

    print(
        f"Size Reduction: "
        f"{reduction:.2f}%"
    )

    return (
        checkpoint_mib,
        model_mib,
        reduction
    )


# ==============================
# Save Verification Report
# ==============================

def save_verification_report(
    checkpoint,
    verified_tensors,
    max_difference,
    total_images,
    matching_predictions,
    batch_accuracy,
    checkpoint_size,
    model_size,
    reduction
):

    report = {
        "Model": "BaselineCNN",

        "Best Epoch":
            checkpoint["best_epoch"],

        "Best Validation Accuracy":
            checkpoint["best_val_accuracy"],

        "Verified Parameter Tensors":
            verified_tensors,

        "Maximum Logit Difference":
            max_difference,

        "Validation Images Verified":
            total_images,

        "Matching Predictions":
            matching_predictions,

        "Validation Batch Accuracy":
            batch_accuracy,

        "Checkpoint Size MiB":
            checkpoint_size,

        "Exported Model Size MiB":
            model_size,

        "Size Reduction Percentage":
            reduction,

        "Verification Status": "Passed",

        "Device": str(DEVICE)
    }

    report_df = pd.DataFrame(
        [report]
    )

    report_df.to_csv(
        VERIFICATION_PATH,
        index=False
    )

    print(
        f"\nVerification report saved: "
        f"{VERIFICATION_PATH}"
    )

    return report_df


# ==============================
# Main Export Pipeline
# ==============================

def export_baseline_model():

    set_seed(RANDOM_SEED)

    print("\n" + "=" * 60)
    print("BASELINE CNN MODEL EXPORT")
    print("=" * 60)

    # Load best checkpoint
    checkpoint = load_best_checkpoint()

    # Export lightweight weights
    original_model = export_model_weights(
        checkpoint
    )

    # Reload exported model
    loaded_model = load_baseline_model()

    # Verify all parameter tensors
    verified_tensors = verify_model_parameters(
        original_model,
        loaded_model
    )

    # Verify dummy predictions
    max_difference = verify_model_predictions(
        original_model,
        loaded_model
    )

    # Verify real validation images
    (
        total_images,
        matching_predictions,
        batch_accuracy
    ) = verify_real_images(
        original_model,
        loaded_model
    )

    # Save model metadata
    save_model_metadata(
        checkpoint
    )

    # Compare file sizes
    (
        checkpoint_size,
        model_size,
        reduction
    ) = compare_file_sizes()

    # Save verification report
    save_verification_report(
        checkpoint,
        verified_tensors,
        max_difference,
        total_images,
        matching_predictions,
        batch_accuracy,
        checkpoint_size,
        model_size,
        reduction
    )

    print("\n" + "=" * 60)
    print("BASELINE MODEL EXPORTED SUCCESSFULLY")
    print("=" * 60)

    print(
        f"Model File: "
        f"{BASELINE_MODEL_PATH}"
    )

    print(
        f"Metadata File: "
        f"{METADATA_PATH}"
    )

    print(
        "\nModel is ready for evaluation!"
    )

    return loaded_model


# ==============================
# Main Execution
# ==============================

if __name__ == "__main__":

    export_baseline_model()