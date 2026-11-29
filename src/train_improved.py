import argparse
import json
import time

import torch
import pandas as pd
import matplotlib.pyplot as plt

from src.config import (
    DEVICE,
    EPOCHS,
    BATCH_SIZE,
    LEARNING_RATE,
    RANDOM_SEED,
    DROPOUT_RATE,
    MODEL_DIR,
    METRICS_DIR,
    PLOTS_DIR,
    CLASS_NAMES,
    IMAGE_SIZE,
    INPUT_CHANNELS,
    NUM_CLASSES,
    MEAN,
    STD
)

from src.improved_model import create_improved_model
from src.dataloader import create_dataloaders

from src.train import (
    create_loss_function,
    create_optimizer,
    train_one_epoch,
    validate_one_epoch,
    initialize_history,
    update_history,
    save_training_history,
    display_epoch_results
)

from src.utils import set_seed, count_parameters


# ==============================
# File Paths
# ==============================

BEST_CHECKPOINT = (
    MODEL_DIR / "improved_best_checkpoint.pt"
)

LATEST_CHECKPOINT = (
    MODEL_DIR / "improved_latest_checkpoint.pt"
)

MODEL_PATH = (
    MODEL_DIR / "improved_model.pt"
)

METADATA_PATH = (
    MODEL_DIR / "improved_model_metadata.json"
)

HISTORY_FILENAME = "improved_training_history.csv"


# ==============================
# Save Checkpoint
# ==============================

def save_checkpoint(checkpoint, path):

    temporary_path = path.with_suffix(".tmp")

    torch.save(checkpoint, temporary_path)

    temporary_path.replace(path)


# ==============================
# Create Checkpoint
# ==============================

def create_checkpoint(
    model,
    optimizer,
    epoch,
    history,
    best_accuracy,
    best_loss,
    best_epoch,
    train_loader
):

    checkpoint = {

        "model_name": "ImprovedCNN",

        "epoch": epoch,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "history": history,

        "best_val_accuracy": best_accuracy,

        "best_val_loss": best_loss,

        "best_epoch": best_epoch,

        "batch_size": BATCH_SIZE,

        "learning_rate": LEARNING_RATE,

        "dropout_rate": DROPOUT_RATE,

        "random_seed": RANDOM_SEED,

        "augmentation": True,

        "torch_rng_state": torch.get_rng_state(),

        "train_generator_state":
            train_loader.generator.get_state()
    }

    if torch.cuda.is_available():

        checkpoint["cuda_rng_state"] = (
            torch.cuda.get_rng_state_all()
        )

    return checkpoint


# ==============================
# Export Best Model
# ==============================

def export_best_model():

    checkpoint = torch.load(
        BEST_CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["model_name"] == "ImprovedCNN"

    assert checkpoint["epoch"] == checkpoint["best_epoch"]

    model = create_improved_model()

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.cpu()
    model.eval()

    save_checkpoint(
        model.state_dict(),
        MODEL_PATH
    )

    metadata = {

        "model_name": "ImprovedCNN",

        "model_file": MODEL_PATH.name,

        "dataset": "Fashion-MNIST",

        "input_channels": INPUT_CHANNELS,

        "image_size": IMAGE_SIZE,

        "num_classes": NUM_CLASSES,

        "class_names": CLASS_NAMES,

        "normalization_mean": list(MEAN),

        "normalization_std": list(STD),

        "dropout_rate": DROPOUT_RATE,

        "augmentation": True,

        "best_epoch": checkpoint["best_epoch"],

        "best_validation_accuracy":
            checkpoint["best_val_accuracy"],

        "best_validation_loss":
            checkpoint["best_val_loss"],

        "trainable_parameters":
            count_parameters(model),

        "output_type": "logits",

        "random_seed": RANDOM_SEED,

        "pytorch_version": str(torch.__version__)
    }

    with open(
        METADATA_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(metadata, file, indent=4)

    # Verify exported weights
    loaded_model = create_improved_model().cpu()

    loaded_model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True
        ),
        strict=True
    )

    loaded_model.eval()

    dummy_input = torch.randn(
        8,
        INPUT_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE
    )

    with torch.inference_mode():

        original_output = model(dummy_input)

        loaded_output = loaded_model(dummy_input)

    assert torch.allclose(
        original_output,
        loaded_output,
        atol=1e-6
    )

    print("\nBest model exported successfully!")
    print(f"Model weights: {MODEL_PATH}")
    print(f"Model metadata: {METADATA_PATH}")
    print("Exported model verification: Passed")

    return metadata


# ==============================
# Generate Training Curves
# ==============================

def plot_training_curves(history, best_epoch):

    history_df = pd.DataFrame(history)

    fig, axes = plt.subplots(
        1, 2,
        figsize=(15, 6)
    )

    epochs = history_df["epoch"]

    axes[0].plot(
        epochs,
        history_df["train_loss"],
        marker="o",
        label="Training Loss"
    )

    axes[0].plot(
        epochs,
        history_df["val_loss"],
        marker="s",
        label="Validation Loss"
    )

    axes[0].set_title("Training and Validation Loss")
    axes[0].set_ylabel("Cross-Entropy Loss")

    axes[1].plot(
        epochs,
        history_df["train_accuracy"],
        marker="o",
        label="Training Accuracy"
    )

    axes[1].plot(
        epochs,
        history_df["val_accuracy"],
        marker="s",
        label="Validation Accuracy"
    )

    axes[1].set_title("Training and Validation Accuracy")
    axes[1].set_ylabel("Accuracy (%)")

    for ax in axes:

        ax.axvline(
            best_epoch,
            color="#D97706",
            linestyle="--",
            label=f"Best Model: Epoch {best_epoch}"
        )

        ax.set_xlabel("Epoch")
        ax.set_xticks(epochs)
        ax.legend()
        ax.grid(alpha=0.25)

    fig.suptitle(
        "Improved CNN — Training Performance",
        fontsize=18,
        fontweight="bold"
    )

    fig.tight_layout()

    save_path = (
        PLOTS_DIR / "improved_training_curves.png"
    )

    fig.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Training curves saved: {save_path}")


# ==============================
# Train Improved CNN
# ==============================

def train_improved(
    epochs=EPOCHS,
    resume=False,
    overwrite=False
):

    if epochs < 1:

        raise ValueError("Epochs must be positive.")

    if resume and overwrite:

        raise ValueError(
            "Cannot use resume and overwrite together."
        )

    existing_files = [
        BEST_CHECKPOINT,
        LATEST_CHECKPOINT,
        MODEL_PATH,
        METADATA_PATH,
        METRICS_DIR / HISTORY_FILENAME
    ]

    if not resume and not overwrite:

        if any(path.exists() for path in existing_files):

            raise FileExistsError(
                "Improved training files already exist. "
                "Use --resume or --overwrite."
            )

    if resume and not LATEST_CHECKPOINT.exists():

        raise FileNotFoundError(
            "No improved checkpoint available to resume."
        )

    set_seed(RANDOM_SEED)

    model = create_improved_model()

    criterion = create_loss_function()

    optimizer = create_optimizer(
        model,
        learning_rate=LEARNING_RATE
    )

    train_loader, val_loader, _ = (
        create_dataloaders(
            batch_size=BATCH_SIZE,
            augment=True
        )
    )

    history = initialize_history()

    start_epoch = 1

    best_accuracy = float("-inf")

    best_loss = float("inf")

    best_epoch = 0

    # ==============================
    # Resume Interrupted Training
    # ==============================

    if resume:

        checkpoint = torch.load(
            LATEST_CHECKPOINT,
            map_location="cpu",
            weights_only=True
        )

        assert checkpoint["model_name"] == "ImprovedCNN"
        assert checkpoint["batch_size"] == BATCH_SIZE
        assert checkpoint["learning_rate"] == LEARNING_RATE
        assert checkpoint["dropout_rate"] == DROPOUT_RATE
        assert checkpoint["random_seed"] == RANDOM_SEED
        assert checkpoint["augmentation"] is True

        if not BEST_CHECKPOINT.exists():

            raise FileNotFoundError(
                "Best improved checkpoint is missing."
            )

        best_checkpoint = torch.load(
            BEST_CHECKPOINT,
            map_location="cpu",
            weights_only=True
        )

        if (
            best_checkpoint["epoch"]
            != checkpoint["best_epoch"]
        ):

            raise RuntimeError(
                "Best and latest checkpoints are inconsistent."
            )

        del best_checkpoint

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        history = checkpoint["history"]

        start_epoch = checkpoint["epoch"] + 1

        best_accuracy = checkpoint["best_val_accuracy"]

        best_loss = checkpoint["best_val_loss"]

        best_epoch = checkpoint["best_epoch"]

        torch.set_rng_state(
            checkpoint["torch_rng_state"]
        )

        train_loader.generator.set_state(
            checkpoint["train_generator_state"]
        )

        if (
            torch.cuda.is_available()
            and "cuda_rng_state" in checkpoint
        ):

            torch.cuda.set_rng_state_all(
                checkpoint["cuda_rng_state"]
            )

        print(
            f"Resuming training from epoch {start_epoch}"
        )

    # ==============================
    # Display Training Configuration
    # ==============================

    print("\n" + "=" * 65)
    print("IMPROVED CNN TRAINING")
    print("=" * 65)

    print(f"Device: {DEVICE}")
    print(f"Epochs: {epochs}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print(f"Dropout Rate: {DROPOUT_RATE}")
    print(f"Training Images: {len(train_loader.dataset):,}")
    print(f"Validation Images: {len(val_loader.dataset):,}")
    print(f"Trainable Parameters: {count_parameters(model):,}")
    print("Data Augmentation: Enabled")

    # ==============================
    # Training Loop
    # ==============================

    for epoch in range(start_epoch, epochs + 1):

        start_time = time.perf_counter()

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device=DEVICE
        )

        val_loss, val_accuracy = validate_one_epoch(
            model,
            val_loader,
            criterion,
            device=DEVICE
        )

        epoch_time = (
            time.perf_counter() - start_time
        )

        update_history(
            history,
            epoch,
            train_loss,
            train_accuracy,
            val_loss,
            val_accuracy,
            epoch_time
        )

        display_epoch_results(
            epoch,
            epochs,
            train_loss,
            train_accuracy,
            val_loss,
            val_accuracy,
            epoch_time
        )

        # Select best model using validation performance
        is_best = (
            val_accuracy > best_accuracy
            or (
                val_accuracy == best_accuracy
                and val_loss < best_loss
            )
        )

        if is_best:

            best_accuracy = val_accuracy
            best_loss = val_loss
            best_epoch = epoch

        checkpoint = create_checkpoint(
            model,
            optimizer,
            epoch,
            history,
            best_accuracy,
            best_loss,
            best_epoch,
            train_loader
        )

        if is_best:

            save_checkpoint(
                checkpoint,
                BEST_CHECKPOINT
            )

            print(
                f"Best model saved: "
                f"{best_accuracy:.2f}% validation accuracy"
            )

        save_checkpoint(
            checkpoint,
            LATEST_CHECKPOINT
        )

        save_training_history(
            history,
            filename=HISTORY_FILENAME
        )

    if not history["epoch"]:

        raise RuntimeError(
            "No completed training epochs found."
        )

    # ==============================
    # Save Final Training Summary
    # ==============================

    total_training_time = sum(
        history["epoch_time"]
    )

    summary = {

        "Model": "ImprovedCNN",

        "Epochs Completed":
            len(history["epoch"]),

        "Batch Size": BATCH_SIZE,

        "Learning Rate": LEARNING_RATE,

        "Optimizer": "Adam",

        "Loss Function": "CrossEntropyLoss",

        "Dropout Rate": DROPOUT_RATE,

        "Data Augmentation": True,

        "Trainable Parameters":
            count_parameters(model),

        "Best Epoch": best_epoch,

        "Best Validation Accuracy":
            best_accuracy,

        "Best Epoch Validation Loss":
            best_loss,

        "Final Training Accuracy":
            history["train_accuracy"][-1],

        "Final Validation Accuracy":
            history["val_accuracy"][-1],

        "Final Training Loss":
            history["train_loss"][-1],

        "Final Validation Loss":
            history["val_loss"][-1],

        "Total Training Time Seconds":
            total_training_time,

        "Total Training Time Minutes":
            total_training_time / 60,

        "Device": str(DEVICE)
    }

    pd.DataFrame([summary]).to_csv(
        METRICS_DIR / "improved_training_summary.csv",
        index=False
    )

    save_training_history(
        history,
        filename=HISTORY_FILENAME
    )

    plot_training_curves(
        history,
        best_epoch
    )

    export_best_model()

    print("\n" + "=" * 65)
    print("IMPROVED CNN TRAINING COMPLETED")
    print("=" * 65)

    print(f"Best Epoch: {best_epoch}")

    print(
        f"Best Validation Accuracy: "
        f"{best_accuracy:.2f}%"
    )

    print(
        f"Best Validation Loss: "
        f"{best_loss:.4f}"
    )

    print(
        f"Total Training Time: "
        f"{total_training_time / 60:.2f} minutes"
    )

    return summary


# ==============================
# Command Line Arguments
# ==============================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Train Improved Fashion-MNIST CNN"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS
    )

    group = parser.add_mutually_exclusive_group()

    group.add_argument(
        "--resume",
        action="store_true"
    )

    group.add_argument(
        "--overwrite",
        action="store_true"
    )

    args = parser.parse_args()

    train_improved(
        epochs=args.epochs,
        resume=args.resume,
        overwrite=args.overwrite
    )
