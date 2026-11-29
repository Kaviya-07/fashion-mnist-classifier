import argparse
import time
from datetime import datetime

import torch
import pandas as pd

from src.config import (
    DEVICE,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    RANDOM_SEED,
    MODEL_DIR,
    METRICS_DIR
)

from src.model import create_model

from src.dataloader import create_dataloaders

from src.utils import (
    set_seed,
    count_parameters
)

from src.train import (
    create_loss_function,
    create_optimizer,
    train_one_epoch,
    validate_one_epoch,
    initialize_history,
    update_history,
    display_epoch_results,
    save_training_history,
    verify_metrics
)


# ==============================
# Checkpoint Paths
# ==============================

BEST_CHECKPOINT_PATH = (
    MODEL_DIR / "baseline_best_checkpoint.pt"
)

LATEST_CHECKPOINT_PATH = (
    MODEL_DIR / "baseline_latest_checkpoint.pt"
)

HISTORY_FILENAME = "baseline_training_history.csv"


# ==============================
# Save Checkpoint Safely
# ==============================

def save_checkpoint(checkpoint, path):

    temporary_path = path.with_suffix(".tmp")

    torch.save(
        checkpoint,
        temporary_path
    )

    temporary_path.replace(path)


# ==============================
# Create Checkpoint
# ==============================

def create_checkpoint(
    model,
    optimizer,
    epoch,
    history,
    best_val_accuracy,
    best_val_loss,
    best_epoch,
    total_training_time,
    train_loader
):

    checkpoint = {
        "model_name": "BaselineCNN",

        "epoch": epoch,

        "model_state_dict":
            model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "history": history,

        "best_val_accuracy":
            best_val_accuracy,

        "best_val_loss":
            best_val_loss,

        "best_epoch":
            best_epoch,

        "total_training_time":
            total_training_time,

        "batch_size": BATCH_SIZE,

        "learning_rate": LEARNING_RATE,

        "random_seed": RANDOM_SEED,

        "torch_rng_state":
            torch.get_rng_state(),

        "train_generator_state":
            train_loader.generator.get_state()
    }

    if DEVICE.type == "cuda":

        checkpoint["cuda_rng_state"] = (
            torch.cuda.get_rng_state_all()
        )

    return checkpoint


# ==============================
# Display Training Settings
# ==============================

def display_training_settings(
    model,
    train_loader,
    val_loader,
    epochs
):

    print("\n" + "=" * 65)
    print("FASHION-MNIST BASELINE CNN TRAINING")
    print("=" * 65)

    print(f"Model          : {model.__class__.__name__}")

    print(f"Device         : {DEVICE}")

    print(f"Epochs         : {epochs}")

    print(f"Batch Size     : {BATCH_SIZE}")

    print(f"Learning Rate  : {LEARNING_RATE}")

    print(f"Optimizer      : Adam")

    print(f"Loss Function  : CrossEntropyLoss")

    print(
        f"Parameters     : "
        f"{count_parameters(model):,}"
    )

    print(
        f"Training Images: "
        f"{len(train_loader.dataset):,}"
    )

    print(
        f"Validation Images: "
        f"{len(val_loader.dataset):,}"
    )

    print(
        f"Training Batches: "
        f"{len(train_loader)}"
    )

    print(
        f"Validation Batches: "
        f"{len(val_loader)}"
    )

    print(
        f"Training Started: "
        f"{datetime.now():%Y-%m-%d %H:%M:%S}"
    )

    print("=" * 65)


# ==============================
# Save Final Training Summary
# ==============================

def save_training_summary(
    history,
    best_epoch,
    best_val_accuracy,
    best_val_loss,
    total_training_time
):

    summary = {
        "Model": "BaselineCNN",

        "Epochs Completed":
            len(history["epoch"]),

        "Batch Size":
            BATCH_SIZE,

        "Learning Rate":
            LEARNING_RATE,

        "Optimizer":
            "Adam",

        "Loss Function":
            "CrossEntropyLoss",

        "Best Epoch":
            best_epoch,

        "Best Validation Accuracy":
            best_val_accuracy,

        "Best Epoch Validation Loss":
            best_val_loss,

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

        "Device":
            str(DEVICE)
    }

    summary_df = pd.DataFrame(
        [summary]
    )

    save_path = (
        METRICS_DIR / "baseline_training_summary.csv"
    )

    summary_df.to_csv(
        save_path,
        index=False
    )

    print(f"\nTraining summary saved: {save_path}")

    return summary_df


# ==============================
# Full Baseline Model Training
# ==============================

def train_baseline(
    epochs=EPOCHS,
    resume=False,
    overwrite=False
):

    if epochs <= 0:
        raise ValueError(
            "Epoch count must be positive."
        )

    if resume and overwrite:
        raise ValueError(
            "Resume and overwrite cannot be used together."
        )

    if not resume and not overwrite:

        if (
            BEST_CHECKPOINT_PATH.exists()
            or LATEST_CHECKPOINT_PATH.exists()
        ):

            raise FileExistsError(
                "Existing training checkpoints found. "
                "Use --resume to continue training "
                "or --overwrite to start fresh."
            )

    if resume and not LATEST_CHECKPOINT_PATH.exists():

        raise FileNotFoundError(
            "No latest checkpoint found to resume."
        )

    if resume and not BEST_CHECKPOINT_PATH.exists():

        raise FileNotFoundError(
            "Best checkpoint is missing."
        )

    set_seed(RANDOM_SEED)

    # Initialize a fresh baseline model
    model = create_model()

    criterion = create_loss_function()

    optimizer = create_optimizer(model)

    # Load normalized datasets
    train_loader, val_loader, _ = (
        create_dataloaders(
            batch_size=BATCH_SIZE,
            augment=False
        )
    )

    history = initialize_history()

    start_epoch = 1

    best_val_accuracy = -1.0

    best_val_loss = float("inf")

    best_epoch = 0

    previous_training_time = 0.0

    # ==============================
    # Resume Existing Training
    # ==============================

    if resume:

        checkpoint = torch.load(
            LATEST_CHECKPOINT_PATH,
            map_location="cpu",
            weights_only=True
        )

        if (
            checkpoint["batch_size"] != BATCH_SIZE
            or checkpoint["learning_rate"] != LEARNING_RATE
            or checkpoint["random_seed"] != RANDOM_SEED
        ):

            raise ValueError(
                "Training configuration differs "
                "from the saved checkpoint."
            )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        history = checkpoint["history"]

        start_epoch = checkpoint["epoch"] + 1

        best_val_accuracy = (
            checkpoint["best_val_accuracy"]
        )

        best_val_loss = (
            checkpoint["best_val_loss"]
        )

        best_epoch = checkpoint["best_epoch"]

        previous_training_time = (
            checkpoint["total_training_time"]
        )

        # Recover best-model metadata if a previous
        # interruption occurred between checkpoint saves.
        best_checkpoint = torch.load(
            BEST_CHECKPOINT_PATH,
            map_location="cpu",
            weights_only=True
        )

        if (
            best_checkpoint["best_val_accuracy"]
            > best_val_accuracy
            or (
                best_checkpoint["best_val_accuracy"]
                == best_val_accuracy
                and best_checkpoint["best_val_loss"]
                < best_val_loss
            )
        ):

            best_val_accuracy = (
                best_checkpoint["best_val_accuracy"]
            )

            best_val_loss = (
                best_checkpoint["best_val_loss"]
            )

            best_epoch = best_checkpoint["best_epoch"]

        # Restore random generator states
        torch.set_rng_state(
            checkpoint["torch_rng_state"]
        )

        train_loader.generator.set_state(
            checkpoint["train_generator_state"]
        )

        if (
            DEVICE.type == "cuda"
            and "cuda_rng_state" in checkpoint
        ):

            torch.cuda.set_rng_state_all(
                checkpoint["cuda_rng_state"]
            )

        print(
            f"\nResuming training from epoch "
            f"{start_epoch}"
        )

    if start_epoch > epochs:

        print(
            f"\nTraining already completed "
            f"{start_epoch - 1} epochs."
        )

        save_training_history(
            history,
            filename=HISTORY_FILENAME
        )

        save_training_summary(
            history,
            best_epoch,
            best_val_accuracy,
            best_val_loss,
            previous_training_time
        )

        return history

    display_training_settings(
        model,
        train_loader,
        val_loader,
        epochs
    )

    training_start_time = time.perf_counter()

    # ==============================
    # Epoch Training Loop
    # ==============================

    for epoch in range(
        start_epoch,
        epochs + 1
    ):

        print(
            f"\nStarting Epoch "
            f"{epoch}/{epochs}"
        )

        epoch_start_time = time.perf_counter()

        # Train model
        train_loss, train_accuracy = (
            train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device=DEVICE
            )
        )

        # Validate model
        val_loss, val_accuracy = (
            validate_one_epoch(
                model,
                val_loader,
                criterion,
                device=DEVICE
            )
        )

        epoch_time = (
            time.perf_counter()
            - epoch_start_time
        )

        # Verify calculated metrics
        verify_metrics(
            train_loss,
            train_accuracy,
            "Training"
        )

        verify_metrics(
            val_loss,
            val_accuracy,
            "Validation"
        )

        # Record epoch metrics
        update_history(
            history,
            epoch=epoch,
            train_loss=train_loss,
            train_accuracy=train_accuracy,
            val_loss=val_loss,
            val_accuracy=val_accuracy,
            epoch_time=epoch_time
        )

        display_epoch_results(
            epoch=epoch,
            total_epochs=epochs,
            train_loss=train_loss,
            train_accuracy=train_accuracy,
            val_loss=val_loss,
            val_accuracy=val_accuracy,
            epoch_time=epoch_time
        )

        # ==============================
        # Best Model Selection
        # ==============================

        is_best = (
            val_accuracy > best_val_accuracy

            or (
                val_accuracy == best_val_accuracy
                and val_loss < best_val_loss
            )
        )

        if is_best:

            best_val_accuracy = val_accuracy

            best_val_loss = val_loss

            best_epoch = epoch

        total_training_time = (
            previous_training_time
            + time.perf_counter()
            - training_start_time
        )

        checkpoint = create_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            history=history,
            best_val_accuracy=best_val_accuracy,
            best_val_loss=best_val_loss,
            best_epoch=best_epoch,
            total_training_time=total_training_time,
            train_loader=train_loader
        )

        # Save best-performing model checkpoint
        if is_best:

            save_checkpoint(
                checkpoint,
                BEST_CHECKPOINT_PATH
            )

            print(
                f"New best model! "
                f"Validation accuracy: "
                f"{best_val_accuracy:.2f}%"
            )

        # Save latest training progress
        save_checkpoint(
            checkpoint,
            LATEST_CHECKPOINT_PATH
        )

        # Save history after every completed epoch
        save_training_history(
            history,
            filename=HISTORY_FILENAME
        )

        print(
            f"Best Epoch: {best_epoch}"
        )

        print(
            f"Best Validation Accuracy: "
            f"{best_val_accuracy:.2f}%"
        )

        # Estimate remaining training duration
        remaining_epochs = epochs - epoch

        average_epoch_time = (
            sum(history["epoch_time"])
            / len(history["epoch_time"])
        )

        remaining_time = (
            average_epoch_time
            * remaining_epochs
        )

        print(
            f"Estimated Remaining Time: "
            f"{remaining_time / 60:.2f} minutes"
        )

    # ==============================
    # Final Training Results
    # ==============================

    total_training_time = (
        previous_training_time
        + time.perf_counter()
        - training_start_time
    )

    save_training_summary(
        history,
        best_epoch,
        best_val_accuracy,
        best_val_loss,
        total_training_time
    )

    print("\n" + "=" * 65)
    print("BASELINE CNN TRAINING COMPLETED")
    print("=" * 65)

    print(
        f"Total Epochs Completed: "
        f"{len(history['epoch'])}"
    )

    print(
        f"Best Epoch: "
        f"{best_epoch}"
    )

    print(
        f"Best Validation Accuracy: "
        f"{best_val_accuracy:.2f}%"
    )

    print(
        f"Best Epoch Validation Loss: "
        f"{best_val_loss:.4f}"
    )

    print(
        f"Total Training Time: "
        f"{total_training_time / 60:.2f} minutes"
    )

    print(
        f"\nBest Checkpoint: "
        f"{BEST_CHECKPOINT_PATH}"
    )

    print(
        f"Latest Checkpoint: "
        f"{LATEST_CHECKPOINT_PATH}"
    )

    print("=" * 65)

    return history


# ==============================
# Main Execution
# ==============================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Train Fashion-MNIST Baseline CNN"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
        help="Total number of training epochs"
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the latest checkpoint"
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Start fresh and replace existing checkpoints"
    )

    args = parser.parse_args()

    try:

        train_baseline(
            epochs=args.epochs,
            resume=args.resume,
            overwrite=args.overwrite
        )

    except KeyboardInterrupt:

        print("\nTraining interrupted by user.")

        print(
            "Previously completed epoch checkpoints "
            "are preserved, if available."
        )

        print(
            "Use --resume to continue from "
            "the latest completed epoch."
        )
