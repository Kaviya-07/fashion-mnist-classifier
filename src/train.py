import time
import math

import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd

from tqdm import tqdm
from itertools import islice

from src.config import (
    DEVICE,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    RANDOM_SEED,
    NUM_CLASSES,
    METRICS_DIR
)

from src.model import create_model
from src.dataloader import create_dataloaders
from src.utils import set_seed


# ==============================
# Create Loss Function
# ==============================

def create_loss_function():

    return nn.CrossEntropyLoss()


# ==============================
# Create Optimizer
# ==============================

def create_optimizer(
    model,
    learning_rate=LEARNING_RATE
):

    return optim.Adam(
        model.parameters(),
        lr=learning_rate
    )


# ==============================
# Display Training Configuration
# ==============================

def display_training_config(
    model,
    criterion,
    optimizer
):

    print("\n" + "=" * 60)
    print("CNN TRAINING CONFIGURATION")
    print("=" * 60)

    print(f"Model         : {model.__class__.__name__}")
    print(f"Loss Function : {criterion.__class__.__name__}")
    print(f"Optimizer     : {optimizer.__class__.__name__}")
    print(f"Learning Rate : {optimizer.param_groups[0]['lr']}")
    print(f"Batch Size    : {BATCH_SIZE}")
    print(f"Epochs        : {EPOCHS}")
    print(f"Device        : {DEVICE}")
    print(f"Classes       : {NUM_CLASSES}")
    print(f"Random Seed   : {RANDOM_SEED}")

    print("=" * 60)


# ==============================
# Train One Epoch
# ==============================

def train_one_epoch(
    model,
    train_loader,
    criterion,
    optimizer,
    device=DEVICE,
    max_batches=None
):
    """
    Train the model for one complete epoch.

    max_batches:
        Optional batch limit for smoke testing.

    Returns:
        Average training loss and accuracy.
    """

    model.train()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    if max_batches is not None:

        if max_batches <= 0:
            raise ValueError(
                "max_batches must be positive."
            )

        total_batches = min(
            max_batches,
            len(train_loader)
        )

    else:
        total_batches = len(train_loader)

    batches = islice(
        train_loader,
        total_batches
    )

    progress_bar = tqdm(
        batches,
        total=total_batches,
        desc="Training",
        leave=False
    )

    for images, labels in progress_bar:

        # Move tensors to CPU or GPU
        images = images.to(device)
        labels = labels.to(device)

        # Clear previous gradients
        optimizer.zero_grad(set_to_none=True)

        # Forward propagation
        logits = model(images)

        # Calculate loss
        loss = criterion(
            logits,
            labels
        )

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                "Non-finite training loss detected."
            )

        # Backpropagation
        loss.backward()

        # Update model parameters
        optimizer.step()

        # Calculate predictions
        predictions = torch.argmax(
            logits,
            dim=1
        )

        batch_size = labels.size(0)

        # Accumulate sample-weighted loss
        running_loss += (
            loss.item() * batch_size
        )

        # Accumulate correct predictions
        correct_predictions += (
            predictions == labels
        ).sum().item()

        total_samples += batch_size

        # Running metrics
        current_loss = (
            running_loss / total_samples
        )

        current_accuracy = (
            correct_predictions
            / total_samples
            * 100
        )

        progress_bar.set_postfix(
            loss=f"{current_loss:.4f}",
            accuracy=f"{current_accuracy:.2f}%"
        )

    if total_samples == 0:
        raise RuntimeError(
            "Training DataLoader is empty."
        )

    epoch_loss = (
        running_loss / total_samples
    )

    epoch_accuracy = (
        correct_predictions
        / total_samples
        * 100
    )

    return epoch_loss, epoch_accuracy


# ==============================
# Validate One Epoch
# ==============================

def validate_one_epoch(
    model,
    val_loader,
    criterion,
    device=DEVICE,
    max_batches=None
):
    """
    Evaluate the model without updating weights.

    Returns:
        Average validation loss and accuracy.
    """

    model.eval()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    if max_batches is not None:

        if max_batches <= 0:
            raise ValueError(
                "max_batches must be positive."
            )

        total_batches = min(
            max_batches,
            len(val_loader)
        )

    else:
        total_batches = len(val_loader)

    batches = islice(
        val_loader,
        total_batches
    )

    progress_bar = tqdm(
        batches,
        total=total_batches,
        desc="Validation",
        leave=False
    )

    # Disable gradient calculation
    with torch.inference_mode():

        for images, labels in progress_bar:

            images = images.to(device)
            labels = labels.to(device)

            # Forward propagation
            logits = model(images)

            # Calculate validation loss
            loss = criterion(
                logits,
                labels
            )

            if not torch.isfinite(loss).item():
                raise RuntimeError(
                    "Non-finite validation loss detected."
                )

            # Calculate predictions
            predictions = torch.argmax(
                logits,
                dim=1
            )

            batch_size = labels.size(0)

            running_loss += (
                loss.item() * batch_size
            )

            correct_predictions += (
                predictions == labels
            ).sum().item()

            total_samples += batch_size

            current_loss = (
                running_loss / total_samples
            )

            current_accuracy = (
                correct_predictions
                / total_samples
                * 100
            )

            progress_bar.set_postfix(
                loss=f"{current_loss:.4f}",
                accuracy=f"{current_accuracy:.2f}%"
            )

    if total_samples == 0:
        raise RuntimeError(
            "Validation DataLoader is empty."
        )

    epoch_loss = (
        running_loss / total_samples
    )

    epoch_accuracy = (
        correct_predictions
        / total_samples
        * 100
    )

    return epoch_loss, epoch_accuracy


# ==============================
# Initialize Training History
# ==============================

def initialize_history():

    return {
        "epoch": [],
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "epoch_time": []
    }


# ==============================
# Update Training History
# ==============================

def update_history(
    history,
    epoch,
    train_loss,
    train_accuracy,
    val_loss,
    val_accuracy,
    epoch_time
):

    history["epoch"].append(epoch)

    history["train_loss"].append(
        train_loss
    )

    history["train_accuracy"].append(
        train_accuracy
    )

    history["val_loss"].append(
        val_loss
    )

    history["val_accuracy"].append(
        val_accuracy
    )

    history["epoch_time"].append(
        epoch_time
    )

    return history


# ==============================
# Display Epoch Results
# ==============================

def display_epoch_results(
    epoch,
    total_epochs,
    train_loss,
    train_accuracy,
    val_loss,
    val_accuracy,
    epoch_time
):

    print("\n" + "-" * 60)

    print(
        f"Epoch [{epoch}/{total_epochs}]"
    )

    print(
        f"Training Loss      : "
        f"{train_loss:.4f}"
    )

    print(
        f"Training Accuracy  : "
        f"{train_accuracy:.2f}%"
    )

    print(
        f"Validation Loss    : "
        f"{val_loss:.4f}"
    )

    print(
        f"Validation Accuracy: "
        f"{val_accuracy:.2f}%"
    )

    print(
        f"Epoch Time         : "
        f"{epoch_time:.2f} seconds"
    )

    print("-" * 60)


# ==============================
# Save Training History
# ==============================

def save_training_history(
    history,
    filename="training_history.csv"
):

    history_df = pd.DataFrame(history)

    save_path = METRICS_DIR / filename

    history_df.to_csv(
        save_path,
        index=False
    )

    print(
        f"\nTraining history saved: "
        f"{save_path}"
    )

    return history_df


# ==============================
# Verify Metrics
# ==============================

def verify_metrics(
    loss,
    accuracy,
    name
):

    assert math.isfinite(loss), (
        f"{name} loss is not finite."
    )

    assert loss >= 0, (
        f"{name} loss cannot be negative."
    )

    assert math.isfinite(accuracy), (
        f"{name} accuracy is not finite."
    )

    assert 0 <= accuracy <= 100, (
        f"{name} accuracy is invalid."
    )

    print(
        f"{name} metrics verified successfully!"
    )


# ==============================
# Smoke Test Training Functions
# ==============================

def smoke_test_training():

    set_seed(RANDOM_SEED)

    print("\n" + "=" * 60)
    print("TRAINING AND VALIDATION SMOKE TEST")
    print("=" * 60)

    # Initialize model
    model = create_model()

    # Initialize loss and optimizer
    criterion = create_loss_function()

    optimizer = create_optimizer(model)

    display_training_config(
        model,
        criterion,
        optimizer
    )

    # Create DataLoaders
    train_loader, val_loader, _ = (
        create_dataloaders(
            augment=False
        )
    )

    history = initialize_history()

    # Test only a few batches
    train_batches = 5
    val_batches = 3

    print(
        f"\nTraining test batches: "
        f"{train_batches}"
    )

    print(
        f"Validation test batches: "
        f"{val_batches}"
    )

    # Save original model parameters
    original_parameters = {
        name: parameter.detach().clone()

        for name, parameter
        in model.named_parameters()
    }

    start_time = time.perf_counter()

    # Test training function
    train_loss, train_accuracy = (
        train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            max_batches=train_batches
        )
    )

    # Confirm training updated model weights
    training_updated_weights = any(

        not torch.equal(
            original_parameters[name],
            parameter.detach()
        )

        for name, parameter
        in model.named_parameters()
    )

    assert training_updated_weights, (
        "Training did not update model weights."
    )

    print("\nTraining weight update verified!")

    # Save weights before validation
    parameters_before_validation = {
        name: parameter.detach().clone()

        for name, parameter
        in model.named_parameters()
    }

    # Test validation function
    val_loss, val_accuracy = (
        validate_one_epoch(
            model,
            val_loader,
            criterion,
            max_batches=val_batches
        )
    )

    # Confirm validation did not update weights
    validation_unchanged = all(

        torch.equal(
            parameters_before_validation[name],
            parameter.detach()
        )

        for name, parameter
        in model.named_parameters()
    )

    assert validation_unchanged, (
        "Validation changed model weights."
    )

    print("Validation weight preservation verified!")

    epoch_time = (
        time.perf_counter() - start_time
    )

    # Verify metrics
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

    # Update history
    update_history(
        history,
        epoch=1,
        train_loss=train_loss,
        train_accuracy=train_accuracy,
        val_loss=val_loss,
        val_accuracy=val_accuracy,
        epoch_time=epoch_time
    )

    # Display results
    display_epoch_results(
        epoch=1,
        total_epochs=1,
        train_loss=train_loss,
        train_accuracy=train_accuracy,
        val_loss=val_loss,
        val_accuracy=val_accuracy,
        epoch_time=epoch_time
    )

    # Save smoke test results
    save_training_history(
        history,
        filename="training_smoke_test.csv"
    )

    print("\nSmoke test completed successfully!")

    print(
        "Note: Full model training "
        "has not started yet."
    )


# ==============================
# Main Execution
# ==============================

if __name__ == "__main__":

    smoke_test_training()
