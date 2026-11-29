import torch
import torch.nn as nn
import pandas as pd

from src.config import (
    INPUT_CHANNELS,
    IMAGE_SIZE,
    NUM_CLASSES,
    DEVICE,
    BATCH_SIZE,
    DROPOUT_RATE,
    RANDOM_SEED,
    METRICS_DIR,
    CLASS_NAMES
)

from src.model import BaselineCNN

from src.utils import (
    set_seed,
    count_parameters
)


# ==============================
# Improved CNN Architecture
# ==============================

class ImprovedCNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(

            # Convolution Block 1
            nn.Conv2d(
                in_channels=INPUT_CHANNELS,
                out_channels=32,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(32),

            nn.ReLU(),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            ),

            # Convolution Block 2
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(64),

            nn.ReLU(),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            ),

            # Convolution Block 3
            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(128),

            nn.ReLU()
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                128 * (IMAGE_SIZE // 4) ** 2,
                128
            ),

            nn.ReLU(),

            nn.Dropout(
                p=DROPOUT_RATE
            ),

            nn.Linear(
                128,
                NUM_CLASSES
            )
        )

    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        return x


# ==============================
# Create Improved Model
# ==============================

def create_improved_model():

    model = ImprovedCNN()

    model = model.to(DEVICE)

    return model


# ==============================
# Display Model Information
# ==============================

def display_model_info(model):

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = count_parameters(
        model
    )

    non_trainable_parameters = (
        total_parameters
        - trainable_parameters
    )

    print("\nIMPROVED CNN ARCHITECTURE")
    print("=" * 65)

    print(model)

    print("\nMODEL INFORMATION")
    print("-" * 65)

    print(
        f"Total Parameters: "
        f"{total_parameters:,}"
    )

    print(
        f"Trainable Parameters: "
        f"{trainable_parameters:,}"
    )

    print(
        f"Non-trainable Parameters: "
        f"{non_trainable_parameters:,}"
    )

    print(f"Dropout Rate: {DROPOUT_RATE}")

    print(f"Device: {DEVICE}")


# ==============================
# Generate Layer Summary
# ==============================

def generate_layer_summary(model):

    model.eval()

    x = torch.zeros(
        1,
        INPUT_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=DEVICE
    )

    layers = (
        list(model.features.children())
        + list(model.classifier.children())
    )

    records = []

    print("\nLAYER-WISE SUMMARY")
    print("=" * 65)

    with torch.inference_mode():

        for index, layer in enumerate(layers):

            input_shape = tuple(x.shape)

            x = layer(x)

            output_shape = tuple(x.shape)

            parameters = sum(
                parameter.numel()
                for parameter in layer.parameters()
            )

            records.append({

                "Layer": index + 1,

                "Layer Type":
                    layer.__class__.__name__,

                "Input Shape":
                    str(input_shape),

                "Output Shape":
                    str(output_shape),

                "Parameters":
                    parameters
            })

    summary_df = pd.DataFrame(records)

    assert tuple(x.shape) == (
        1,
        NUM_CLASSES
    )

    assert summary_df["Parameters"].sum() == sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(
        summary_df.to_string(index=False)
    )

    save_path = (
        METRICS_DIR /
        "improved_model_summary.csv"
    )

    summary_df.to_csv(
        save_path,
        index=False
    )

    print(f"\nLayer summary saved: {save_path}")

    return summary_df


# ==============================
# Verify Forward Pass
# ==============================

def verify_forward_pass(model):

    model.eval()

    dummy_input = torch.randn(
        BATCH_SIZE,
        INPUT_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=DEVICE
    )

    with torch.inference_mode():

        logits = model(dummy_input)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

    assert logits.shape == (
        BATCH_SIZE,
        NUM_CLASSES
    )

    assert torch.isfinite(logits).all()

    assert torch.allclose(
        probabilities.sum(dim=1),
        torch.ones(
            BATCH_SIZE,
            device=DEVICE
        ),
        atol=1e-6
    )

    print("\nFORWARD PASS VERIFICATION")
    print("-" * 65)

    print(
        f"Input Shape: "
        f"{tuple(dummy_input.shape)}"
    )

    print(
        f"Output Shape: "
        f"{tuple(logits.shape)}"
    )

    print("Forward pass successful!")

    return logits


# ==============================
# Verify Dropout
# ==============================

def verify_dropout(model):

    dropout_layers = [
        layer
        for layer in model.modules()
        if isinstance(layer, nn.Dropout)
    ]

    assert len(dropout_layers) == 1

    dropout = dropout_layers[0]

    assert dropout.p == DROPOUT_RATE

    dummy_input = torch.ones(
        128,
        128,
        device=DEVICE
    )

    # Training mode
    dropout.train()

    with torch.no_grad():

        training_output = dropout(
            dummy_input
        )

    dropped_percentage = (
        (training_output == 0)
        .float()
        .mean()
        .item()
        * 100
    )

    # Evaluation mode
    dropout.eval()

    with torch.no_grad():

        evaluation_output = dropout(
            dummy_input
        )

    assert torch.equal(
        dummy_input,
        evaluation_output
    )

    if DROPOUT_RATE > 0:

        assert dropped_percentage > 0

    print("\nDROPOUT VERIFICATION")
    print("-" * 65)

    print(
        f"Configured Dropout: "
        f"{DROPOUT_RATE * 100:.2f}%"
    )

    print(
        f"Observed Dropped Activations: "
        f"{dropped_percentage:.2f}%"
    )

    print(
        "Dropout disabled during evaluation: True"
    )

    print("Dropout verification successful!")

    return dropped_percentage


# ==============================
# Verify Batch Normalization
# ==============================

def verify_batch_normalization(model):

    batch_norm_layers = [
        layer
        for layer in model.modules()
        if isinstance(layer, nn.BatchNorm2d)
    ]

    assert len(batch_norm_layers) == 3

    # Preserve original running statistics
    original_state = {
        name: value.detach().clone()
        for name, value in model.state_dict().items()
    }

    dummy_input = torch.randn(
        16,
        INPUT_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=DEVICE
    )

    original_means = [
        layer.running_mean.clone()
        for layer in batch_norm_layers
    ]

    model.train()

    with torch.no_grad():

        model(dummy_input)

    updated_means = [
        layer.running_mean.clone()
        for layer in batch_norm_layers
    ]

    updated = any(
        not torch.equal(before, after)
        for before, after in zip(
            original_means,
            updated_means
        )
    )

    assert updated

    model.eval()

    with torch.inference_mode():

        model(dummy_input)

    for layer, previous_mean in zip(
        batch_norm_layers,
        updated_means
    ):

        assert torch.equal(
            layer.running_mean,
            previous_mean
        )

    # Restore original model state
    model.load_state_dict(original_state)

    model.eval()

    print("\nBATCH NORMALIZATION VERIFICATION")
    print("-" * 65)

    print(
        f"Batch Normalization Layers: "
        f"{len(batch_norm_layers)}"
    )

    print(
        "Running statistics updated during training: True"
    )

    print(
        "Running statistics unchanged during evaluation: True"
    )

    print(
        "Batch normalization verification successful!"
    )


# ==============================
# Verify Real Dataset Batch
# ==============================

def verify_real_batch(model):

    from src.dataloader import (
        create_dataloaders
    )

    train_loader, _, _ = create_dataloaders(
        augment=False
    )

    images, labels = next(
        iter(train_loader)
    )

    images = images.to(DEVICE)

    labels = labels.to(DEVICE)

    model.eval()

    with torch.inference_mode():

        logits = model(images)

        predictions = logits.argmax(
            dim=1
        )

    assert logits.shape == (
        images.size(0),
        NUM_CLASSES
    )

    assert torch.isfinite(logits).all()

    print("\nREAL DATASET VERIFICATION")
    print("-" * 65)

    print(
        f"Image Batch Shape: "
        f"{tuple(images.shape)}"
    )

    print(
        f"Label Batch Shape: "
        f"{tuple(labels.shape)}"
    )

    print(
        f"Output Shape: "
        f"{tuple(logits.shape)}"
    )

    print(
        f"Actual Class: "
        f"{CLASS_NAMES[labels[0].item()]}"
    )

    print(
        f"Predicted Class: "
        f"{CLASS_NAMES[predictions[0].item()]}"
    )

    print(
        "Note: Improved CNN is not trained yet."
    )

    print("Real dataset verification successful!")


# ==============================
# Verify Backpropagation
# ==============================

def verify_backpropagation(model):

    original_state = {
        name: value.detach().clone()
        for name, value in model.state_dict().items()
    }

    model.train()

    model.zero_grad(set_to_none=True)

    images = torch.randn(
        16,
        INPUT_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=DEVICE
    )

    labels = torch.randint(
        0,
        NUM_CLASSES,
        (16,),
        device=DEVICE
    )

    criterion = nn.CrossEntropyLoss()

    logits = model(images)

    loss = criterion(
        logits,
        labels
    )

    assert torch.isfinite(loss)

    loss.backward()

    verified_gradients = 0

    for name, parameter in model.named_parameters():

        if parameter.requires_grad:

            assert parameter.grad is not None, (
                f"Missing gradient: {name}"
            )

            assert torch.isfinite(
                parameter.grad
            ).all(), (
                f"Invalid gradient: {name}"
            )

            verified_gradients += 1

    assert verified_gradients > 0

    # Restore original state
    model.load_state_dict(original_state)

    model.zero_grad(set_to_none=True)

    model.eval()

    print("\nBACKPROPAGATION VERIFICATION")
    print("-" * 65)

    print(
        f"Cross-Entropy Loss: "
        f"{loss.item():.4f}"
    )

    print(
        f"Verified Gradient Tensors: "
        f"{verified_gradients}"
    )

    print("Backpropagation successful!")

    return verified_gradients


# ==============================
# Compare Model Architectures
# ==============================

def compare_model_architectures(
    improved_model
):

    baseline_model = BaselineCNN()

    models = {
        "BaselineCNN": baseline_model,
        "ImprovedCNN": improved_model
    }

    records = []

    for model_name, model in models.items():

        records.append({

            "Model": model_name,

            "Convolution Layers": sum(
                isinstance(layer, nn.Conv2d)
                for layer in model.modules()
            ),

            "Batch Normalization Layers": sum(
                isinstance(layer, nn.BatchNorm2d)
                for layer in model.modules()
            ),

            "Max Pooling Layers": sum(
                isinstance(layer, nn.MaxPool2d)
                for layer in model.modules()
            ),

            "Dropout Layers": sum(
                isinstance(layer, nn.Dropout)
                for layer in model.modules()
            ),

            "Linear Layers": sum(
                isinstance(layer, nn.Linear)
                for layer in model.modules()
            ),

            "Trainable Parameters":
                count_parameters(model)
        })

    comparison_df = pd.DataFrame(records)

    save_path = (
        METRICS_DIR /
        "model_architecture_comparison.csv"
    )

    comparison_df.to_csv(
        save_path,
        index=False
    )

    print("\nMODEL ARCHITECTURE COMPARISON")
    print("=" * 65)

    print(
        comparison_df.to_string(index=False)
    )

    print(
        f"\nArchitecture comparison saved: "
        f"{save_path}"
    )

    return comparison_df


# ==============================
# Main Verification Pipeline
# ==============================

def run_improved_model_verification():

    set_seed(RANDOM_SEED)

    model = create_improved_model()

    display_model_info(model)

    generate_layer_summary(model)

    verify_forward_pass(model)

    dropped_percentage = verify_dropout(model)

    verify_batch_normalization(model)

    verify_real_batch(model)

    verified_gradients = verify_backpropagation(
        model
    )

    compare_model_architectures(model)

    verification_df = pd.DataFrame([{

        "Model": "ImprovedCNN",

        "Trainable Parameters":
            count_parameters(model),

        "Dropout Rate": DROPOUT_RATE,

        "Observed Dropout Percentage":
            dropped_percentage,

        "Verified Gradient Tensors":
            verified_gradients,

        "Forward Pass": "Passed",

        "Batch Normalization": "Passed",

        "Dropout": "Passed",

        "Real Dataset Batch": "Passed",

        "Backpropagation": "Passed",

        "Device": str(DEVICE),

        "Verification Status": "Passed"
    }])

    verification_df.to_csv(
        METRICS_DIR /
        "improved_model_verification.csv",
        index=False
    )

    print("\n" + "=" * 65)

    print(
        "IMPROVED CNN CREATED SUCCESSFULLY"
    )

    print("=" * 65)

    return model


if __name__ == "__main__":

    run_improved_model_verification()
