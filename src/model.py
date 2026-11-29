import torch
import torch.nn as nn
import pandas as pd

from src.config import (
    INPUT_CHANNELS,
    IMAGE_SIZE,
    NUM_CLASSES,
    DEVICE,
    BATCH_SIZE,
    CLASS_NAMES,
    METRICS_DIR,
    RANDOM_SEED
)

from src.utils import (
    set_seed,
    count_parameters
)


# ==============================
# Baseline CNN Model
# ==============================

class BaselineCNN(nn.Module):

    def __init__(self):

        super().__init__()

        # Feature extraction layers
        self.features = nn.Sequential(

            # Convolution Block 1
            nn.Conv2d(
                in_channels=INPUT_CHANNELS,
                out_channels=32,
                kernel_size=3,
                stride=1,
                padding=1
            ),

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
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            )
        )

        # Classification layers
        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                64 * (IMAGE_SIZE // 4) ** 2,
                128
            ),

            nn.ReLU(),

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
# Create Model
# ==============================

def create_model():

    model = BaselineCNN()

    model = model.to(DEVICE)

    return model


# ==============================
# Display Model Information
# ==============================

def display_model_info(model):

    print("\n" + "=" * 60)
    print("BASELINE CNN MODEL ARCHITECTURE")
    print("=" * 60)

    print(model)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = count_parameters(model)

    non_trainable_parameters = (
        total_parameters - trainable_parameters
    )

    print("\nMODEL PARAMETER INFORMATION")
    print("-" * 45)

    print(f"Total Parameters         : {total_parameters:,}")
    print(f"Trainable Parameters     : {trainable_parameters:,}")
    print(f"Non-Trainable Parameters : {non_trainable_parameters:,}")
    print(f"Model Device             : {next(model.parameters()).device}")

    print("=" * 60)


# ==============================
# Generate Layer Summary
# ==============================

def generate_layer_summary(model):

    x = torch.zeros(
        1,
        INPUT_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=DEVICE
    )

    records = []

    layers = (
        list(model.features.named_children())
        + list(model.classifier.named_children())
    )

    model.eval()

    print("\nLAYER-BY-LAYER OUTPUT SHAPES")
    print("-" * 60)

    with torch.inference_mode():

        for index, (_, layer) in enumerate(layers):

            input_shape = tuple(x.shape)

            x = layer(x)

            output_shape = tuple(x.shape)

            parameters = sum(
                p.numel()
                for p in layer.parameters()
            )

            layer_name = layer.__class__.__name__

            records.append({
                "Layer": index + 1,
                "Layer Type": layer_name,
                "Input Shape": str(input_shape),
                "Output Shape": str(output_shape),
                "Parameters": parameters
            })

            print(
                f"{index + 1:02d}. "
                f"{layer_name:<12} "
                f"{str(output_shape):<22} "
                f"Params: {parameters:,}"
            )

    summary_df = pd.DataFrame(records)

    save_path = METRICS_DIR / "baseline_model_summary.csv"

    summary_df.to_csv(
        save_path,
        index=False
    )

    print(f"\nModel summary saved: {save_path}")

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

        output = model(dummy_input)

    print("\nFORWARD PASS VERIFICATION")
    print("-" * 45)

    print(f"Input Shape  : {dummy_input.shape}")
    print(f"Output Shape : {output.shape}")
    print(f"Output Type  : {output.dtype}")
    print(f"Output Device: {output.device}")

    assert output.shape == (
        BATCH_SIZE,
        NUM_CLASSES
    )

    assert torch.isfinite(output).all()

    assert output.dtype == torch.float32

    print("\nForward pass successful!")

    return output


# ==============================
# Verify Real Dataset Batch
# ==============================

def verify_real_batch(model):

    from src.dataloader import create_dataloaders

    train_loader, _, _ = create_dataloaders(
        augment=False
    )

    images, labels = next(iter(train_loader))

    images = images.to(DEVICE)

    labels = labels.to(DEVICE)

    model.eval()

    with torch.inference_mode():

        logits = model(images)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        predictions = torch.argmax(
            logits,
            dim=1
        )

    print("\nREAL DATASET BATCH VERIFICATION")
    print("-" * 45)

    print(f"Input Shape      : {images.shape}")
    print(f"Labels Shape     : {labels.shape}")
    print(f"Logits Shape     : {logits.shape}")
    print(f"Predictions Shape: {predictions.shape}")

    assert logits.shape == (
        images.shape[0],
        NUM_CLASSES
    )

    assert torch.isfinite(logits).all()

    assert torch.allclose(
        probabilities.sum(dim=1),
        torch.ones(
            images.shape[0],
            device=DEVICE
        ),
        atol=1e-6
    )

    actual_class = CLASS_NAMES[
        labels[0].item()
    ]

    predicted_class = CLASS_NAMES[
        predictions[0].item()
    ]

    print("\nSample Untrained Prediction:")

    print(f"Actual Class   : {actual_class}")
    print(f"Predicted Class: {predicted_class}")

    print(
        "\nNote: The model is not trained yet."
    )

    print("Real dataset batch verification successful!")


# ==============================
# Main Execution
# ==============================

if __name__ == "__main__":

    set_seed(RANDOM_SEED)

    model = create_model()

    display_model_info(model)

    generate_layer_summary(model)

    verify_forward_pass(model)

    verify_real_batch(model)

    print(
        "\nBaseline CNN model created successfully!"
    )
