import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import Subset
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_DIR,
    PLOTS_DIR,
    METRICS_DIR,
    CLASS_NAMES,
    NUM_CLASSES,
    MEAN,
    STD,
    VAL_RATIO,
    RANDOM_SEED
)


# ==============================
# Image Transformations
# ==============================

def get_transforms(normalize=True, augment=False):

    transform_list = []

    if augment:
        transform_list.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10)
        ])

    transform_list.append(
        transforms.ToTensor()
    )

    if normalize:
        transform_list.append(
            transforms.Normalize(MEAN, STD)
        )

    return transforms.Compose(transform_list)


# ==============================
# Download Dataset
# ==============================

def download_dataset(normalize=False):

    transform = get_transforms(
        normalize=normalize,
        augment=False
    )

    print("Loading Fashion-MNIST training dataset...")

    train_dataset = datasets.FashionMNIST(
        root=str(DATA_DIR),
        train=True,
        download=True,
        transform=transform
    )

    print("Loading Fashion-MNIST testing dataset...")

    test_dataset = datasets.FashionMNIST(
        root=str(DATA_DIR),
        train=False,
        download=True,
        transform=transform
    )

    print("Dataset loaded successfully!")

    return train_dataset, test_dataset


# ==============================
# Display Dataset Information
# ==============================

def display_dataset_info(train_dataset, test_dataset):

    image, label = train_dataset[0]

    print("\n" + "=" * 55)
    print("FASHION-MNIST DATASET INFORMATION")
    print("=" * 55)

    print(f"Training Images : {len(train_dataset)}")
    print(f"Testing Images  : {len(test_dataset)}")

    print(
        f"Total Images    : "
        f"{len(train_dataset) + len(test_dataset)}"
    )

    print(f"Number of Classes: {NUM_CLASSES}")

    print("\nImage Information:")

    print(f"Image Shape     : {image.shape}")
    print(f"Image Type      : {type(image)}")
    print(f"Image Data Type : {image.dtype}")
    print(f"Minimum Pixel   : {image.min().item():.4f}")
    print(f"Maximum Pixel   : {image.max().item():.4f}")

    print(f"\nLabel ID        : {label}")
    print(f"Class Name      : {CLASS_NAMES[label]}")

    print("\nAvailable Classes:")

    for index, class_name in enumerate(CLASS_NAMES):
        print(f"{index} - {class_name}")

    print("=" * 55)


# ==============================
# Denormalize Image
# ==============================

def denormalize_image(image):

    mean = torch.tensor(
        MEAN,
        dtype=image.dtype,
        device=image.device
    ).view(-1, 1, 1)

    std = torch.tensor(
        STD,
        dtype=image.dtype,
        device=image.device
    ).view(-1, 1, 1)

    image = image * std + mean

    return image.clamp(0, 1)


# ==============================
# Visualize Preprocessing
# ==============================

def visualize_preprocessing():

    raw_dataset, _ = download_dataset(
        normalize=False
    )

    normalized_dataset, _ = download_dataset(
        normalize=True
    )

    fig, axes = plt.subplots(
        3, 5,
        figsize=(12, 8)
    )

    for index in range(5):

        raw_image, label = raw_dataset[index]

        normalized_image, _ = normalized_dataset[index]

        restored_image = denormalize_image(
            normalized_image
        )

        axes[0, index].imshow(
            raw_image.squeeze(),
            cmap="gray",
            vmin=0,
            vmax=1
        )

        axes[0, index].set_title(
            CLASS_NAMES[label]
        )

        axes[1, index].imshow(
            normalized_image.squeeze(),
            cmap="gray",
            vmin=-MEAN[0] / STD[0],
            vmax=(1 - MEAN[0]) / STD[0]
        )

        axes[2, index].imshow(
            restored_image.squeeze(),
            cmap="gray",
            vmin=0,
            vmax=1
        )

        for row in range(3):
            axes[row, index].set_xticks([])
            axes[row, index].set_yticks([])

    axes[0, 0].set_ylabel("Before Normalization")
    axes[1, 0].set_ylabel("After Normalization")
    axes[2, 0].set_ylabel("Denormalized")

    fig.suptitle(
        "Fashion-MNIST Image Preprocessing",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout()

    save_path = PLOTS_DIR / "preprocessing_comparison.png"

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"Preprocessing plot saved: {save_path}")

    plt.show()
    plt.close(fig)


# ==============================
# Verify Normalization
# ==============================

def verify_normalization():

    raw_dataset, _ = download_dataset(
        normalize=False
    )

    normalized_dataset, _ = download_dataset(
        normalize=True
    )

    raw_image, label = raw_dataset[0]

    normalized_image, _ = normalized_dataset[0]

    restored_image = denormalize_image(
        normalized_image
    )

    print("\nIMAGE PREPROCESSING VERIFICATION")

    print(f"Class: {CLASS_NAMES[label]}")

    print("\nBefore Normalization:")
    print(f"Shape: {raw_image.shape}")
    print(f"Min: {raw_image.min().item():.4f}")
    print(f"Max: {raw_image.max().item():.4f}")
    print(f"Mean: {raw_image.mean().item():.4f}")
    print(f"Std: {raw_image.std().item():.4f}")

    print("\nAfter Normalization:")
    print(f"Shape: {normalized_image.shape}")
    print(f"Min: {normalized_image.min().item():.4f}")
    print(f"Max: {normalized_image.max().item():.4f}")
    print(f"Mean: {normalized_image.mean().item():.4f}")
    print(f"Std: {normalized_image.std().item():.4f}")

    is_restored = torch.allclose(
        raw_image,
        restored_image,
        atol=1e-6
    )

    print(
        f"\nImage restored successfully: "
        f"{is_restored}"
    )


# ==============================
# Training / Validation / Test Split
# ==============================

def create_dataset_splits(augment=False):
    """
    Create stratified training and validation
    subsets and retain the original test dataset.

    Augmentation is applied only to training data.
    """

    train_transform = get_transforms(
        normalize=True,
        augment=augment
    )

    evaluation_transform = get_transforms(
        normalize=True,
        augment=False
    )

    # Dataset for model training
    full_train_dataset = datasets.FashionMNIST(
        root=str(DATA_DIR),
        train=True,
        download=True,
        transform=train_transform
    )

    # Separate dataset for validation
    full_val_dataset = datasets.FashionMNIST(
        root=str(DATA_DIR),
        train=True,
        download=True,
        transform=evaluation_transform
    )

    # Independent test dataset
    test_dataset = datasets.FashionMNIST(
        root=str(DATA_DIR),
        train=False,
        download=True,
        transform=evaluation_transform
    )

    labels = full_train_dataset.targets.numpy()

    indices = np.arange(
        len(full_train_dataset)
    )

    # Stratified splitting
    train_indices, val_indices = train_test_split(
        indices,
        test_size=VAL_RATIO,
        random_state=RANDOM_SEED,
        stratify=labels
    )

    train_dataset = Subset(
        full_train_dataset,
        train_indices.tolist()
    )

    val_dataset = Subset(
        full_val_dataset,
        val_indices.tolist()
    )

    return train_dataset, val_dataset, test_dataset


# ==============================
# Get Dataset Labels
# ==============================

def get_dataset_labels(dataset):

    if isinstance(dataset, Subset):

        return dataset.dataset.targets[
            dataset.indices
        ]

    return dataset.targets


# ==============================
# Verify Dataset Splits
# ==============================

def verify_dataset_splits(
    train_dataset,
    val_dataset,
    test_dataset
):

    train_indices = set(train_dataset.indices)
    val_indices = set(val_dataset.indices)

    overlap = train_indices.intersection(
        val_indices
    )

    total_images = (
        len(train_dataset)
        + len(val_dataset)
        + len(test_dataset)
    )

    print("\n" + "=" * 55)
    print("DATASET SPLIT VERIFICATION")
    print("=" * 55)

    print(f"Training Images   : {len(train_dataset)}")
    print(f"Validation Images : {len(val_dataset)}")
    print(f"Testing Images    : {len(test_dataset)}")
    print(f"Total Images      : {total_images}")

    print(
        f"\nTraining/Validation Overlap: "
        f"{len(overlap)}"
    )

    assert len(overlap) == 0, (
        "Training and validation datasets overlap!"
    )

    assert len(train_dataset) == 54000
    assert len(val_dataset) == 6000
    assert len(test_dataset) == 10000
    assert total_images == 70000

    assert len(train_indices | val_indices) == 60000

    print("\nDataset sizes verified successfully!")
    print("No training-validation overlap detected.")

    print("=" * 55)


# ==============================
# Class Distribution Analysis
# ==============================

def analyze_split_distribution(
    train_dataset,
    val_dataset,
    test_dataset
):

    train_labels = get_dataset_labels(
        train_dataset
    )

    val_labels = get_dataset_labels(
        val_dataset
    )

    test_labels = get_dataset_labels(
        test_dataset
    )

    train_counts = torch.bincount(
        train_labels,
        minlength=NUM_CLASSES
    ).numpy()

    val_counts = torch.bincount(
        val_labels,
        minlength=NUM_CLASSES
    ).numpy()

    test_counts = torch.bincount(
        test_labels,
        minlength=NUM_CLASSES
    ).numpy()

    distribution_df = pd.DataFrame({
        "Class ID": range(NUM_CLASSES),
        "Class Name": CLASS_NAMES,
        "Training": train_counts,
        "Validation": val_counts,
        "Testing": test_counts,
        "Total": (
            train_counts
            + val_counts
            + test_counts
        )
    })

    print("\nCLASS DISTRIBUTION")
    print("=" * 75)

    print(
        distribution_df.to_string(index=False)
    )

    csv_path = (
        METRICS_DIR / "split_class_distribution.csv"
    )

    distribution_df.to_csv(
        csv_path,
        index=False
    )

    print(f"\nDistribution saved: {csv_path}")

    return distribution_df


# ==============================
# Visualize Dataset Splits
# ==============================

def visualize_dataset_splits(
    train_dataset,
    val_dataset,
    test_dataset
):

    sizes = [
        len(train_dataset),
        len(val_dataset),
        len(test_dataset)
    ]

    labels = [
        "Training",
        "Validation",
        "Testing"
    ]

    colors = [
        "#4F46E5",
        "#14B8A6",
        "#F59E0B"
    ]

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    ax.pie(
        sizes,
        labels=labels,
        autopct="%1.2f%%",
        startangle=90,
        colors=colors,
        explode=(0.03, 0.03, 0.03),
        wedgeprops={
            "edgecolor": "white"
        }
    )

    ax.set_title(
        "Fashion-MNIST Dataset Splits",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout()

    save_path = (
        PLOTS_DIR / "train_val_test_split.png"
    )

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"\nDataset split plot saved: {save_path}")

    plt.show()
    plt.close(fig)


# ==============================
# Visualize Class Distribution
# ==============================

def visualize_split_distribution(
    distribution_df
):

    x = np.arange(NUM_CLASSES)

    width = 0.25

    fig, ax = plt.subplots(
        figsize=(15, 6)
    )

    ax.bar(
        x - width,
        distribution_df["Training"],
        width,
        label="Training",
        color="#4F46E5"
    )

    ax.bar(
        x,
        distribution_df["Validation"],
        width,
        label="Validation",
        color="#14B8A6"
    )

    ax.bar(
        x + width,
        distribution_df["Testing"],
        width,
        label="Testing",
        color="#F59E0B"
    )

    ax.set_title(
        "Class Distribution After Dataset Splitting",
        fontsize=16,
        fontweight="bold"
    )

    ax.set_xlabel("Clothing Categories")
    ax.set_ylabel("Number of Images")

    ax.set_xticks(x)

    ax.set_xticklabels(
        CLASS_NAMES,
        rotation=30,
        ha="right"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.2
    )

    plt.tight_layout()

    save_path = (
        PLOTS_DIR / "split_class_distribution.png"
    )

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"Class distribution plot saved: {save_path}")

    plt.show()
    plt.close(fig)


# ==============================
# Main Execution
# ==============================

if __name__ == "__main__":

    train_dataset, val_dataset, test_dataset = (
        create_dataset_splits(
            augment=False
        )
    )

    verify_dataset_splits(
        train_dataset,
        val_dataset,
        test_dataset
    )

    distribution_df = analyze_split_distribution(
        train_dataset,
        val_dataset,
        test_dataset
    )

    visualize_dataset_splits(
        train_dataset,
        val_dataset,
        test_dataset
    )

    visualize_split_distribution(
        distribution_df
    )

    print(
        "\nDataset splitting completed successfully!"
    )
