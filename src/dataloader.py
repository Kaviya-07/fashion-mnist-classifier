import torch
import pandas as pd
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from src.config import (
    BATCH_SIZE,
    NUM_WORKERS,
    RANDOM_SEED,
    DEVICE,
    CLASS_NAMES,
    NUM_CLASSES,
    IMAGE_SIZE,
    INPUT_CHANNELS,
    PLOTS_DIR,
    METRICS_DIR
)

from src.dataset import (
    create_dataset_splits,
    denormalize_image
)

from src.utils import set_seed


# ==============================
# Create DataLoaders
# ==============================

def create_dataloaders(
    batch_size=BATCH_SIZE,
    augment=False
):
    """
    Create training, validation and testing
    DataLoaders for Fashion-MNIST.
    """

    train_dataset, val_dataset, test_dataset = (
        create_dataset_splits(
            augment=augment
        )
    )

    generator = torch.Generator()

    generator.manual_seed(RANDOM_SEED)

    pin_memory = DEVICE.type == "cuda"

    # Training DataLoader
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
        drop_last=False,
        generator=generator
    )

    # Validation DataLoader
    val_loader = DataLoader(
        dataset=val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
        drop_last=False
    )

    # Testing DataLoader
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
        drop_last=False
    )

    return train_loader, val_loader, test_loader


# ==============================
# Display DataLoader Information
# ==============================

def display_dataloader_info(
    train_loader,
    val_loader,
    test_loader
):

    print("\n" + "=" * 55)
    print("FASHION-MNIST DATALOADER INFORMATION")
    print("=" * 55)

    loaders = {
        "Training": train_loader,
        "Validation": val_loader,
        "Testing": test_loader
    }

    records = []

    for name, loader in loaders.items():

        total_images = len(loader.dataset)

        last_batch_size = (
            total_images % loader.batch_size
            or loader.batch_size
        )

        print(f"\n{name} DataLoader:")

        print(f"Total Images    : {total_images}")
        print(f"Batch Size      : {loader.batch_size}")
        print(f"Total Batches   : {len(loader)}")
        print(f"Last Batch Size : {last_batch_size}")
        print(f"Number Workers  : {loader.num_workers}")

        records.append({
            "Dataset": name,
            "Total Images": total_images,
            "Batch Size": loader.batch_size,
            "Total Batches": len(loader),
            "Last Batch Size": last_batch_size,
            "Number Workers": loader.num_workers
        })

    print("\n" + "=" * 55)

    summary_df = pd.DataFrame(records)

    save_path = METRICS_DIR / "dataloader_summary.csv"

    summary_df.to_csv(
        save_path,
        index=False
    )

    print(f"\nDataLoader summary saved: {save_path}")

    return summary_df


# ==============================
# Verify Batch Dimensions
# ==============================

def verify_batch_dimensions(loader, name):

    images, labels = next(iter(loader))

    print(f"\n{name} Batch Verification")
    print("-" * 45)

    print(f"Images Shape : {images.shape}")
    print(f"Labels Shape : {labels.shape}")
    print(f"Images Type  : {images.dtype}")
    print(f"Labels Type  : {labels.dtype}")

    print(f"Minimum Pixel: {images.min().item():.4f}")
    print(f"Maximum Pixel: {images.max().item():.4f}")

    print(f"Minimum Label: {labels.min().item()}")
    print(f"Maximum Label: {labels.max().item()}")

    # Verify image dimensions
    assert images.ndim == 4

    assert images.shape[1:] == (
        INPUT_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE
    )

    # Verify batch dimensions
    assert images.shape[0] == labels.shape[0]

    # Verify data types
    assert images.dtype == torch.float32
    assert labels.dtype == torch.int64

    # Verify label range
    assert labels.min().item() >= 0
    assert labels.max().item() < NUM_CLASSES

    # Verify numerical values
    assert torch.isfinite(images).all()

    print("Batch verification successful!")

    return images, labels


# ==============================
# Visualize Training Batch
# ==============================

def visualize_training_batch(images, labels):

    num_images = min(16, len(images))

    fig, axes = plt.subplots(
        4, 4,
        figsize=(10, 10)
    )

    axes = axes.flatten()

    for index, ax in enumerate(axes):

        if index < num_images:

            image = denormalize_image(
                images[index]
            )

            label = labels[index].item()

            ax.imshow(
                image.squeeze().cpu().numpy(),
                cmap="gray",
                vmin=0,
                vmax=1
            )

            ax.set_title(
                CLASS_NAMES[label],
                fontsize=11
            )

        ax.axis("off")

    fig.suptitle(
        "Fashion-MNIST Training Batch",
        fontsize=18,
        fontweight="bold"
    )

    plt.tight_layout()

    save_path = PLOTS_DIR / "training_batch.png"

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"\nTraining batch plot saved: {save_path}")

    plt.show()
    plt.close(fig)


# ==============================
# Verify Device Transfer
# ==============================

def verify_device_transfer(images, labels):

    images = images.to(DEVICE)
    labels = labels.to(DEVICE)

    print("\nDEVICE TRANSFER VERIFICATION")
    print("-" * 45)

    print(f"Configured Device: {DEVICE}")
    print(f"Images Device    : {images.device}")
    print(f"Labels Device    : {labels.device}")

    assert images.device.type == DEVICE.type
    assert labels.device.type == DEVICE.type

    print("Device transfer successful!")


# ==============================
# Main Execution
# ==============================

if __name__ == "__main__":

    set_seed(RANDOM_SEED)

    train_loader, val_loader, test_loader = (
        create_dataloaders(
            batch_size=BATCH_SIZE,
            augment=False
        )
    )

    display_dataloader_info(
        train_loader,
        val_loader,
        test_loader
    )

    train_images, train_labels = (
        verify_batch_dimensions(
            train_loader,
            "Training"
        )
    )

    verify_batch_dimensions(
        val_loader,
        "Validation"
    )

    verify_batch_dimensions(
        test_loader,
        "Testing"
    )

    verify_device_transfer(
        train_images,
        train_labels
    )

    visualize_training_batch(
        train_images,
        train_labels
    )

    print("\nDataLoader creation completed successfully!")
