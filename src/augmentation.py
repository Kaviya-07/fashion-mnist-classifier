import torch
import matplotlib.pyplot as plt

from src.config import (
    CLASS_NAMES,
    PLOTS_DIR,
    RANDOM_SEED
)

from src.dataset import (
    create_dataset_splits,
    denormalize_image
)

from src.utils import set_seed


def verify_augmentation():

    set_seed(RANDOM_SEED)

    train_dataset, val_dataset, test_dataset = (
        create_dataset_splits(augment=True)
    )

    print("\nTRAINING TRANSFORMS")
    print(train_dataset.dataset.transform)

    print("\nVALIDATION TRANSFORMS")
    print(val_dataset.dataset.transform)

    print("\nTEST TRANSFORMS")
    print(test_dataset.transform)

    # Verify dataset sizes
    assert len(train_dataset) == 54000
    assert len(val_dataset) == 6000
    assert len(test_dataset) == 10000

    # Verify training and validation do not overlap
    assert not set(train_dataset.indices).intersection(
        val_dataset.indices
    )

    # Verify augmentation changes training images
    original, label = train_dataset[0]

    variations = [
        train_dataset[0]
        for _ in range(10)
    ]

    assert all(
        sample_label == label
        for _, sample_label in variations
    )

    assert any(
        not torch.equal(original, image)
        for image, _ in variations
    ), "Training augmentation did not change the image."

    # Verify validation images remain unchanged
    val_image_1, val_label_1 = val_dataset[0]
    val_image_2, val_label_2 = val_dataset[0]

    assert torch.equal(val_image_1, val_image_2)
    assert val_label_1 == val_label_2

    # Verify test images remain unchanged
    test_image_1, test_label_1 = test_dataset[0]
    test_image_2, test_label_2 = test_dataset[0]

    assert torch.equal(test_image_1, test_image_2)
    assert test_label_1 == test_label_2

    print("\nAugmentation verification successful!")
    print("Training augmentation: Enabled")
    print("Validation augmentation: Disabled")
    print("Testing augmentation: Disabled")

    return train_dataset


def visualize_augmentation(train_dataset):

    raw_dataset, _, _ = create_dataset_splits(
        augment=False
    )

    assert train_dataset.indices == raw_dataset.indices

    fig, axes = plt.subplots(
        5, 6,
        figsize=(13, 11)
    )

    for row in range(5):

        original_image, label = raw_dataset[row]

        axes[row, 0].imshow(
            denormalize_image(original_image).squeeze(),
            cmap="gray",
            vmin=0,
            vmax=1
        )

        axes[row, 0].set_title(
            f"Original\n{CLASS_NAMES[label]}"
        )

        axes[row, 0].axis("off")

        for col in range(1, 6):

            image, augmented_label = train_dataset[row]

            assert augmented_label == label

            axes[row, col].imshow(
                denormalize_image(image).squeeze(),
                cmap="gray",
                vmin=0,
                vmax=1
            )

            axes[row, col].set_title(
                f"Augmented {col}"
            )

            axes[row, col].axis("off")

    fig.suptitle(
        "Fashion-MNIST Data Augmentation",
        fontsize=18,
        fontweight="bold"
    )

    fig.tight_layout(rect=[0, 0, 1, 0.95])

    save_path = PLOTS_DIR / "data_augmentation.png"

    fig.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Augmentation plot saved: {save_path}")


if __name__ == "__main__":

    dataset = verify_augmentation()

    visualize_augmentation(dataset)

    print("\nDATA AUGMENTATION COMPLETED")