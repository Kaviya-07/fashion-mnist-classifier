from src.config import (
    BASE_DIR,
    DATA_DIR,
    MODEL_DIR,
    DEVICE,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    NUM_CLASSES,
    CLASS_NAMES
)

from src.utils import set_seed, get_device_name


def main():

    set_seed()

    print("=" * 55)
    print("FASHION-MNIST CLASSIFIER USING PYTORCH")
    print("=" * 55)

    print(f"Project Directory : {BASE_DIR}")
    print(f"Dataset Directory : {DATA_DIR}")
    print(f"Model Directory   : {MODEL_DIR}")
    print(f"Training Device   : {DEVICE}")
    print(f"Device Name       : {get_device_name()}")
    print(f"Batch Size        : {BATCH_SIZE}")
    print(f"Epochs            : {EPOCHS}")
    print(f"Learning Rate     : {LEARNING_RATE}")
    print(f"Number of Classes : {NUM_CLASSES}")

    print("\nClothing Categories:")

    for index, class_name in enumerate(CLASS_NAMES):
        print(f"{index} - {class_name}")

    print("\nConfiguration loaded successfully!")
    print("=" * 55)


if __name__ == "__main__":
    main()
