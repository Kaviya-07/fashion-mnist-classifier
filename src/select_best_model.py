import json
import shutil

from src.config import MODEL_DIR, BEST_MODEL_PATH


def select_best_model():

    candidates = []

    for prefix in ["baseline", "improved"]:

        model_path = MODEL_DIR / f"{prefix}_model.pt"

        metadata_path = (
            MODEL_DIR / f"{prefix}_model_metadata.json"
        )

        if not model_path.exists():
            raise FileNotFoundError(model_path)

        if not metadata_path.exists():
            raise FileNotFoundError(metadata_path)

        with open(metadata_path, "r", encoding="utf-8") as file:
            metadata = json.load(file)

        candidates.append((model_path, metadata))

        print(
            f"{metadata['model_name']}: "
            f"{metadata['best_validation_accuracy']:.2f}%"
        )

    # Select using validation performance
    source_path, metadata = max(
        candidates,
        key=lambda item: (
            item[1]["best_validation_accuracy"],
            -item[1]["best_validation_loss"],
            -item[1]["trainable_parameters"]
        )
    )

    shutil.copy2(source_path, BEST_MODEL_PATH)

    metadata.update({
        "model_file": BEST_MODEL_PATH.name,
        "selected_model": metadata["model_name"],
        "source_model_file": source_path.name,
        "selection_criterion": (
            "Highest validation accuracy, "
            "then lowest validation loss, "
            "then fewest parameters"
        )
    })

    metadata_path = MODEL_DIR / "best_model_metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\nBEST MODEL SELECTED SUCCESSFULLY")
    print(f"Selected Model: {metadata['model_name']}")
    print(f"Model saved: {BEST_MODEL_PATH}")
    print(f"Metadata saved: {metadata_path}")


if __name__ == "__main__":
    select_best_model()