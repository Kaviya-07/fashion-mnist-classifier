import streamlit as st

from src.config import (
    DEVICE,
    MODEL_DIR,
    BEST_MODEL_PATH
)

from src.predict import (
    load_prediction_model,
    predict_image
)


METADATA_PATH = MODEL_DIR / "best_model_metadata.json"


# Cache the trained model
@st.cache_resource(show_spinner=False)
def get_cached_model(weights_version, metadata_version):

    model, metadata = load_prediction_model(
        device=DEVICE
    )

    return model, metadata


# Load the model and invalidate cache if files change
def get_model():

    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model weights not found: {BEST_MODEL_PATH}"
        )

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Model metadata not found: {METADATA_PATH}"
        )

    return get_cached_model(
        BEST_MODEL_PATH.stat().st_mtime_ns,
        METADATA_PATH.stat().st_mtime_ns
    )


# Execute image classification
def classify_image(
    image_source,
    background_mode="auto",
    fashion_mnist_input=False,
    top_k=3
):

    model, metadata = get_model()

    result, processed_image, stages = predict_image(

        image_source=image_source,

        model=model,

        metadata=metadata,

        background_mode=background_mode,

        fashion_mnist_input=fashion_mnist_input,

        top_k=top_k
    )

    return result, processed_image, stages