import hashlib
import json

import streamlit as st
import pandas as pd

from src.config import (
    BASE_DIR,
    CLASS_NAMES,
    IMAGE_SIZE
)

from src.preprocess import load_image

from ui.styles import render_header

from ui.model_service import (
    get_model,
    classify_image
)


SAMPLE_DIR = BASE_DIR / "assets" / "sample_images"

BACKGROUND_MODES = {
    "Auto Detect": "auto",
    "Light Background": "light",
    "Dark Background": "dark"
}


# ==============================
# Session State
# ==============================

def initialize_session():

    defaults = {
        "prediction_result": None,
        "processed_image": None,
        "preprocessing_stages": None,
        "prediction_signature": None
    }

    for key, value in defaults.items():

        if key not in st.session_state:
            st.session_state[key] = value


def clear_prediction():

    st.session_state.prediction_result = None

    st.session_state.processed_image = None

    st.session_state.preprocessing_stages = None

    st.session_state.prediction_signature = None


# ==============================
# Model Information
# ==============================

def render_model_information():

    try:

        _, metadata = get_model()

        st.success(
            f"Model Ready: {metadata['model_name']}"
        )

        return metadata

    except Exception as error:

        st.error(
            f"Unable to load the trained model: {error}"
        )

        st.info(
            "Verify best_model.pt and "
            "best_model_metadata.json in the models folder."
        )

        return None


# ==============================
# Dataset Metrics
# ==============================

def render_dataset_metrics():

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Training Images", "54,000")

    c2.metric("Validation Images", "6,000")

    c3.metric("Test Images", "10,000")

    c4.metric("Fashion Categories", "10")


# ==============================
# Select Input Image
# ==============================

def select_input_image():

    source = st.radio(

        "Select image source",

        ["Upload Image", "Sample Image"],

        horizontal=True
    )

    image_bytes = None

    image_name = None

    if source == "Upload Image":

        uploaded_file = st.file_uploader(

            "Upload a clothing image",

            type=["jpg", "jpeg", "png"],

            help="Maximum file size: 10 MB"
        )

        if uploaded_file is not None:

            image_bytes = uploaded_file.getvalue()

            image_name = uploaded_file.name

    else:

        samples = sorted([

            path for path in SAMPLE_DIR.glob("*")

            if path.is_file()

            and path.suffix.lower()
            in [".jpg", ".jpeg", ".png"]
        ])

        if not samples:

            st.warning("No sample images available.")

        else:

            selected = st.selectbox(

                "Choose a sample image",

                samples,

                format_func=lambda path:
                    path.stem.replace("_", " ").title()
            )

            try:

                if selected.stat().st_size > 10 * 1024 * 1024:

                    raise ValueError(
                        "Sample image exceeds 10 MB."
                    )

                image_bytes = selected.read_bytes()

                image_name = selected.name

            except (OSError, ValueError) as error:

                st.error(str(error))

    return image_bytes, image_name, source


# ==============================
# Image Preview
# ==============================

def render_image_preview(image_bytes, image_name):

    if image_bytes is None:

        st.info(
            "Upload an image or choose a sample "
            "to get started."
        )

        return None

    try:

        image = load_image(image_bytes)

        st.image(

            image,

            caption="Original Image",

            width=260
        )

        st.caption(f"File: {image_name}")

        st.caption(
            f"Dimensions: "
            f"{image.width} × {image.height}"
        )

        st.caption(
            f"File Size: "
            f"{len(image_bytes) / 1024:.2f} KB"
        )

        return image

    except Exception as error:

        st.error(f"Invalid image: {error}")

        return None


# ==============================
# Prediction Result Panel
# ==============================

def render_prediction_results(result):

    st.subheader("Prediction Results")

    if result is None:

        st.info(
            "Select an image and click "
            "Classify Image to view results."
        )

        c1, c2 = st.columns(2)

        c1.metric("Predicted Class", "—")

        c2.metric("Confidence", "—")

        return

    st.success("Classification completed successfully!")

    st.caption("Predicted Fashion Category")

    st.title(result["predicted_class"])

    confidence = result["confidence_percentage"]

    c1, c2 = st.columns(2)

    c1.metric(
        "Confidence Score",
        f"{confidence:.2f}%"
    )

    c2.metric(
        "Inference Time",
        f"{result['inference_time_ms']:.2f} ms"
    )

    st.progress(
        min(max(result["confidence"], 0.0), 1.0)
    )

    if confidence < 60:

        st.warning(
            "Low model confidence. Try a clearer "
            "image with a plain background."
        )

    st.divider()

    st.subheader("Top 3 Predictions")

    for item in result["top_predictions"]:

        left, right = st.columns([3, 1])

        left.markdown(
            f"**{item['rank']}. {item['class_name']}**"
        )

        right.write(
            f"{item['confidence_percentage']:.2f}%"
        )

        st.progress(
            min(max(item["confidence"], 0.0), 1.0)
        )

    st.divider()

    st.caption(
        f"Model: {result['model_name']} | "
        f"Device: {result['device'].upper()}"
    )

    st.caption(
        f"Preprocessing: "
        f"{result['preprocessing_time_ms']:.2f} ms"
    )

    st.caption(
        f"Total Prediction Time: "
        f"{result['total_time_ms']:.2f} ms"
    )

    st.caption(
        "Confidence is a model probability score, "
        "not a guarantee of correctness."
    )


# ==============================
# Preprocessing Visualization
# ==============================

def render_preprocessing():

    stages = st.session_state.preprocessing_stages

    if stages is None:
        return

    st.subheader("Image Preprocessing")

    columns = st.columns(len(stages))

    for column, (name, image) in zip(
        columns,
        stages.items()
    ):

        with column:

            st.image(
                image,
                caption=name,
                use_container_width=True
            )

    st.caption(
        "The final image is converted into a "
        "normalized tensor with shape (1, 1, 28, 28)."
    )


# ==============================
# Probability Analysis
# ==============================

def render_probability_analysis(result):

    st.subheader("Class Probability Analysis")

    probability_df = pd.DataFrame(
        result["all_probabilities"]
    )

    probability_df = probability_df.sort_values(

        "probability_percentage",

        ascending=False
    )

    chart_df = probability_df[[
        "class_name",
        "probability_percentage"
    ]].rename(columns={

        "class_name": "Fashion Category",

        "probability_percentage": "Probability (%)"
    })

    st.bar_chart(

        chart_df,

        x="Fashion Category",

        y="Probability (%)",

        color="#4F46E5"
    )

    display_df = chart_df.copy()

    display_df["Probability (%)"] = (
        display_df["Probability (%)"].round(4)
    )

    st.dataframe(

        display_df,

        hide_index=True,

        use_container_width=True
    )

    total = probability_df[
        "probability_percentage"
    ].sum()

    st.caption(
        f"Total Probability: {total:.4f}%"
    )

    return probability_df


# ==============================
# Download Reports
# ==============================

def render_downloads(result, probability_df):

    st.subheader("Download Prediction Reports")

    json_data = json.dumps(

        result,

        indent=4,

        allow_nan=False
    )

    csv_data = probability_df.to_csv(
        index=False
    )

    c1, c2 = st.columns(2)

    with c1:

        st.download_button(

            label="Download JSON Report",

            data=json_data,

            file_name="fashion_prediction.json",

            mime="application/json",

            use_container_width=True
        )

    with c2:

        st.download_button(

            label="Download Probability CSV",

            data=csv_data,

            file_name="fashion_probabilities.csv",

            mime="text/csv",

            use_container_width=True
        )


# ==============================
# Main Classification Page
# ==============================

def render_classification():

    initialize_session()

    render_header(

        "Fashion Image Classification",

        "Upload clothing images and discover "
        "their category using a trained CNN."
    )

    metadata = render_model_information()

    render_dataset_metrics()

    st.write("")

    left, right = st.columns([1, 1])

    with left:

        with st.container(border=True):

            st.subheader("Input Image")

            image_bytes, image_name, source = (
                select_input_image()
            )

            image = render_image_preview(

                image_bytes,

                image_name
            )

            background = st.selectbox(

                "Background Type",

                list(BACKGROUND_MODES.keys())
            )

            is_dataset_sample = (

                source == "Sample Image"

                and image_name in [
                    "tshirt.png",
                    "ankle_boot.png"
                ]

                and image is not None

                and image.size == (
                    IMAGE_SIZE,
                    IMAGE_SIZE
                )
            )

            fashion_mnist_input = st.checkbox(

                "Original Fashion-MNIST image",

                value=is_dataset_sample,

                key=f"dataset_mode_{source}_{image_name}",

                help=(
                    "Enable only for original "
                    "28 × 28 Fashion-MNIST images."
                )
            )

            # Identify the current image and settings
            signature = None

            if image_bytes is not None:

                signature = (

                    hashlib.sha256(
                        image_bytes
                    ).hexdigest(),

                    background,

                    fashion_mnist_input,

                    metadata["model_name"]
                    if metadata else None,

                    metadata.get("best_epoch")
                    if metadata else None
                )

            # Clear old results when inputs change
            if (
                signature
                != st.session_state.prediction_signature
            ):

                clear_prediction()

            classify = st.button(

                "Classify Image",

                type="primary",

                use_container_width=True,

                disabled=(
                    image is None
                    or metadata is None
                )
            )

            if classify:

                clear_prediction()

                try:

                    with st.spinner(
                        "Analyzing clothing image..."
                    ):

                        result, processed, stages = (
                            classify_image(

                                image_source=image_bytes,

                                background_mode=(
                                    BACKGROUND_MODES[
                                        background
                                    ]
                                ),

                                fashion_mnist_input=(
                                    fashion_mnist_input
                                ),

                                top_k=3
                            )
                        )

                    st.session_state.prediction_result = (
                        result
                    )

                    st.session_state.processed_image = (
                        processed
                    )

                    st.session_state.preprocessing_stages = (
                        stages
                    )

                    st.session_state.prediction_signature = (
                        signature
                    )

                except Exception as error:

                    clear_prediction()

                    st.error(
                        f"Classification failed: {error}"
                    )

            if st.button(

                "Clear Results",

                use_container_width=True
            ):

                clear_prediction()

    with right:

        with st.container(border=True):

            render_prediction_results(
                st.session_state.prediction_result
            )

    result = st.session_state.prediction_result

    if result is not None:

        st.divider()

        tab1, tab2, tab3 = st.tabs([

            "Preprocessing",

            "Class Probabilities",

            "Download Reports"
        ])

        with tab1:

            render_preprocessing()

        with tab2:

            probability_df = (
                render_probability_analysis(result)
            )

        with tab3:

            render_downloads(
                result,
                probability_df
            )

    with st.expander(
        "Supported Fashion Categories"
    ):

        columns = st.columns(5)

        for index, name in enumerate(CLASS_NAMES):

            columns[index % 5].write(
                f"{index}. {name}"
            )
