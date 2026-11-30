import json
import streamlit as st
import pandas as pd

from src.config import (
    MODEL_DIR,
    METRICS_DIR,
    PLOTS_DIR
)

from ui.styles import render_header


def render_comparison():

    render_header(
        "Model Comparison",
        "Compare both CNNs using the same held-out test set, "
        "alongside their architecture and training cost."
    )

    metadata_path = (
        MODEL_DIR / "best_model_metadata.json"
    )

    if metadata_path.exists():

        with open(
            metadata_path, "r", encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        st.success(
            f"Selected Deployment Model: "
            f"{metadata['model_name']}"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Selected Model",
            metadata["model_name"]
        )

        c2.metric(
            "Validation Accuracy",
            f"{metadata['best_validation_accuracy']:.2f}%"
        )

        c3.metric(
            "Trainable Parameters",
            f"{metadata['trainable_parameters']:,}"
        )

    else:

        st.warning("Best model metadata is not available.")

    st.subheader("Architecture Comparison")

    architecture = pd.DataFrame({

        "Feature": [
            "Convolution Layers",
            "Trainable Parameters",
            "Batch Normalization",
            "Dropout",
            "Data Augmentation",
            "Optimizer",
            "Loss Function"
        ],

        "Baseline CNN": [
            "2",
            "421,642",
            "No",
            "No",
            "No",
            "Adam",
            "CrossEntropyLoss"
        ],

        "Improved CNN": [
            "3",
            "897,130",
            "Yes",
            "30%",
            "Yes",
            "Adam",
            "CrossEntropyLoss"
        ]
    })

    st.dataframe(
        architecture,
        use_container_width=True,
        hide_index=True
    )

    comparison_path = (
        METRICS_DIR /
        "model_performance_comparison.csv"
    )

    if comparison_path.exists():

        st.subheader("Performance Metrics")

        comparison = pd.read_csv(comparison_path)

        st.caption("Both models are evaluated on the same 10,000 Fashion-MNIST test images.")

        if len(comparison) == 2:
            baseline = comparison.loc[comparison["Model"] == "BaselineCNN"].iloc[0]
            improved = comparison.loc[comparison["Model"] == "ImprovedCNN"].iloc[0]
            a, b, c = st.columns(3)
            a.metric("Test accuracy change", f"{improved['Test Accuracy (%)'] - baseline['Test Accuracy (%)']:+.2f} pp")
            b.metric("Macro F1 change", f"{improved['Macro F1 (%)'] - baseline['Macro F1 (%)']:+.2f} pp")
            c.metric("Parameter change", f"{(improved['Trainable Parameters'] / baseline['Trainable Parameters'] - 1) * 100:+.1f}%")

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Comparison Report",
            data=comparison_path.read_bytes(),
            file_name=comparison_path.name,
            mime="text/csv"
        )

    else:

        st.info("Run `python -m src.evaluate_improved` and then `python -m src.compare_models` to generate the comparison.")

    tab1, tab2, tab3 = st.tabs([
        "Performance",
        "Class-wise Results",
        "Model Efficiency"
    ])

    with tab1:

        path = (
            PLOTS_DIR /
            "model_performance_comparison.png"
        )

        if path.exists():
            st.image(str(path))
        else:
            st.info("Performance comparison not available.")

    with tab2:

        path = (
            PLOTS_DIR /
            "model_classwise_f1_comparison.png"
        )

        if path.exists():
            st.image(str(path))
        else:
            st.info("Class-wise comparison not available.")

    with tab3:

        path = (
            PLOTS_DIR /
            "model_efficiency_comparison.png"
        )

        if path.exists():
            st.image(str(path))
        else:
            st.info("Efficiency comparison not available.")
