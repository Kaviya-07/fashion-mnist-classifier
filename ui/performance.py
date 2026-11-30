import json
import streamlit as st
import pandas as pd

from src.config import METRICS_DIR, PLOTS_DIR
from ui.styles import render_header


def render_performance():

    render_header(
        "Model Performance",
        "Explore classification accuracy, evaluation "
        "metrics and training performance."
    )

    summary_path = (
        METRICS_DIR /
        "baseline_evaluation_summary.json"
    )

    if summary_path.exists():

        with open(
            summary_path, "r", encoding="utf-8"
        ) as file:

            metrics = json.load(file)

        st.subheader("BaselineCNN · Held-out test set")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Test Accuracy",
            f"{metrics['Test Accuracy Percentage']:.2f}%"
        )

        c2.metric(
            "Macro Precision",
            f"{metrics['Macro Precision'] * 100:.2f}%"
        )

        c3.metric(
            "Macro Recall",
            f"{metrics['Macro Recall'] * 100:.2f}%"
        )

        c4.metric(
            "Macro F1 Score",
            f"{metrics['Macro F1 Score'] * 100:.2f}%"
        )

    else:

        st.warning("Evaluation summary is not available.")

    improved_summary_path = METRICS_DIR / "improved_test_evaluation_summary.json"
    if improved_summary_path.exists():
        with improved_summary_path.open("r", encoding="utf-8") as file:
            improved_metrics = json.load(file)
        st.subheader("ImprovedCNN · Held-out test set")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Test Accuracy", f"{improved_metrics['Test Accuracy Percentage']:.2f}%")
        c2.metric("Macro Precision", f"{improved_metrics['Macro Precision'] * 100:.2f}%")
        c3.metric("Macro Recall", f"{improved_metrics['Macro Recall'] * 100:.2f}%")
        c4.metric("Macro F1 Score", f"{improved_metrics['Macro F1 Score'] * 100:.2f}%")

    st.write("")

    tab1, tab2, tab3 = st.tabs([
        "Training Curves",
        "Confusion Matrix",
        "Classification Report"
    ])

    with tab1:

        left, right = st.columns(2)

        loss_path = PLOTS_DIR / "baseline_loss_curve.png"

        accuracy_path = (
            PLOTS_DIR / "baseline_accuracy_curve.png"
        )

        with left:

            if loss_path.exists():
                st.image(str(loss_path))
            else:
                st.info("Loss curve not available.")

        with right:

            if accuracy_path.exists():
                st.image(str(accuracy_path))
            else:
                st.info("Accuracy curve not available.")

        improved_path = (
            PLOTS_DIR / "improved_training_curves.png"
        )

        if improved_path.exists():

            st.subheader("Improved CNN Training")

            st.image(str(improved_path))

    with tab2:

        matrix_path = (
            PLOTS_DIR / "baseline_confusion_matrix.png"
        )

        if matrix_path.exists():

            st.image(str(matrix_path), width=750)

        else:

            st.info("Confusion matrix not available.")

        improved_matrix_path = PLOTS_DIR / "improved_test_confusion_matrix.png"
        if improved_matrix_path.exists():
            st.subheader("ImprovedCNN")
            st.image(str(improved_matrix_path), use_container_width=True)

    with tab3:

        report_path = (
            METRICS_DIR /
            "baseline_classification_report.csv"
        )

        if report_path.exists():

            report = pd.read_csv(report_path)

            st.dataframe(
                report,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download Classification Report",
                data=report_path.read_bytes(),
                file_name=report_path.name,
                mime="text/csv"
            )

            improved_report_path = METRICS_DIR / "improved_test_classification_report.csv"
            if improved_report_path.exists():
                st.subheader("ImprovedCNN · Per-class metrics")
                improved_report = pd.read_csv(improved_report_path)
                st.dataframe(improved_report, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download ImprovedCNN Report",
                    data=improved_report_path.read_bytes(),
                    file_name=improved_report_path.name,
                    mime="text/csv"
                )

        else:

            st.info("Classification report not available.")
