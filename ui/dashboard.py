import json

import streamlit as st

from src.config import CLASS_NAMES, METRICS_DIR, MODEL_DIR, PLOTS_DIR
from ui.styles import render_header


def _read_json(path):
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return None


def _go_to(page):
    st.session_state.page_navigation = page


def render_dashboard():
    metadata = _read_json(MODEL_DIR / "best_model_metadata.json")
    metrics = _read_json(METRICS_DIR / "baseline_evaluation_summary.json")
    model_ready = (MODEL_DIR / "best_model.pt").exists()

    render_header(
        "Dashboard",
        "A clear overview of your image classifier and its latest evaluation."
    )

    model_name = metadata.get("model_name", "Fashion CNN") if metadata else "Fashion CNN"
    validation_accuracy = metadata.get("best_validation_accuracy") if metadata else None
    test_accuracy = metrics.get("Test Accuracy Percentage") if metrics else None

    status_label = "Ready" if model_ready else "Model unavailable"
    st.markdown(
        f'<div class="dashboard-status"><span class="status-dot {"ready" if model_ready else "missing"}"></span>'
        f'<span><strong>{status_label}</strong><small>{model_name}</small></span>'
        '<span class="status-note">DEPLOYMENT MODEL</span></div>',
        unsafe_allow_html=True
    )

    a, b, c, d = st.columns(4)
    a.metric("Test accuracy", f"{test_accuracy:.2f}%" if test_accuracy is not None else "—")
    b.metric("Validation accuracy", f"{validation_accuracy:.2f}%" if validation_accuracy is not None else "—")
    c.metric("Categories", "10")
    d.metric("Dataset images", "70,000")

    st.markdown('<div class="section-heading">Get started</div>', unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("#### Classify an image")
            st.write("Upload a clothing image or use a sample to see the predicted category and confidence.")
            st.button("Open image classifier", type="primary", on_click=_go_to, args=("▣   Image Classification",), use_container_width=True)
    with right:
        with st.container(border=True):
            st.markdown("#### Review model results")
            st.write("Explore evaluation scores, training curves and the confusion matrix.")
            st.button("View performance", on_click=_go_to, args=("◉   Model Performance",), use_container_width=True)

    st.markdown('<div class="section-heading">Fashion-MNIST categories</div>', unsafe_allow_html=True)
    st.caption("The model recognizes these 10 clothing classes.")
    cols = st.columns(5)
    for index, name in enumerate(CLASS_NAMES):
        cols[index % 5].markdown(
            f'<div class="category-chip"><span>{index:02}</span>{name}</div>',
            unsafe_allow_html=True
        )

    matrix_path = PLOTS_DIR / "baseline_confusion_matrix.png"
    if matrix_path.exists():
        with st.expander("Preview confusion matrix"):
            st.image(str(matrix_path), use_container_width=True)
