import streamlit as st

from src.config import BASE_DIR, CLASS_NAMES
from ui.styles import render_header


def render_about():

    render_header(
        "About the Project",
        "Deep learning-based clothing image "
        "classification using Fashion-MNIST."
    )

    st.subheader("Project Overview")

    st.write("""
    Fashion AI is a deep learning application designed
    to classify clothing images into ten fashion
    categories using a Convolutional Neural Network.

    The project covers dataset exploration, preprocessing,
    model training, evaluation, optimization and
    web application deployment.
    """)

    report_path = BASE_DIR / "reports" / "project_report.md"
    if report_path.exists():
        st.download_button(
            "Download Project Report",
            data=report_path.read_bytes(),
            file_name="Fashion-MNIST-Project-Report.md",
            mime="text/markdown",
        )

    st.subheader("Dataset Information")

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Images", "70,000")
    c2.metric("Image Size", "28 × 28")
    c3.metric("Classes", "10")

    st.subheader("Technology Stack")

    technologies = {
        "Python": "Core programming language",
        "PyTorch": "Deep learning model development",
        "Torchvision": "Dataset and image transformations",
        "Streamlit": "Web application frontend",
        "Pandas": "Data analysis and reporting",
        "NumPy": "Numerical operations",
        "Matplotlib": "Data visualization",
        "Seaborn": "Statistical visualization",
        "Scikit-learn": "Model evaluation",
        "Pillow": "Image processing"
    }

    left, right = st.columns(2)

    for index, (name, description) in enumerate(
        technologies.items()
    ):

        column = left if index % 2 == 0 else right

        with column:

            with st.container(border=True):

                st.markdown(f"**{name}**")

                st.caption(description)

    st.subheader("Supported Clothing Categories")

    columns = st.columns(5)

    for index, name in enumerate(CLASS_NAMES):

        with columns[index % 5]:

            with st.container(border=True):

                st.caption(f"Class {index}")

                st.write(name)

    st.subheader("Project Limitations")

    st.write("""
    The model is trained on low-resolution grayscale
    Fashion-MNIST images. Predictions on real-world
    photographs may be less accurate.

    Complex backgrounds, multiple clothing items
    and poor lighting can affect classification.
    Model confidence is not a guarantee of correctness.
    """)
