import streamlit as st


st.set_page_config(
    page_title="Fashion AI | Clothing Classifier",
    page_icon="👕",
    layout="wide",
    initial_sidebar_state="expanded"
)


from ui.styles import apply_styles, render_footer

from ui.classification import render_classification

from ui.performance import render_performance

from ui.comparison import render_comparison

from ui.about import render_about


def main():

    apply_styles()

    with st.sidebar:

        st.markdown("""
        <div class="sidebar-brand">
            FASHION AI
        </div>
        <div class="sidebar-subtitle">
            DEEP LEARNING CLASSIFIER
        </div>
        """, unsafe_allow_html=True)

        st.divider()

        page = st.radio(
            "Navigation",
            [
                "Image Classification",
                "Model Performance",
                "Model Comparison",
                "About Project"
            ],
            label_visibility="collapsed"
        )

        st.divider()

        st.markdown("### Project Information")

        st.caption("Dataset: Fashion-MNIST")

        st.caption("Framework: PyTorch")

        st.caption("Frontend: Streamlit")

        st.caption("Version: 1.0.0")

    pages = {
        "Image Classification": render_classification,
        "Model Performance": render_performance,
        "Model Comparison": render_comparison,
        "About Project": render_about
    }

    pages[page]()

    render_footer()


if __name__ == "__main__":

    main()
    