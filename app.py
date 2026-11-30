import streamlit as st

st.set_page_config(
    page_title="Fashion AI | Clothing Classifier",
    page_icon="👕",
    layout="wide",
    initial_sidebar_state="expanded"
)

from ui.styles import apply_styles
from ui.dashboard import render_dashboard

from ui.classification import render_classification

from ui.performance import render_performance

from ui.comparison import render_comparison

from ui.about import render_about


def main():

    apply_styles()

    with st.sidebar:
        st.markdown(
            '<div class="sidebar-brand">FASHION<span class="brand-accent">AI</span></div>'
            '<div class="sidebar-subtitle">FASHION CLASSIFICATION PLATFORM</div>',
            unsafe_allow_html=True
        )
        page = st.radio(
            "Workspace",
            [
                "▦   Executive Dashboard",
                "▣   Image Classification",
                "◉   Model Performance",
                "▤   Model Comparison",
                "ⓘ   About Project",
            ],
            key="page_navigation",
            label_visibility="collapsed"
        )

    pages = {
        "▦   Executive Dashboard": render_dashboard,
        "▣   Image Classification": render_classification,
        "◉   Model Performance": render_performance,
        "▤   Model Comparison": render_comparison,
        "ⓘ   About Project": render_about
    }

    pages[page]()


if __name__ == "__main__":

    main()
    
