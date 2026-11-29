import streamlit as st


def apply_styles():

    st.markdown("""
    <style>

    .block-container {
        max-width: 1450px;
        padding-top: 2rem;
        padding-bottom: 1.5rem;
    }

    [data-testid="stSidebar"] {
        background: #172554;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span {
        color: #FFFFFF !important;
    }

    .hero {
        background: linear-gradient(
            120deg, #312E81, #4F46E5
        );
        padding: 24px 28px;
        border-radius: 14px;
        margin-bottom: 20px;
        color: white;
    }

    .hero h1 {
        color: white !important;
        font-size: 28px;
        margin: 0 0 8px 0;
        padding: 0;
    }

    .hero p {
        color: #E0E7FF;
        font-size: 14px;
        margin: 0;
    }

    [data-testid="stMetric"] {
        background: white;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 16px;
        box-shadow: 0 2px 8px
            rgba(15, 23, 42, 0.04);
    }

    [data-testid="stMetricValue"] {
        color: #312E81;
        font-size: 26px;
    }

    .stButton > button {
        background: #4F46E5;
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        min-height: 42px;
    }

    .stButton > button:hover {
        background: #3730A3;
        color: white;
    }

    .sidebar-brand {
        font-size: 25px;
        font-weight: 800;
        letter-spacing: 1px;
        color: white;
    }

    .sidebar-subtitle {
        font-size: 12px;
        color: #C7D2FE;
        margin-bottom: 20px;
    }

    .footer {
        text-align: center;
        color: #64748B;
        font-size: 12px;
        margin-top: 30px;
        padding: 15px;
        border-top: 1px solid #E2E8F0;
    }

    @media (max-width: 768px) {

        .block-container {
            padding: 1rem;
        }

        .hero {
            padding: 18px;
        }

        .hero h1 {
            font-size: 22px;
        }

    }

    </style>
    """, unsafe_allow_html=True)


def render_header(title, description):

    st.markdown(
        f"""
        <div class="hero">
            <h1>{title}</h1>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_footer():

    st.markdown("""
    <div class="footer">
        Fashion AI | Fashion-MNIST Classification |
        Built with PyTorch and Streamlit
    </div>
    """, unsafe_allow_html=True)