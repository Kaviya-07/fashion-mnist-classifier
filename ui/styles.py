import streamlit as st


def apply_styles():

    st.markdown("""
    <style>

    :root {
        --ink: #172033;
        --muted: #687386;
        --line: #E6EAF0;
        --accent: #6847E8;
    }

    .stApp { background: #F6F7FB; color: var(--ink); }

    .block-container {
        max-width: 1500px;
        padding: 2.1rem 2.5rem 2rem;
    }

    [data-testid="stSidebar"] {
        background: #172F53;
        border-right: 1px solid #24466F;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span { color: #F5F4FA; }

    [data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding-top: 0; }
    [data-testid="stSidebar"] .block-container {
        box-sizing: border-box;
        width: 100%;
        min-width: 0;
        padding: 6.2rem 1.3rem 1.5rem;
        overflow-x: hidden;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] > label { display: none; }
    [data-testid="stSidebar"] [role="radiogroup"] {
        gap: 5px;
        border-bottom: 1px solid rgba(221, 235, 255, 0.9);
        border-radius: 0 0 10px 10px;
        padding-bottom: 1.1rem;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label {
        display: flex;
        align-items: center;
        min-height: 51px;
        padding: 0.5rem 0.8rem;
        border-radius: 0;
        color: #E2EBF8;
        font-size: 15px;
        font-weight: 450;
        cursor: pointer;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label input {
        width: 0;
        height: 0;
        opacity: 0;
        margin: 0;
        padding: 0;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:hover { background: rgba(255, 255, 255, 0.08); }
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: #4B91E2;
        color: #FFFFFF;
        font-weight: 700;
    }

    .hero {
        padding: 0 0 1.15rem;
        margin-bottom: 1.3rem;
        border-bottom: 1px solid var(--line);
    }

    .hero h1 {
        color: var(--ink) !important;
        font-size: 30px;
        font-weight: 750;
        letter-spacing: -0.7px;
        margin: 0 0 6px 0;
        padding: 0;
    }

    .hero p {
        color: var(--muted);
        font-size: 15px;
        margin: 0;
    }

    .sidebar-brand { display: block; box-sizing: border-box; max-width: 100%; color: #FFFFFF; font-size: 26px; font-weight: 800; letter-spacing: -0.8px; margin: 0 0 0.65rem 0.25rem; white-space: nowrap; }
    .brand-accent { color: #8EC3FF !important; }
    .sidebar-subtitle { display: block; box-sizing: border-box; max-width: 100%; color: #E0E9F7 !important; font-size: 10px; letter-spacing: 1.4px; line-height: 1.6; margin: 0 0 3.9rem 0.25rem; white-space: normal; overflow-wrap: anywhere; }

    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 13px;
        padding: 15px 17px;
        box-shadow: 0 3px 12px rgba(20, 27, 45, 0.035);
    }

    [data-testid="stMetricValue"] {
        color: #282143;
        font-size: 25px;
        font-weight: 700;
    }
    [data-testid="stMetricLabel"] { color: #697386; }

    [data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 13px;
        border-color: var(--line);
        background: #FFFFFF;
        box-shadow: 0 3px 12px rgba(20, 27, 45, 0.025);
    }

    .stButton > button {
        background: var(--accent);
        color: white;
        border: none;
        border-radius: 9px;
        font-weight: 600;
        min-height: 43px;
    }

    .stButton > button:hover {
        background: #5736D2;
        color: white;
    }

    .dashboard-status {
        display: flex; align-items: center; gap: 11px; background: white;
        border: 1px solid var(--line); border-radius: 12px; padding: 12px 16px;
        margin: 0 0 1rem; box-shadow: 0 3px 12px rgba(20, 27, 45, 0.025);
    }
    .dashboard-status strong { display: block; color: var(--ink); font-size: 13px; }
    .dashboard-status small { display: block; color: var(--muted); font-size: 12px; margin-top: 2px; }
    .status-dot { width: 9px; height: 9px; border-radius: 50%; flex: 0 0 auto; }
    .status-dot.ready { background: #20A879; box-shadow: 0 0 0 4px #E5F6EF; }
    .status-dot.missing { background: #D97706; box-shadow: 0 0 0 4px #FFF3DF; }
    .status-note { margin-left: auto; color: #858DA0; font-size: 9px; font-weight: 700; letter-spacing: 1.2px; }
    .section-heading { color: var(--ink); font-size: 18px; font-weight: 700; margin: 1.7rem 0 0.35rem; }
    .category-chip {
        display: flex; align-items: center; gap: 9px; background: white;
        border: 1px solid var(--line); border-radius: 9px; padding: 10px 11px;
        color: #353C4C; font-size: 13px; margin: 0 0 9px;
    }
    .category-chip span { color: #8B7AE1; font-size: 10px; font-weight: 700; }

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
