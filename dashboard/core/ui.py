"""Shared Streamlit layout and factual context banners."""
from __future__ import annotations

import streamlit as st

# Streamlit's native Material Symbols are vector-style icons from the Material
# family, also represented in the React Icons catalogue. They work in native
# navigation without a separate React/Node.js frontend.
PAGE_ICONS = {
    "Retail Customer Intelligence": ":material/dashboard:",
    "Sales & Customer Activity": ":material/show_chart:",
    "RFM Segmentation": ":material/groups:",
    "Cohort Retention": ":material/calendar_month:",
    "Customer Risk Explorer": ":material/person_search:",
    "SHAP Explanations": ":material/account_tree:",
    "Model Diagnostics": ":material/query_stats:",
    "Retention Campaign Planner": ":material/tune:",
    "Methodology": ":material/menu_book:",
}


def apply_theme() -> None:
    st.markdown('''<style>
    .block-container {padding-top: 1.8rem; padding-bottom: 2rem; max-width: 1330px;}
    h1, h2, h3 {letter-spacing: -0.025em;}
    h1 {font-weight: 770 !important;}
    [data-testid="stMetric"] {background: #ffffff; border: 1px solid #e1e8f0;
        border-radius: 13px; padding: 15px 18px; box-shadow: 0px 3px 12px rgba(12,37,65,.025);}
    [data-testid="stSidebar"] {background: #edf3f8;}
    .eyebrow {color: #087b7b; font-weight: 780; text-transform: uppercase;
        font-size: .78rem; letter-spacing: .12em; margin-bottom:.3rem;}
    .subcopy {color: #57677b; font-size: 1.02rem; margin-top:-.25rem; margin-bottom: 1.4rem;}
    .small-note {color: #637387; font-size: .86rem;}
    .hero {padding: 21px 25px; border-radius: 17px; background:
        linear-gradient(110deg,#102e46 0%,#12556a 68%,#087e80 100%);
        color: white; margin: 0 0 23px 0;}
    .hero p {color:#d7e8ee !important; margin-bottom:0;}
    .hero h2 {color:white !important; margin:.2rem 0 .5rem 0;}
    </style>''', unsafe_allow_html=True)


def heading(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(f'<div class="eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.markdown(f"# {PAGE_ICONS.get(title, '')} {title}")
    st.markdown(f'<div class="subcopy">{subtitle}</div>', unsafe_allow_html=True)


def demo_warning(mode: str, detailed: bool = False) -> None:
    if mode == "demo":
        st.info("**Public demonstration:** Sales, segment, cohort and model-summary charts use verified historical aggregates. "
                "Individual risk and RFM rows are synthetic examples, not actual customers.")
    elif detailed:
        st.caption("Local historical records. Customer IDs are pseudonymous; do not publish or share detailed exports by default.")


def historical_note() -> None:
    st.caption("Historical retrospective analysis (2009–2011). The outcome is 90-day purchasing inactivity, "
               "not permanent churn. The August–September 2011 outcomes had been examined before follow-up calibration, so comparisons are exploratory.")


def scenario_note() -> None:
    st.warning("**Hypothetical economics only.** Treatment efficacy, gross margin and avoided-order value are assumed. "
               "This dashboard does not establish incremental retention, causal effects or campaign ROI.")
