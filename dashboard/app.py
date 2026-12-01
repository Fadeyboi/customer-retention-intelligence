"""Retail Customer Intelligence — Streamlit app entry point.

From repository root: python -m streamlit run dashboard/app.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
from dashboard.core.data import load_bundle
from dashboard.core.ui import apply_theme, PAGE_ICONS
from dashboard.views import overview, sales, segments, cohorts, risk, explanations, diagnostics, planner, methods

st.set_page_config(page_title="Retail Customer Intelligence | Retention Analytics", page_icon=":material/analytics:", layout="wide", initial_sidebar_state="expanded")
apply_theme()

@st.cache_data(show_spinner="Loading validated project exports…", ttl=600)
def get_data(mode: str, project_root: str):
    return load_bundle(mode=mode, project_root=Path(project_root))

mode = os.getenv("RETENTION_DATA_MODE", "demo").lower()
root = os.getenv("RETENTION_PROJECT_ROOT", str(PROJECT_ROOT))
try:
    bundle = get_data(mode, root)
except (FileNotFoundError, ValueError, KeyError) as exc:
    st.error("Dashboard data could not be loaded. See the details below and the README for the required export paths.")
    st.code(str(exc))
    st.stop()

st.sidebar.markdown("### :material/analytics: Retail Customer Intelligence")
st.sidebar.caption("Historical retail analytics · 2009–2011")
st.sidebar.divider()
st.sidebar.markdown("**Data source**")
st.sidebar.success("Local validated outputs" if bundle.mode == "local" else "Public demonstration")
st.sidebar.caption("Historical outcomes are retrospective; no live predictions or campaign outcomes are claimed.")
st.sidebar.divider()
st.sidebar.caption("Data: UCI Online Retail II · Daqing Chen · CC BY 4.0")

pages = {
    "Executive overview": [st.Page(lambda: overview.render(bundle),title="Overview",icon=PAGE_ICONS["Retail Customer Intelligence"],url_path="overview")],
    "Business analytics": [
        st.Page(lambda: sales.render(bundle),title="Sales & activity",icon=PAGE_ICONS["Sales & Customer Activity"],url_path="sales"),
        st.Page(lambda: segments.render(bundle),title="RFM segments",icon=PAGE_ICONS["RFM Segmentation"],url_path="rfm"),
        st.Page(lambda: cohorts.render(bundle),title="Cohort retention",icon=PAGE_ICONS["Cohort Retention"],url_path="cohorts"),
    ],
    "Prediction intelligence": [
        st.Page(lambda: risk.render(bundle),title="Risk explorer",icon=PAGE_ICONS["Customer Risk Explorer"],url_path="risk"),
        st.Page(lambda: explanations.render(bundle),title="SHAP explanations",icon=PAGE_ICONS["SHAP Explanations"],url_path="explainability"),
        st.Page(lambda: diagnostics.render(bundle),title="Model diagnostics",icon=PAGE_ICONS["Model Diagnostics"],url_path="diagnostics"),
        st.Page(lambda: planner.render(bundle),title="Campaign planner",icon=PAGE_ICONS["Retention Campaign Planner"],url_path="campaigns"),
    ],
    "About": [st.Page(lambda: methods.render(bundle),title="Methodology",icon=PAGE_ICONS["Methodology"],url_path="methods")],
}
page = st.navigation(pages, position="sidebar")
page.run()
