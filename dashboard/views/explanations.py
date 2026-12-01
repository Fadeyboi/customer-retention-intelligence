from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.core.data import DashboardBundle
from dashboard.core.ui import heading


def render(bundle: DashboardBundle) -> None:
    heading("Explainable ML", "SHAP Explanations",
            "Global behavioural feature contributions and sampled local explanations of the raw Random Forest.")
    st.info("SHAP explains **uncalibrated forest probabilities**, not the sigmoid-calibrated probabilities. "
            "Feature attributions are associations in the model, not evidence of causal effects.")
    importance = bundle.table("shap_global").sort_values("mean_absolute_shap",ascending=True).copy()
    fig = px.bar(importance,x="mean_absolute_shap",y="feature",orientation="h",
                 color="mean_absolute_shap",color_continuous_scale=["#b5d9dc","#077e8a"],
                 labels={"mean_absolute_shap":"Mean absolute SHAP (raw probability units)","feature":""})
    fig.update_layout(height=440,margin=dict(t=10,b=0),coloraxis_showscale=False)
    st.plotly_chart(fig,use_container_width=True)
    with st.expander("Global SHAP values"):
        st.dataframe(importance.sort_values("mean_absolute_shap",ascending=False),hide_index=True,use_container_width=True)
    local = bundle.table("shap_local")
    if local.empty or bundle.mode == "demo":
        st.info("Local explanations are available when the full validated local analysis exports are loaded. "
                "They are intentionally not included in the public demo.")
        return
    st.markdown("### :material/account_tree: Sampled customer explanation")
    local["snapshot_date"] = local["snapshot_date"].astype(str)
    dates = sorted(local["snapshot_date"].unique().tolist())
    date = st.selectbox("Snapshot date",dates)
    records = local.loc[local["snapshot_date"].eq(date)]
    customers = records["customer_id"].astype(str).drop_duplicates().tolist()
    customer = st.selectbox("Sampled customer ID",customers)
    sample = records.loc[records["customer_id"].astype(str).eq(customer)].copy()
    raw = float(sample["raw_probability"].iloc[0])
    base = float(sample["base_raw_probability"].iloc[0])
    c1,c2 = st.columns(2)
    c1.metric("Raw forest score",f"{raw:.1%}")
    c2.metric("SHAP reference raw probability",f"{base:.1%}")
    sample = sample.sort_values("shap_value_raw_probability")
    fig2 = px.bar(sample,x="shap_value_raw_probability",y="feature",orientation="h",
                  color="shap_value_raw_probability",color_continuous_scale=["#1c7f9c","#f8f9fa","#d37b5e"],
                  color_continuous_midpoint=0,
                  labels={"shap_value_raw_probability":"Signed SHAP contribution to raw probability","feature":""})
    fig2.update_layout(height=330,margin=dict(t=10,b=0),coloraxis_showscale=False)
    st.plotly_chart(fig2,use_container_width=True)
    st.caption("Only selected influential feature contributions were exported; do not sum these plotted values "
               "and expect the full raw prediction. The model may have other unshown feature contributions.")
    st.dataframe(sample[["feature","feature_value","shap_value_raw_probability"]],hide_index=True,use_container_width=True)
