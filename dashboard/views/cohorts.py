from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from dashboard.core.data import DashboardBundle
from dashboard.core.logic import cohort_matrix, month_one_retention
from dashboard.core.ui import heading


def render(bundle: DashboardBundle) -> None:
    heading("Engagement analytics", "Cohort Retention",
            "Monthly repeat-purchase rates from each customer's first observed purchase month.")
    cohort = bundle.table("cohorts")
    years = sorted({s[:4] for s in cohort["cohort_month"].astype(str)})
    c1,c2,c3 = st.columns([1,1,2])
    selected_years = c1.multiselect("Acquisition cohort year",years,default=years)
    max_age = c2.slider("Months since first observed purchase",1,11,11)
    c3.metric("Weighted month-one repeat purchasing",f"{month_one_retention(cohort):.1%}")
    subset = cohort.loc[cohort["cohort_month"].astype(str).str[:4].isin(selected_years)]
    if subset.empty:
        st.warning("Select at least one year.")
        return
    matrix = cohort_matrix(subset,max_age)
    text = matrix.map(lambda x: "" if x != x else f"{x:.0f}%")
    fig = go.Figure(go.Heatmap(z=matrix.to_numpy(dtype=float),x=matrix.columns.tolist(),
                               y=matrix.index.tolist(),zmin=0,zmax=100,
                               colorscale=[[0,"#eff6fb"],[.45,"#7bbfc7"],[1,"#065c75"]],
                               text=text.to_numpy(),texttemplate="%{text}",
                               hovertemplate="Cohort %{y}<br>Month %{x}<br>Observed repeat %{z:.1f}%<extra></extra>",
                               colorbar=dict(title="Active %")))
    fig.update_layout(height=max(410,24*len(matrix)+120),xaxis_title="Months since first observed purchase",
                      yaxis_title="First observed purchase month",yaxis_autorange="reversed",margin=dict(t=20,b=25))
    st.plotly_chart(fig,use_container_width=True)
    st.caption("Blank cells are unobservable future months (right-censored), not zero retention. "
               "An observed zero indicates no activity in a fully observed month. Repeat purchasing can resume after an inactive month.")
    with st.expander("Show selected cohort data"):
        st.dataframe(subset,hide_index=True,use_container_width=True)
