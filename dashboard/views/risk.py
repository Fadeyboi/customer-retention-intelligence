from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.core.data import DashboardBundle
from dashboard.core.logic import filter_risks
from dashboard.core.ui import heading, demo_warning, historical_note


def render(bundle: DashboardBundle) -> None:
    heading("Prediction explorer", "Customer Risk Explorer",
            "Inspect historical, out-of-time scores at customer-snapshot level, with filters that never alter model fitting.")
    demo_warning(bundle.mode, detailed=True)
    historical_note()
    st.info(
        "**What is a customer snapshot?** One customer observed at one historical "
        "prediction date. Features use purchases before that date; the 90-day "
        "inactivity outcome is observed afterward. For example, customer 123 "
        "on 1 August and 1 September generates **two snapshots, not two customers**. "
        "Multiple snapshots of the same person are not independent observations.",
        icon=":material/info:",
    )
    risk = bundle.table("risk")
    dates = sorted(risk["snapshot_date"].astype(str).unique().tolist())
    c1,c2,c3 = st.columns([1,1.5,1])
    selected_date = c1.selectbox("Historical prediction date",dates,index=len(dates)-1)
    deciles = c2.multiselect("Risk deciles (1 = highest)",list(range(1,11)),default=list(range(1,11)))
    min_probability = c3.slider("Minimum risk probability",0,100,0,step=5)/100
    viewed = filter_risks(risk,selected_date,deciles,min_probability)
    if viewed.empty:
        st.warning("No records match those filters.")
        return
    k1,k2,k3,k4 = st.columns(4)
    k1.metric("Customer snapshots (rows)",f"{len(viewed):,}")
    k2.metric("Average predicted inactivity",f"{viewed['risk_probability'].mean():.1%}")
    k3.metric("Observed 90-day inactivity",f"{viewed['churn_90d'].mean():.1%}")
    k4.metric("Mean overprediction",f"{100*(viewed['risk_probability'].mean()-viewed['churn_90d'].mean()):+.1f} pp")
    st.markdown("### :material/bar_chart: Individual risk profile distribution")
    fig = px.histogram(viewed,x="risk_probability",nbins=22,color="risk_band" if "risk_band" in viewed else None,
                       labels={"risk_probability":"Predicted inactivity probability","count":"Customer snapshots"},
                       color_discrete_sequence=["#0a8192","#517ca8","#b0c6d2"])
    fig.update_layout(height=330,margin=dict(t=10,b=10),xaxis_tickformat=".0%",yaxis_title="Customer snapshots")
    st.plotly_chart(fig,use_container_width=True)
    st.markdown("### :material/leaderboard: Risk rankings across deciles")
    decile = bundle.table("risk_deciles")
    decile = decile.loc[decile["snapshot_date"].astype(str).eq(selected_date)]
    if not decile.empty:
        table = decile.melt(id_vars="risk_decile",value_vars=["actual_inactivity_rate","mean_predicted_risk"],
                            value_name="rate",var_name="measure")
        table["measure"] = table["measure"].replace({"actual_inactivity_rate":"Observed inactivity",
                                                        "mean_predicted_risk":"Mean predicted risk"})
        fig2 = px.bar(table,x="risk_decile",y="rate",color="measure",barmode="group",
                      color_discrete_map={"Observed inactivity":"#108990","Mean predicted risk":"#c68b57"})
        fig2.update_layout(height=330,yaxis_tickformat=".0%",xaxis=dict(dtick=1),margin=dict(t=10,b=5))
        st.plotly_chart(fig2,use_container_width=True)
    if bundle.mode == "demo":
        st.info("The records in the table below are **synthetic**; they do not reproduce the historical test metrics shown above.")
    display = viewed[["customer_id","snapshot_date","risk_decile","risk_probability","raw_probability",
                       "churn_90d","avg_order_value_180d"]].copy()
    display["risk_probability"] = display["risk_probability"].round(4)
    display["raw_probability"] = display["raw_probability"].round(4)
    st.caption("Each row represents one customer at the selected historical prediction date. "
               "`churn_90d` is a retrospectively observed outcome, not information available "
               "when the risk score was made.")
    st.dataframe(display,hide_index=True,use_container_width=True,height=340)
    if bundle.mode == "local":
        st.warning("Export contains pseudonymous customer-level historical predictions. Keep it out of public repositories.")
        st.download_button("Download filtered local risk records",display.to_csv(index=False),
                           file_name="filtered_historical_risk.csv",mime="text/csv")
