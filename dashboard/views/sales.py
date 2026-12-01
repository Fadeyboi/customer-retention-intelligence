from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.core.data import DashboardBundle
from dashboard.core.ui import heading


def render(bundle: DashboardBundle) -> None:
    heading("Business analytics", "Sales & Customer Activity",
            "24 complete calendar months of customer purchase activity, with the overlapping source rows corrected.")
    data = bundle.table("monthly").copy()
    data["date"] = data["month"].astype(str) + "-01"
    start, end = st.select_slider("Explore date window", options=data["month"].tolist(),
                                  value=(data["month"].iloc[0], data["month"].iloc[-1]))
    sub = data.loc[data["month"].between(start,end)].copy()
    a,b,c = st.columns(3)
    a.metric("Gross purchase value", f"£{sub['gross_purchase_value'].sum():,.0f}")
    b.metric("Invoice events", f"{sub['invoices'].sum():,.0f}")
    c.metric("Monthly active customers · mean", f"{sub['active_customers'].mean():,.0f}")
    st.markdown("### :material/trending_up: Value over time")
    fig = px.bar(sub, x="month", y="gross_purchase_value", color="active_customers",
                 color_continuous_scale=["#cbe7ea", "#128b91", "#064b69"],
                 labels={"gross_purchase_value":"Gross value (£)","active_customers":"Active customers","month":"Month"})
    fig.update_layout(height=380, xaxis_tickangle=-45, margin=dict(t=10,b=10))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("### :material/bar_chart: Purchasing events compared with customer activity")
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=sub["month"], y=sub["invoices"], name="Invoice events",mode="lines+markers",line_color="#107c89"))
    fig2.add_trace(go.Scatter(x=sub["month"], y=sub["active_customers"],name="Active customers",mode="lines+markers",line_color="#dc8c59"))
    fig2.update_layout(height=330,xaxis_tickangle=-45,yaxis_title="Count",margin=dict(t=10,b=10))
    st.plotly_chart(fig2, use_container_width=True)
    with st.expander("View and download monthly aggregates"):
        st.dataframe(sub[["month","invoices","active_customers","gross_purchase_value"]],hide_index=True,use_container_width=True)
        st.download_button("Download filtered monthly CSV",sub.drop(columns=["date"]).to_csv(index=False),"monthly_activity_filtered.csv",mime="text/csv")
    st.caption("December 2011 is excluded because that source month is incomplete. These are positive purchase totals, not net revenue or causal campaign effects.")
