from __future__ import annotations

import plotly.express as px
import streamlit as st

from dashboard.core.data import DashboardBundle
from dashboard.core.logic import concentration
from dashboard.core.ui import heading, demo_warning


def render(bundle: DashboardBundle) -> None:
    heading("Customer understanding", "RFM Segmentation",
            "Recency, Frequency, Monetary value: transparent heuristic segments and spending concentration.")
    demo_warning(bundle.mode, detailed=True)
    segments = bundle.table("segments").copy()
    rfm = bundle.table("rfm")
    a,b,c = st.columns(3)
    a.metric("Observed customers", f"{int(segments['customers'].sum()):,}")
    champions = segments.loc[segments["segment"].eq("Champions")]
    b.metric("Champion share of customers",f"{float(champions['customer_share_pct'].iloc[0]):.1f}%" if len(champions) else "N/A")
    c.metric("Champion share of positive value",f"{float(champions['value_share_pct'].iloc[0]):.1f}%" if len(champions) else "N/A")
    st.markdown("### :material/donut_large: Customer share versus gross purchase value share")
    stacked = segments.melt(id_vars="segment",value_vars=["customer_share_pct","value_share_pct"],
                            var_name="Measure",value_name="Share (%)")
    stacked["Measure"] = stacked["Measure"].replace({
        "customer_share_pct": "Share of customers",
        "value_share_pct": "Share of gross purchase value",
    })
    fig = px.bar(stacked,x="segment",y="Share (%)",color="Measure",barmode="group",
                 color_discrete_map={
                     "Share of customers": "#168d92",
                     "Share of gross purchase value": "#43689b",
                 })
    fig.update_layout(height=370,margin=dict(t=10,b=5))
    st.plotly_chart(fig,use_container_width=True)
    st.caption(
        "Customer share = customers in the segment / all analysed customers × 100. "
        "Gross purchase value share = the segment's positive purchase value / "
        "total positive purchase value × 100. For example, Champions account "
        "for 23.30% of customers but approximately 68.88% of positive purchase value."
    )
    st.markdown("### :material/scatter_plot: Interactive customer distribution")
    choice = st.multiselect("Customer segments",sorted(rfm["segment"].dropna().unique().tolist()),
                            default=sorted(rfm["segment"].dropna().unique().tolist()))
    filtered = rfm.loc[rfm["segment"].isin(choice) & rfm["monetary_value"].gt(0)].copy()
    if filtered.empty:
        st.warning("No customers in selected segments.")
        return
    fig2 = px.scatter(filtered,x="recency_days",y="monetary_value",color="segment",
                      hover_data=["frequency"],log_y=True,opacity=.48,
                      labels={"recency_days":"Days since last purchase","monetary_value":"Gross positive value (£)"})
    fig2.update_layout(height=420,margin=dict(t=12,b=5))
    st.plotly_chart(fig2,use_container_width=True)
    if bundle.mode == "local":
        st.metric("Top 1% share of positive purchase value", f"{concentration(rfm):.1%}")
    else:
        st.caption("The scatter plot uses synthetic customer profiles. Aggregate shares above use corrected historical exports.")
    with st.expander("Segment definitions & details"):
        st.dataframe(segments,hide_index=True,use_container_width=True)
        st.markdown("Champions: R ≥ 4 and F ≥ 4. Loyal: R ≥ 3 and F ≥ 3 (excluding Champions). "
                    "At risk: R ≤ 2 and F ≥ 3. Recent/occasional: R ≥ 4 and F ≤ 2. Remaining customers: Other. "
                    "Scores are percentile ranks; segments are *heuristics*, not clustering labels.")
