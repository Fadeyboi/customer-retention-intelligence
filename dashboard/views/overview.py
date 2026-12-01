from __future__ import annotations

import plotly.express as px
import streamlit as st

from dashboard.core.data import DashboardBundle
from dashboard.core.logic import monthly_metrics, month_one_retention
from dashboard.core.ui import heading, demo_warning, historical_note


def render(bundle: DashboardBundle) -> None:
    heading("Retail performance overview", "Retail Customer Intelligence",
            "Explore historical purchasing behaviour and the evidence behind customer inactivity predictions.")
    st.markdown('''<div class="hero"><div style="opacity:.82;font-size:.75rem;letter-spacing:.11em">RETAIL ANALYTICS & PREDICTIVE RISK</div>
    <h2>Understand customer behaviour. Identify retention risk.</h2>
    <p>Retail purchase trends · customer segmentation · predictive risk · transparent evaluation</p></div>''', unsafe_allow_html=True)
    demo_warning(bundle.mode)
    monthly, rfm, cohorts = bundle.table("monthly"), bundle.table("rfm"), bundle.table("cohorts")
    metrics = monthly_metrics(monthly)
    col = st.columns(4)
    col[0].metric("Gross positive value", f"£{metrics['total_gross']/1e6:.2f}M")
    col[1].metric("Observed customers", f"{int(bundle.table('segments')['customers'].sum()):,}")
    col[2].metric("Invoice events", f"{metrics['invoices']:,}")
    col[3].metric("Weighted month-one repeat", f"{month_one_retention(cohorts):.1%}")
    st.caption("Sales, customer and cohort figures use the Dec 2009–Nov 2011 descriptive cutoff. Gross purchases exclude returns; not net revenue.")
    c1, c2 = st.columns([1.45, 1])
    with c1:
        st.markdown("### :material/show_chart: Monthly gross purchase value")
        chart = monthly.copy()
        chart["month"] = chart["month"].astype(str)
        fig = px.area(chart, x="month", y="gross_purchase_value", markers=True,
                      labels={"gross_purchase_value":"Gross positive value (£)","month":"Month"})
        fig.update_traces(line_color="#087d83", fillcolor="rgba(8,125,131,.16)")
        fig.update_layout(xaxis_tickangle=-45, margin=dict(t=20,b=25), height=340)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.markdown("### :material/donut_large: RFM customer mix")
        segments = bundle.table("segments")
        fig = px.pie(segments, values="customers", names="segment", hole=.65,
                     color_discrete_sequence=["#106e87", "#18a19b", "#8399c8", "#d6a36c", "#8b8f9d"])
        fig.update_traces(textposition="outside", textinfo="percent")
        fig.update_layout(showlegend=True, legend=dict(orientation="h",y=-.12), margin=dict(t=0,b=55),height=340)
        st.plotly_chart(fig, use_container_width=True)
    rate = bundle.summary["test_calibrated_exploratory"]
    st.markdown("### :material/psychology: Predictive model · exploratory historical test")
    x1,x2,x3,x4 = st.columns(4)
    x1.metric("ROC-AUC", f"{rate['roc_auc']:.3f}")
    x2.metric("Average precision", f"{rate['average_precision']:.3f}")
    x3.metric("Calibrated Brier", f"{rate['brier_score']:.3f}")
    x4.metric("Mean overprediction", f"+{rate['calibration_gap_pp']:.2f} pp")
    historical_note()
