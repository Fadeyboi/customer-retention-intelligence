from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from dashboard.core.data import DashboardBundle
from dashboard.core.ui import heading, historical_note


def render(bundle: DashboardBundle) -> None:
    heading("Trust & validation", "Model Diagnostics",
            "Compare uncalibrated and sigmoid-calibrated predictions on the already-examined historical test periods.")
    historical_note()
    summary = bundle.summary
    raw, cal = summary["test_raw"],summary["test_calibrated_exploratory"]
    x1,x2,x3,x4 = st.columns(4)
    x1.metric("Brier · raw",f"{raw['brier_score']:.4f}")
    x2.metric("Brier · calibrated",f"{cal['brier_score']:.4f}",delta=f"{cal['brier_score']-raw['brier_score']:+.4f}",delta_color="inverse")
    x3.metric("ROC-AUC",f"{cal['roc_auc']:.4f}")
    x4.metric("Average Precision",f"{cal['average_precision']:.4f}")
    a,b = st.columns([1.6,1])
    with a:
        st.markdown("### :material/query_stats: Reliability comparison")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0,1],y=[0,1],mode="lines",name="Perfect calibration",line=dict(color="#8492a2",dash="dash")))
        for key,label,color in [("reliability_raw","Raw train-only forest","#bc8f52"),
                                ("reliability_calibrated","Validation sigmoid calibrated","#087d85")]:
            df=bundle.table(key)
            fig.add_trace(go.Scatter(x=df["mean_predicted_risk"],y=df["observed_rate"],mode="lines+markers",name=label,
                                     line=dict(color=color,width=2)))
        fig.update_layout(height=420,xaxis=dict(title="Predicted inactivity",range=[0,1],tickformat=".0%"),
                          yaxis=dict(title="Observed inactivity",range=[0,1],tickformat=".0%"),
                          legend=dict(orientation="h",y=-.23),margin=dict(t=15,b=75))
        st.plotly_chart(fig,use_container_width=True)
    with b:
        st.markdown("### :material/balance: Calibration-in-the-large")
        st.metric("Observed rate",f"{cal['observed_rate']:.2%}")
        st.metric("Raw mean risk",f"{raw['mean_predicted_risk']:.2%}")
        st.metric("Calibrated mean risk",f"{cal['mean_predicted_risk']:.2%}")
        st.warning(f"The calibrated model still overpredicts inactivity by {cal['calibration_gap_pp']:+.2f} percentage points.")
    st.markdown("### :material/analytics: Exploratory bootstrap intervals by customer")
    ci=bundle.table("bootstrap").copy()
    st.dataframe(ci,hide_index=True,use_container_width=True)
    with st.expander("Model provenance and selection caveats"):
        st.markdown("- **Base model:** selected Random Forest specification refitted to training snapshots only.\n"
                    "- **Calibration:** sigmoid-on-logit mapping fitted to April–May 2011 validation labels.\n"
                    "- **Test:** August–September 2011 outcomes had already been examined prior to this calibration audit. These are exploratory follow-up diagnostics, not a new untouched test.\n"
                    "- **Selection bias:** that validation period was previously used for selecting the Random Forest.\n"
                    "- **Original model:** the initial train-plus-validation refit is not the same fitted estimator; do not attribute all differences solely to calibration.\n"
                    "- **Inference:** customer-cluster bootstrap addresses repeated snapshots only partially; no independent production validation exists.")
        if not bundle.table("leaderboard").empty:
            st.markdown("**Original validation leaderboard**")
            st.dataframe(bundle.table("leaderboard"),hide_index=True,use_container_width=True)
