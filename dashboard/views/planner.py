from __future__ import annotations

import plotly.express as px
import streamlit as st

from dashboard.core.data import DashboardBundle
from dashboard.core.logic import campaign_scenario, scenario_curve, scenario_break_even_rate
from dashboard.core.ui import heading, scenario_note, demo_warning


def render(bundle: DashboardBundle) -> None:
    heading("Business decision support", "Retention Campaign Planner",
            "Interactively explore the assumptions under which a targeted campaign might be worthwhile.")
    scenario_note()
    demo_warning(bundle.mode)
    risk = bundle.table("risk")
    dates=sorted(risk["snapshot_date"].astype(str).unique().tolist())
    c1,c2 = st.columns(2)
    date=c1.selectbox("Independent monthly campaign",dates)
    target_fraction=c2.slider("Contact top % by predicted risk",5,30,10,step=5)/100
    a,b,c=st.columns(3)
    prevention=a.slider("Assumed prevention among would-be inactive (%)",0,30,10,step=1)/100
    cost=b.number_input("Cost per contact (£)",min_value=0.,max_value=100.,value=1.5,step=.5)
    margin=c.slider("Assumed gross margin (%)",0,100,30,step=5)/100
    cap=float(bundle.summary["scenario_value_cap_95th_train_aov_gbp"])
    _,out=campaign_scenario(risk,date,target_fraction=target_fraction,prevention_rate=prevention,
                            contact_cost=cost,gross_margin=margin,value_cap=cap)
    k1,k2,k3,k4=st.columns(4)
    k1.metric("Contacts",f"{out['contacts']:,}")
    k2.metric("Expected prevented (assumed)",f"{out['expected_prevented']:.1f}")
    k3.metric("Assumed campaign costs",f"£{out['contact_cost']:,.0f}")
    k4.metric("Hypothetical net contribution",f"£{out['net_value']:,.0f}")
    br=scenario_break_even_rate(risk,date,target_fraction=target_fraction,contact_cost=cost,
                                gross_margin=margin,value_cap=cap)
    st.caption("Break-even assumed prevention fraction: " +
               (f"{br:.1%}" if br <= 1 else "not achievable under current value/margin assumptions") +
               f". Order-value proxy capped at £{cap:,.2f} (95th percentile of training AOV).")
    curve=scenario_curve(risk,date,target_fraction=target_fraction,contact_cost=cost,gross_margin=margin,value_cap=cap)
    st.markdown("### :material/tune: Sensitivity to hypothetical prevention effect")
    fig=px.line(curve,x="prevention_rate_pct",y="net_value",markers=True,
                labels={"prevention_rate_pct":"Assumed prevention (%)","net_value":"Illustrative net contribution (£)"})
    fig.update_traces(line_color="#0e8290")
    fig.add_hline(y=0,line_dash="dash",line_color="#bf6d5d")
    fig.update_layout(height=350,margin=dict(t=15,b=15))
    st.plotly_chart(fig,use_container_width=True)
    st.markdown("### :material/table_chart: Historical scenario sensitivity table")
    historic=bundle.table("campaign")
    display=historic.loc[historic["snapshot_date"].astype(str).eq(date)]
    st.dataframe(display,hide_index=True,use_container_width=True)
    if bundle.mode=="demo":
        st.caption("**Important:** Interactive values above use synthetic individual rows; original sensitivity table uses real historical aggregates. Do not compare totals directly.")
    st.markdown("**Interpretation:** no interventions were observed in the dataset. At a 0% prevention assumption the outcome must equal negative contact costs. "
                "A causal experiment would be necessary to estimate real impact; monthly campaigns overlap in customers and should not be summed.")
