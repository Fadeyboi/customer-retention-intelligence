"""Unit and integration tests for Milestone 6 read-only dashboard."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dashboard.core.data import DEMO, load_bundle, select_mode, validate_tables
from dashboard.core.logic import (
    campaign_scenario, cohort_matrix, concentration, filter_risks,
    month_one_retention, monthly_metrics, risk_decile_aggregate,
    scenario_break_even_rate, scenario_curve,
)


@pytest.fixture(scope="module")
def demo():
    return load_bundle(mode="demo")


def test_public_demo_loads_and_keeps_real_local_customer_rows_out(demo):
    assert demo.mode == "demo"
    assert len(demo.table("monthly")) == 24
    assert len(demo.table("cohorts")) == 222
    assert demo.table("risk")["customer_id"].astype(str).str.startswith("DEMO-").all()
    assert demo.table("rfm")["customer_id"].astype(str).str.startswith("DEMO-").all()
    assert demo.table("shap_local").empty


def test_historical_aggregates_reconcile(demo):
    monthly = demo.table("monthly")
    segments = demo.table("segments")
    totals = monthly_metrics(monthly)
    assert totals["invoices"] == 36191
    assert totals["total_gross"] == pytest.approx(16_857_595.81, abs=.02)
    assert int(segments["customers"].sum()) == 5850
    assert float(segments["gross_purchase_value"].sum()) == pytest.approx(totals["total_gross"],abs=.02)


def test_right_censored_cohorts_are_nan_not_zero(demo):
    cohort = demo.table("cohorts")
    mat = cohort_matrix(cohort)
    assert mat.loc["2011-11",0] == pytest.approx(100)
    assert math.isnan(mat.loc["2011-11",1])
    assert month_one_retention(cohort) > 0


def test_snapshot_risks_filter_correctly(demo):
    risk = demo.table("risk")
    sample = filter_risks(risk,"2011-08-01",[1],.2)
    assert len(sample) > 0
    assert sample["risk_decile"].eq(1).all()
    assert sample["snapshot_date"].eq("2011-08-01").all()
    assert sample["risk_probability"].ge(.2).all()
    assert sample["risk_probability"].is_monotonic_decreasing


def test_risk_scoring_does_not_repeat_customer_in_month(demo):
    risks = demo.table("risk")
    assert not risks.duplicated(["customer_id", "snapshot_date"]).any()
    deciles = risk_decile_aggregate(risks.loc[risks["snapshot_date"].eq("2011-08-01")])
    assert int(deciles["n"].sum()) == 160


def test_campaign_zero_effect_equals_negative_contact_cost(demo):
    risk=demo.table("risk")
    rows, res=campaign_scenario(risk,"2011-08-01",target_fraction=.1,
                                prevention_rate=0,contact_cost=1.5,gross_margin=.3,value_cap=993.835)
    assert res["contacts"] == 16
    assert res["net_value"] == pytest.approx(-16*1.5)
    assert res["expected_prevented"] == 0


def test_campaign_arithmetic_and_assumption_increases(demo):
    risk=demo.table("risk")
    _,a=campaign_scenario(risk,"2011-08-01",target_fraction=.1,
                          prevention_rate=.1,contact_cost=1.5,gross_margin=.3,value_cap=993.835)
    _,b=campaign_scenario(risk,"2011-08-01",target_fraction=.1,
                          prevention_rate=.2,contact_cost=1.5,gross_margin=.3,value_cap=993.835)
    assert a["net_value"] == pytest.approx(a["gross_benefit"]-a["contact_cost"])
    assert b["net_value"] > a["net_value"]
    assert a["mean_target_risk"] > 0
    curve=scenario_curve(risk,"2011-08-01",target_fraction=.1,contact_cost=1.5,gross_margin=.3,value_cap=993.835)
    assert curve.iloc[0]["net_value"] == pytest.approx(-a["contact_cost"])
    assert curve["net_value"].is_monotonic_increasing
    break_even=scenario_break_even_rate(risk,"2011-08-01",target_fraction=.1,
                                         contact_cost=1.5,gross_margin=.3,value_cap=993.835)
    assert break_even > 0


@pytest.mark.parametrize("params",[
    dict(target_fraction=0,prevention_rate=.1,contact_cost=1,gross_margin=.3,value_cap=10),
    dict(target_fraction=.1,prevention_rate=1.2,contact_cost=1,gross_margin=.3,value_cap=10),
    dict(target_fraction=.1,prevention_rate=.1,contact_cost=-1,gross_margin=.3,value_cap=10),
    dict(target_fraction=.1,prevention_rate=.1,contact_cost=1,gross_margin=.3,value_cap=0),
])
def test_campaign_rejects_invalid_inputs(demo,params):
    with pytest.raises(ValueError):
        campaign_scenario(demo.table("risk"),"2011-08-01",**params)


def test_concentration_and_score_range():
    sample=pd.DataFrame({"monetary_value":[1,1,1,97]})
    assert concentration(sample,percentage=25) == pytest.approx(.97)
    with pytest.raises(ValueError):
        concentration(sample, percentage=101)


def test_mode_requires_complete_local_inputs(tmp_path):
    assert select_mode(tmp_path, "auto") == "demo"
    with pytest.raises(FileNotFoundError, match="Required dashboard exports missing"):
        load_bundle(project_root=tmp_path,mode="local")


def test_schema_validator_rejects_corrupt_probabilities(demo):
    tables = {name:frame.copy() for name,frame in demo.tables.items()}
    tables["risk"].loc[0,"risk_probability"]=1.1
    with pytest.raises(ValueError,match="Invalid probabilities"):
        validate_tables(tables,demo.summary,"demo")


def test_future_outcomes_not_used_to_rank_customers(demo):
    risk=demo.table("risk")
    sub=risk.loc[risk["snapshot_date"].eq("2011-08-01")].copy()
    before=filter_risks(sub,"2011-08-01",[1,2,3])["customer_id"].tolist()
    sub["churn_90d"]=1-sub["churn_90d"]
    after=filter_risks(sub,"2011-08-01",[1,2,3])["customer_id"].tolist()
    assert before==after
