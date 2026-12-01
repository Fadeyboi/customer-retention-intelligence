"""Pure calculations used by dashboard pages. No Streamlit imports here."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd


def month_one_retention(cohorts: pd.DataFrame) -> float:
    m1 = cohorts.loc[cohorts["cohort_age_months"] == 1]
    if m1.empty:
        return float("nan")
    return float(m1["active_customers"].sum() / m1["cohort_size"].sum())


def cohort_matrix(cohorts: pd.DataFrame, max_age: int = 11) -> pd.DataFrame:
    if max_age < 0:
        raise ValueError("max_age must be nonnegative")
    chart = cohorts.loc[cohorts["cohort_age_months"] <= max_age].pivot(
        index="cohort_month", columns="cohort_age_months", values="retention_rate_pct"
    )
    return chart.reindex(columns=range(max_age + 1))


def monthly_metrics(monthly: pd.DataFrame) -> dict:
    return {
        "total_gross": float(monthly["gross_purchase_value"].sum()),
        "invoices": int(monthly["invoices"].sum()),
        "months": int(len(monthly)),
    }


def concentration(rfm: pd.DataFrame, percentage: float = 1.0) -> float:
    if not 0 < percentage <= 100:
        raise ValueError("percentage outside (0,100]")
    value = rfm["monetary_value"].clip(lower=0).sort_values(ascending=False)
    if len(value) == 0 or value.sum() <= 0:
        return float("nan")
    n = max(1, math.ceil(len(value) * percentage / 100))
    return float(value.iloc[:n].sum() / value.sum())


def filter_risks(risk: pd.DataFrame, snapshot: str, selected_deciles: list[int], min_probability: float = 0) -> pd.DataFrame:
    data = risk.loc[(risk["snapshot_date"].astype(str) == str(snapshot)) &
                    risk["risk_decile"].isin(selected_deciles) &
                    (risk["risk_probability"] >= min_probability)].copy()
    return data.sort_values("risk_probability", ascending=False)


def risk_decile_aggregate(data: pd.DataFrame) -> pd.DataFrame:
    return (data.groupby("risk_decile", as_index=False)
            .agg(n=("customer_id", "size"), observed=("churn_90d", "mean"),
                 predicted=("risk_probability", "mean")))


def campaign_scenario(risk: pd.DataFrame, snapshot: str, *, target_fraction: float,
                      prevention_rate: float, contact_cost: float, gross_margin: float,
                      value_cap: float) -> tuple[pd.DataFrame, dict]:
    """Historical what-if arithmetic, NOT observed incremental treatment effect.

    Scenario gain = sum(p_inactivity * assumed prevention * min(AOV,cap) * margin)
                    - contacts * contact_cost.
    Repeated customer IDs in different snapshots must not be added as one campaign.
    """
    if not (0 < target_fraction <= 1 and 0 <= prevention_rate <= 1
            and 0 <= gross_margin <= 1 and contact_cost >= 0 and value_cap > 0):
        raise ValueError("Invalid campaign parameters")
    current = risk.loc[risk["snapshot_date"].astype(str) == str(snapshot)].copy()
    if current.empty:
        raise ValueError("No customer-snapshot rows for selected month")
    if current.duplicated("customer_id").any():
        raise ValueError("Duplicate customers within monthly campaign")
    n = math.ceil(len(current) * target_fraction)
    selected = current.nlargest(n, "risk_probability").copy()
    aov = pd.to_numeric(selected["avg_order_value_180d"], errors="coerce").fillna(0).clip(lower=0, upper=value_cap)
    selected["expected_prevented"] = selected["risk_probability"] * prevention_rate
    selected["assumed_gross_benefit"] = selected["expected_prevented"] * aov * gross_margin
    selected["assumed_net_contribution"] = selected["assumed_gross_benefit"] - contact_cost
    gross = float(selected["assumed_gross_benefit"].sum())
    cost = float(len(selected) * contact_cost)
    return selected, {
        "contacts": len(selected),
        "eligible": len(current),
        "mean_target_risk": float(selected["risk_probability"].mean()),
        "expected_prevented": float(selected["expected_prevented"].sum()),
        "gross_benefit": gross,
        "contact_cost": cost,
        "net_value": gross - cost,
    }


def scenario_curve(risk: pd.DataFrame, snapshot: str, *, target_fraction: float,
                   contact_cost: float, gross_margin: float, value_cap: float,
                   prevention_rates: list[float] | None = None) -> pd.DataFrame:
    rates = prevention_rates or [0, .025, .05, .075, .10, .15, .20, .25, .30]
    rows = []
    for rate in rates:
        _, metrics = campaign_scenario(risk, snapshot, target_fraction=target_fraction,
                                        prevention_rate=rate, contact_cost=contact_cost,
                                        gross_margin=gross_margin, value_cap=value_cap)
        rows.append({"prevention_rate_pct": rate * 100, **metrics})
    return pd.DataFrame(rows)


def scenario_break_even_rate(risk: pd.DataFrame, snapshot: str, *, target_fraction: float,
                             contact_cost: float, gross_margin: float, value_cap: float) -> float:
    """Required hypothetical prevention fraction for zero net scenario value."""
    _, full = campaign_scenario(risk, snapshot, target_fraction=target_fraction,
                                prevention_rate=1.0, contact_cost=contact_cost,
                                gross_margin=gross_margin, value_cap=value_cap)
    return full["contact_cost"] / full["gross_benefit"] if full["gross_benefit"] > 0 else float("inf")
