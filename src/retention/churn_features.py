"""Historical customer features and 90-day inactivity labels.

All feature windows end strictly before snapshot_date. Outcomes are measured
in [snapshot_date, snapshot_date + 90 days).
"""
from __future__ import annotations

import pandas as pd
from sqlalchemy import text

LOOKBACK_DAYS = 180
ACTIVE_DAYS = 90
HORIZON_DAYS = 90
DATA_START = pd.Timestamp("2009-12-01 00:00:00")
DATA_END = pd.Timestamp("2011-12-09 12:50:00")

# Label windows do not overlap across the train/validation/test boundaries.
SPLIT_DATES = {
    "train": pd.date_range("2010-06-01", "2011-01-01", freq="MS"),
    "validation": pd.date_range("2011-04-01", "2011-05-01", freq="MS"),
    "test": pd.date_range("2011-08-01", "2011-09-01", freq="MS"),
}

FEATURE_COLUMNS = [
    "recency_days",
    "tenure_days",
    "frequency_30d",
    "frequency_90d",
    "frequency_180d",
    "spend_30d",
    "spend_90d",
    "spend_180d",
    "avg_order_value_180d",
    "max_order_value_180d",
    "active_months_180d",
]


def load_purchase_invoices(engine: object) -> pd.DataFrame:
    """Load a single event per customer+invoice from the cleaned DB.

    Matches the corrected Milestone 3 invoice grouping (no source_sheet).
    Use the Milestone 3 invoice-key audit to check for identifier reuse.
    """
    sql = text("""
        SELECT customer_id, invoice_no,
               MAX(invoice_date) AS invoice_date,
               SUM(purchase_value) AS invoice_value
        FROM customer_purchases
        WHERE customer_id IS NOT NULL
          AND invoice_date IS NOT NULL
          AND purchase_value > 0
          AND NOT is_duplicate
          AND NOT is_cancellation
        GROUP BY customer_id, invoice_no
        HAVING SUM(purchase_value) > 0
        ORDER BY customer_id, invoice_date
    """)
    with engine.connect() as connection:
        invoices = pd.read_sql_query(sql, connection)
    return validate_invoice_events(invoices)


def validate_invoice_events(df: pd.DataFrame) -> pd.DataFrame:
    """Type and integrity checks on pre-aggregated invoice events."""
    required = {"customer_id", "invoice_no", "invoice_date", "invoice_value"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing invoice columns: {sorted(missing)}")
    events = df[list(sorted(required))].copy()
    events["invoice_date"] = pd.to_datetime(events["invoice_date"], errors="raise")
    events["invoice_value"] = pd.to_numeric(events["invoice_value"], errors="raise").astype(float)
    if events[list(required)].isna().any().any():
        raise ValueError("Null customer, invoice, date, or value in invoice events")
    if not (events["invoice_value"] > 0).all():
        raise ValueError("Invoice values must be strictly positive")
    if events.duplicated(["customer_id", "invoice_no"]).any():
        raise ValueError("More than one event for a customer+invoice key")
    return events.sort_values(["invoice_date", "customer_id", "invoice_no"]).reset_index(drop=True)


def build_one_snapshot(
    invoices: pd.DataFrame,
    snapshot_date: str | pd.Timestamp,
    *,
    data_start: pd.Timestamp = DATA_START,
    data_end: pd.Timestamp = DATA_END,
    lookback_days: int = LOOKBACK_DAYS,
    active_days: int = ACTIVE_DAYS,
    horizon_days: int = HORIZON_DAYS,
) -> pd.DataFrame:
    """One row per previously active customer at the prediction date.

    The source must contain ONE record per invoice, not transaction lines.
    No future purchase data contributes to any feature or eligibility rule.
    """
    date = pd.Timestamp(snapshot_date)
    if date != date.normalize() or date.day != 1:
        raise ValueError("Snapshot must be the first day of a month at midnight")
    if min(lookback_days, active_days, horizon_days) <= 0 or active_days > lookback_days:
        raise ValueError("Require 0 < active_days <= lookback_days and horizon_days > 0")
    if date - pd.Timedelta(days=lookback_days) < pd.Timestamp(data_start):
        raise ValueError("Incomplete historical observation window")
    end = date + pd.Timedelta(days=horizon_days)
    if end > pd.Timestamp(data_end):
        raise ValueError("Incomplete future outcome window")

    # The caller validates this once for performance; this function uses only
    # columns available in the original invoice events.
    historic = invoices.loc[invoices["invoice_date"] < date]
    last_180 = historic.loc[
        historic["invoice_date"] >= date - pd.Timedelta(days=lookback_days)
    ].copy()
    last_90 = last_180.loc[
        last_180["invoice_date"] >= date - pd.Timedelta(days=active_days)
    ]
    eligible = last_90["customer_id"].drop_duplicates()
    if eligible.empty:
        return pd.DataFrame(columns=["customer_id", "snapshot_date", *FEATURE_COLUMNS, "churn_90d"])

    recent = last_180.loc[last_180["customer_id"].isin(eligible)].copy()
    recent["purchase_month"] = recent["invoice_date"].dt.to_period("M")

    features = recent.groupby("customer_id").agg(
        last_purchase=("invoice_date", "max"),
        frequency_180d=("invoice_no", "size"),
        spend_180d=("invoice_value", "sum"),
        avg_order_value_180d=("invoice_value", "mean"),
        max_order_value_180d=("invoice_value", "max"),
        active_months_180d=("purchase_month", "nunique"),
    )

    for days in (30, 90):
        subset = recent.loc[recent["invoice_date"] >= date - pd.Timedelta(days=days)]
        counts = subset.groupby("customer_id")["invoice_no"].size()
        spend = subset.groupby("customer_id")["invoice_value"].sum()
        features[f"frequency_{days}d"] = counts.reindex(features.index, fill_value=0).astype(int)
        features[f"spend_{days}d"] = spend.reindex(features.index, fill_value=0.0).astype(float)

    first_seen = historic.loc[historic["customer_id"].isin(eligible)].groupby("customer_id")["invoice_date"].min()
    features["recency_days"] = (date - features["last_purchase"].dt.normalize()).dt.days
    features["tenure_days"] = (date - first_seen.dt.normalize()).dt.days.reindex(features.index)

    # Label is a future lookup only, never a feature.
    future_buyers = set(
        invoices.loc[
            (invoices["invoice_date"] >= date) & (invoices["invoice_date"] < end),
            "customer_id",
        ]
    )
    features["churn_90d"] = (~features.index.isin(future_buyers)).astype(int)
    features["snapshot_date"] = date
    features = features.reset_index()
    return features[["customer_id", "snapshot_date", *FEATURE_COLUMNS, "churn_90d"]].sort_values("customer_id").reset_index(drop=True)


def make_training_dataset(invoices: pd.DataFrame) -> pd.DataFrame:
    """Generate train, validation and test rows with fixed time periods."""
    events = validate_invoice_events(invoices)
    chunks = []
    for split, dates in SPLIT_DATES.items():
        for snapshot in dates:
            chunk = build_one_snapshot(events, snapshot)
            if chunk.empty:
                raise ValueError(f"No eligible customers at {snapshot.date()}")
            chunk["split"] = split
            chunks.append(chunk)
    result = pd.concat(chunks, ignore_index=True)
    if result.duplicated(["customer_id", "snapshot_date"]).any():
        raise ValueError("Duplicate customer/snapshot examples")
    if result[FEATURE_COLUMNS].isna().any().any():
        raise ValueError("Missing values in features")
    return result.sort_values(["snapshot_date", "customer_id"]).reset_index(drop=True)
