
import numpy as np
import pandas as pd
from sqlalchemy import text


SNAPSHOT_DATE = pd.Timestamp("2011-12-01")


def load_invoices(engine, snapshot_date=SNAPSHOT_DATE):
    """Load one row per customer invoice before the snapshot."""

    query = text("""

        SELECT
            customer_id,
            invoice_no,
            MAX(invoice_date) AS invoice_date,
            SUM(purchase_value) AS invoice_value
        FROM customer_purchases
        WHERE invoice_date < :snapshot_date
          AND purchase_value > 0
        GROUP BY
            customer_id,
            invoice_no
        HAVING SUM(purchase_value) > 0
        ORDER BY
            customer_id,
            invoice_date

    """)

    with engine.connect() as connection:
        invoices = pd.read_sql_query(
            query,
            connection,
            params={
                "snapshot_date": pd.Timestamp(
                    snapshot_date
                ).to_pydatetime()
            },
        )

    if invoices.empty:
        raise ValueError(
            "No positive-value invoices found before snapshot."
        )

    invoices["invoice_date"] = pd.to_datetime(
        invoices["invoice_date"]
    )

    invoices["invoice_value"] = pd.to_numeric(
        invoices["invoice_value"],
        errors="raise",
    )

    return invoices


def _as_of(invoices, snapshot_date):
    """Return only eligible invoices before a snapshot."""

    snapshot = pd.Timestamp(snapshot_date)

    result = invoices.loc[
        invoices["invoice_date"] < snapshot
    ].copy()

    if result.empty:
        raise ValueError("No invoices before snapshot.")

    if (
        result["customer_id"].isna().any()
        or (result["invoice_value"] <= 0).any()
    ):
        raise ValueError(
            "Expected identified customers "
            "and positive invoice values."
        )

    return result


def build_monthly_sales(
    invoices,
    snapshot_date=SNAPSHOT_DATE,
):
    """Summarise monthly customer activity and gross value."""

    data = _as_of(invoices, snapshot_date)

    data["month"] = (
        data["invoice_date"].dt.to_period("M")
    )

    monthly = (
        data.groupby("month")
        .agg(
            invoices=("invoice_no", "size"),
            active_customers=("customer_id", "nunique"),
            gross_purchase_value=(
                "invoice_value", "sum"
            ),
        )
        .reset_index()
    )

    monthly["month"] = monthly["month"].astype(str)

    return monthly


def build_rfm(
    invoices,
    snapshot_date=SNAPSHOT_DATE,
):
    """Compute customer RFM metrics and assign segments."""

    data = _as_of(invoices, snapshot_date)
    snapshot = pd.Timestamp(snapshot_date).normalize()

    rfm = (
        data.groupby("customer_id")
        .agg(
            last_purchase=("invoice_date", "max"),
            frequency=("invoice_no", "size"),
            monetary_value=("invoice_value", "sum"),
        )
        .reset_index()
    )

    rfm["recency_days"] = (
        snapshot - rfm["last_purchase"].dt.normalize()
    ).dt.days

    # Low recency means more recent activity.
    # Percentile ranks keep tied values together.
    rfm["r_score"] = 6 - np.ceil(
        5 * rfm["recency_days"].rank(
            method="average", pct=True
        )
    ).astype(int).clip(1, 5)

    # Higher frequency and monetary value are better.
    for metric, score in [
        ("frequency", "f_score"),
        ("monetary_value", "m_score"),
    ]:
        rfm[score] = np.ceil(
            5 * rfm[metric].rank(
                method="average", pct=True
            )
        ).astype(int).clip(1, 5)

    conditions = [
        (
            (rfm["r_score"] >= 4)
            & (rfm["f_score"] >= 4)
        ),
        (
            (rfm["r_score"] >= 3)
            & (rfm["f_score"] >= 3)
        ),
        (
            (rfm["r_score"] <= 2)
            & (rfm["f_score"] >= 3)
        ),
        (
            (rfm["r_score"] >= 4)
            & (rfm["f_score"] <= 2)
        ),
    ]

    labels = [
        "Champions",
        "Loyal",
        "At risk",
        "Recent/occasional",
    ]

    rfm["segment"] = np.select(
        conditions,
        labels,
        default="Other",
    )

    return rfm


def summarise_segments(rfm):
    """Calculate business metrics for each RFM segment."""

    summary = (
        rfm.groupby("segment")
        .agg(
            customers=("customer_id", "size"),
            gross_purchase_value=(
                "monetary_value", "sum"
            ),
            median_recency_days=(
                "recency_days", "median"
            ),
            median_frequency=(
                "frequency", "median"
            ),
        )
        .reset_index()
        .sort_values("customers", ascending=False)
    )

    summary["customer_share_pct"] = (
        100 * summary["customers"] / len(rfm)
    )

    summary["value_share_pct"] = (
        100
        * summary["gross_purchase_value"]
        / rfm["monetary_value"].sum()
    )

    return summary


def build_cohort_retention(
    invoices,
    snapshot_date=SNAPSHOT_DATE,
    max_age_months=11,
):
    """Calculate monthly repeat-purchase cohort retention."""

    snapshot = pd.Timestamp(snapshot_date)

    if (
        snapshot.day != 1
        or snapshot != snapshot.normalize()
    ):
        raise ValueError(
            "Cohorts require a first-of-month "
            "snapshot at midnight."
        )

    if max_age_months < 0:
        raise ValueError(
            "max_age_months must not be negative."
        )

    data = _as_of(invoices, snapshot)

    activity = data[
        ["customer_id", "invoice_date"]
    ].copy()

    activity["activity_month"] = (
        activity["invoice_date"].dt.to_period("M")
    )

    # Count each customer only once per calendar month.
    activity = activity[
        ["customer_id", "activity_month"]
    ].drop_duplicates()

    # First observed purchase month for each customer.
    first_month = (
        activity.groupby("customer_id")[
            "activity_month"
        ].min()
    )

    activity["cohort_month"] = (
        activity["customer_id"].map(first_month)
    )

    activity["cohort_age_months"] = (
        12 * (
            activity["activity_month"].dt.year
            - activity["cohort_month"].dt.year
        )
        + activity["activity_month"].dt.month
        - activity["cohort_month"].dt.month
    ).astype(int)

    # Number of distinct active customers in each
    # cohort and relative month.
    counts = activity.groupby(
        ["cohort_month", "cohort_age_months"]
    )["customer_id"].nunique()

    cohort_sizes = (
        first_month.value_counts().sort_index()
    )

    last_observed_month = (
        snapshot - pd.Timedelta(days=1)
    ).to_period("M")

    records = []

    for cohort_month, cohort_size in cohort_sizes.items():

        observable_months = (
            (last_observed_month.year - cohort_month.year)
            * 12
            + last_observed_month.month
            - cohort_month.month
        )

        for age in range(
            min(max_age_months, observable_months) + 1
        ):
            active = int(
                counts.get((cohort_month, age), 0)
            )

            records.append({
                "cohort_month": str(cohort_month),
                "cohort_age_months": age,
                "cohort_size": int(cohort_size),
                "active_customers": active,
                "retention_rate_pct": (
                    100 * active / cohort_size
                ),
            })

    return pd.DataFrame(records)
