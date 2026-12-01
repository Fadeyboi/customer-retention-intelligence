
import pandas as pd
import pytest

from retention.analytics import (
    build_monthly_sales,
    build_rfm,
    summarise_segments,
    build_cohort_retention,
)


@pytest.fixture
def sample_invoices():
    return pd.DataFrame({
        "customer_id": [1, 1, 1, 2, 2, 3],
        "invoice_no": [
            "A", "B", "C", "D", "E", "F"
        ],
        "source_sheet": [
            "Year 2010-2011"
        ] * 6,
        "invoice_date": pd.to_datetime([
            "2011-01-05",
            "2011-02-05",
            "2011-02-07",
            "2011-02-10",
            "2011-03-03",
            "2011-03-01",
        ]),
        "invoice_value": [
            10.0, 25.0, 5.0, 12.0, 30.0, 7.0
        ],
    })


def test_rfm_calculation(sample_invoices):
    rfm = build_rfm(
        sample_invoices,
        snapshot_date="2011-03-01",
    )

    customer = rfm.set_index("customer_id").loc[1]

    assert customer["frequency"] == 3
    assert customer["monetary_value"] == 40.0
    assert customer["recency_days"] == 22


def test_snapshot_excludes_future_purchases(sample_invoices):
    rfm = build_rfm(
        sample_invoices,
        snapshot_date="2011-03-01",
    )

    # Customer 3 only has an invoice on the cutoff.
    assert 3 not in set(rfm["customer_id"])

    # Customer 2's March purchase must be excluded.
    customer = rfm.set_index("customer_id").loc[2]
    assert customer["frequency"] == 1
    assert customer["monetary_value"] == 12.0


def test_monthly_sales(sample_invoices):
    monthly = build_monthly_sales(
        sample_invoices,
        snapshot_date="2011-03-01",
    )

    assert monthly["month"].tolist() == [
        "2011-01", "2011-02"
    ]

    assert monthly[
        "gross_purchase_value"
    ].tolist() == [10.0, 42.0]


def test_segment_summary(sample_invoices):
    rfm = build_rfm(
        sample_invoices,
        snapshot_date="2011-03-01",
    )

    summary = summarise_segments(rfm)

    assert summary["customers"].sum() == 2

    assert summary[
        "customer_share_pct"
    ].sum() == pytest.approx(100.0)


def test_cohort_retention(sample_invoices):
    cohorts = build_cohort_retention(
        sample_invoices,
        snapshot_date="2011-03-01",
    )

    january = cohorts[
        cohorts["cohort_month"] == "2011-01"
    ]

    assert len(january) == 2

    assert january[
        "retention_rate_pct"
    ].tolist() == [100.0, 100.0]


def test_recent_cohorts_are_censored(sample_invoices):
    cohorts = build_cohort_retention(
        sample_invoices,
        snapshot_date="2011-03-01",
    )

    february = cohorts[
        cohorts["cohort_month"] == "2011-02"
    ]

    # February has no fully observed subsequent month.
    assert february[
        "cohort_age_months"
    ].tolist() == [0]


def test_observed_inactivity_is_zero(sample_invoices):
    cohorts = build_cohort_retention(
        sample_invoices,
        snapshot_date="2011-04-01",
    )

    january_month_2 = cohorts[
        (cohorts["cohort_month"] == "2011-01")
        & (cohorts["cohort_age_months"] == 2)
    ]

    assert (
        january_month_2.iloc[0]["retention_rate_pct"]
        == 0.0
    )


def test_invalid_cohort_snapshot(sample_invoices):
    with pytest.raises(ValueError):
        build_cohort_retention(
            sample_invoices,
            snapshot_date="2011-03-15",
        )
