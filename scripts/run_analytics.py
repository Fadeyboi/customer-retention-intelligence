
from retention.analytics import (
    SNAPSHOT_DATE,
    load_invoices,
    build_monthly_sales,
    build_rfm,
    summarise_segments,
    build_cohort_retention,
)

from retention.database import get_engine
from retention.config import (
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
)

from retention.visualisation import save_visualisations


def main():
    print("=" * 60)
    print("CUSTOMER RETENTION INTELLIGENCE")
    print("Milestone 3: Exploratory Analytics")
    print("=" * 60)

    print(f"\nAnalysis snapshot: {SNAPSHOT_DATE.date()}")

    engine = get_engine()

    try:
        print("\nLoading invoice data from PostgreSQL...")

        invoices = load_invoices(
            engine,
            snapshot_date=SNAPSHOT_DATE,
        )
    finally:
        engine.dispose()

    print(f"Purchase invoices: {len(invoices):,}")
    print(
        "Distinct customers: "
        f"{invoices['customer_id'].nunique():,}"
    )

    # Build analytical datasets.
    monthly = build_monthly_sales(
        invoices,
        snapshot_date=SNAPSHOT_DATE,
    )

    rfm = build_rfm(
        invoices,
        snapshot_date=SNAPSHOT_DATE,
    )

    segments = summarise_segments(rfm)

    cohorts = build_cohort_retention(
        invoices,
        snapshot_date=SNAPSHOT_DATE,
        max_age_months=11,
    )

    PROCESSED_DATA_DIR.mkdir(
        parents=True, exist_ok=True
    )
    REPORTS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    datasets = {
        "monthly_sales.csv": monthly,
        "customer_rfm.csv": rfm,
        "customer_segments.csv": segments,
        "cohort_retention.csv": cohorts,
    }

    for filename, df in datasets.items():
        path = PROCESSED_DATA_DIR / filename
        df.to_csv(path, index=False)
        print(f"Saved: {path}")

    # Generate figures.
    save_visualisations(
        monthly=monthly,
        rfm=rfm,
        segments=segments,
        cohorts=cohorts,
        output_dir=REPORTS_DIR / "figures",
    )

    print("\nMONTHLY SALES SUMMARY")
    print(monthly.to_string(index=False))

    print("\nRFM SEGMENT SUMMARY")
    print(
        segments.round(2).to_string(index=False)
    )

    print("\nCUSTOMER RFM SUMMARY")
    print(
        rfm[
            [
                "recency_days",
                "frequency",
                "monetary_value",
            ]
        ].describe().round(2).to_string()
    )

    print("\nCOHORT RETENTION")
    print(
        f"First-observed purchase cohorts: "
        f"{cohorts['cohort_month'].nunique()}"
    )

    print("\nMilestone 3 analytics completed.")


if __name__ == "__main__":
    main()
