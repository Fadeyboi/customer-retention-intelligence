
import pandas as pd

from retention.config import (
    INTERIM_DATA_DIR,
    REPORTS_DIR,
)
from retention.data_loader import load_raw_data


def main():
    print("=" * 60)
    print("CUSTOMER RETENTION INTELLIGENCE")
    print("Milestone 1: Raw Dataset Inspection")
    print("=" * 60)

    df = load_raw_data()

    print("\nDATASET OVERVIEW")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(f"Date range: {df['invoice_date'].min()}"
          f" to {df['invoice_date'].max()}")

    print("\nCOLUMN TYPES")
    print(df.dtypes.to_string())

    print("\nMISSING VALUES")
    missing = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_percentage": (
            df.isna().mean() * 100
        ).round(2),
    })
    print(missing.to_string())

    print("\nDATA QUALITY CHECKS")

    cancellations = (
        df["invoice_no"]
        .astype("string")
        .str.upper()
        .str.startswith("C")
        .fillna(False)
    )

    checks = {
        "total_rows": len(df),
        "duplicate_rows": int(df.duplicated(
            subset=[
                col for col in df.columns
                if col != "source_sheet"
            ]
        ).sum()),
        "missing_customer_ids": int(
            df["customer_id"].isna().sum()
        ),
        "cancellation_rows": int(cancellations.sum()),
        "negative_quantities": int(
            (df["quantity"] < 0).sum()
        ),
        "zero_or_negative_prices": int(
            (df["unit_price"] <= 0).sum()
        ),
        "missing_invoice_dates": int(
            df["invoice_date"].isna().sum()
        ),
        "unique_customers": int(
            df["customer_id"].nunique()
        ),
        "unique_invoices": int(
            df["invoice_no"].nunique()
        ),
    }

    for name, value in checks.items():
        print(f"{name}: {value:,}")

    print("\nTRANSACTIONS BY SOURCE")
    print(df["source_sheet"].value_counts().to_string())

    INTERIM_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    output_path = (
        INTERIM_DATA_DIR / "retail_combined_raw.parquet"
    )

    df.to_parquet(output_path, index=False)

    missing.to_csv(
        REPORTS_DIR / "missing_values.csv"
    )

    pd.DataFrame(
        list(checks.items()),
        columns=["metric", "value"],
    ).to_csv(
        REPORTS_DIR / "initial_quality_report.csv",
        index=False,
    )

    print("\nFILES SAVED")
    print(output_path)
    print(REPORTS_DIR / "missing_values.csv")
    print(REPORTS_DIR / "initial_quality_report.csv")


if __name__ == "__main__":
    main()
