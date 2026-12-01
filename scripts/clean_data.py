
import pandas as pd

from retention.config import (
    INTERIM_DATA_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
)
from retention.cleaning import (
    annotate_transactions,
    select_customer_purchases,
    build_cleaning_audit,
)


def main():
    print("=" * 60)
    print("CUSTOMER RETENTION INTELLIGENCE")
    print("Milestone 2: Data Cleaning")
    print("=" * 60)

    input_path = (
        INTERIM_DATA_DIR / "retail_combined_raw.parquet"
    )

    if not input_path.exists():
        raise FileNotFoundError(
            f"Run inspect_data.py first: {input_path}"
        )

    df = pd.read_parquet(input_path)

    print(f"\nLoaded {len(df):,} source rows")

    annotated = annotate_transactions(df)
    purchases = select_customer_purchases(annotated)

    audit = build_cleaning_audit(annotated, purchases)

    # Validate core invariants before writing files.
    assert len(annotated) == len(df)
    assert len(annotated) == (
        len(purchases)
        + int((~annotated["is_valid_purchase"]).sum())
    )
    assert purchases["customer_id"].notna().all()
    assert (purchases["quantity"] > 0).all()
    assert (purchases["unit_price"] > 0).all()
    assert purchases["invoice_date"].notna().all()
    assert not purchases["is_duplicate"].any()

    PROCESSED_DATA_DIR.mkdir(
        parents=True, exist_ok=True
    )
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    annotated_path = (
        PROCESSED_DATA_DIR / "transactions_annotated.parquet"
    )
    purchases_path = (
        PROCESSED_DATA_DIR / "customer_purchases.parquet"
    )
    audit_path = REPORTS_DIR / "cleaning_audit.csv"

    annotated.to_parquet(annotated_path, index=False)
    purchases.to_parquet(purchases_path, index=False)
    audit.to_csv(audit_path, index=False)

    print("\nCLEANING AUDIT")
    print(audit.to_string(index=False))

    print("\nVALIDATION")
    print(f"Original rows: {len(df):,}")
    print(f"Annotated rows: {len(annotated):,}")
    print(f"Purchase rows: {len(purchases):,}")
    print(
        "Retention rate: "
        f"{len(purchases) / len(df):.2%}"
    )

    print("\nFiles saved:")
    print(annotated_path)
    print(purchases_path)
    print(audit_path)


if __name__ == "__main__":
    main()
