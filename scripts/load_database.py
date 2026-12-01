
import pandas as pd

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    Integer,
    Numeric,
    Text,
)

from retention.config import PROCESSED_DATA_DIR
from retention.database import get_engine


def database_types():
    """Column types shared across transaction tables."""
    return {
        "source_row_id": BigInteger(),
        "invoice_no": Text(),
        "stock_code": Text(),
        "description": Text(),
        "quantity": Integer(),
        "invoice_date": DateTime(),
        "unit_price": Numeric(18, 6),
        "customer_id": BigInteger(),
        "country": Text(),
        "source_sheet": Text(),
        "line_total": Numeric(20, 6),
        "purchase_value": Numeric(20, 6),
        "is_cancellation": Boolean(),
        "is_negative_quantity": Boolean(),
        "is_nonpositive_quantity": Boolean(),
        "is_nonpositive_price": Boolean(),
        "is_missing_customer": Boolean(),
        "is_missing_date": Boolean(),
        "is_duplicate": Boolean(),
        "is_valid_purchase": Boolean(),
        "is_duplicate_within_sheet": Boolean(),
        "is_cross_sheet_duplicate": Boolean(),
    }


def load_table(engine, name, file_path):
    print(f"\nLoading table: {name}")

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    df = pd.read_parquet(file_path)

    # Suitable for our initial local dataset.
    # If rows become much larger, switch to PostgreSQL COPY.
    with engine.begin() as connection:
        df.to_sql(
            name=name,
            con=connection,
            if_exists="replace",
            index=False,
            dtype=database_types(),
            chunksize=5000,
            method=None,
        )

    print(f"Loaded {len(df):,} rows into {name}")


def main():
    engine = get_engine()

    try:
        annotated_path = (
            PROCESSED_DATA_DIR
            / "transactions_annotated.parquet"
        )
        purchases_path = (
            PROCESSED_DATA_DIR
            / "customer_purchases.parquet"
        )

        load_table(
            engine,
            "transactions_annotated",
            annotated_path,
        )

        load_table(
            engine,
            "customer_purchases",
            purchases_path,
        )

        print("\nDatabase load completed.")

    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
