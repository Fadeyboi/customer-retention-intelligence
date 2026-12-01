"""Read corrected PostgreSQL invoices and generate leak-safe monthly examples."""
import pandas as pd

from retention.churn_features import load_purchase_invoices, make_training_dataset
from retention.config import PROCESSED_DATA_DIR
from retention.database import get_engine


def main():
    engine = get_engine()
    try:
        invoices = load_purchase_invoices(engine)
    finally:
        engine.dispose()
    print(f"Validated invoice events: {len(invoices):,}")
    data = make_training_dataset(invoices)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    target = PROCESSED_DATA_DIR / "churn_snapshots.parquet"
    data.to_parquet(target, index=False)
    print(f"Saved {len(data):,} customer-snapshot examples to {target}")
    print(pd.crosstab(data["split"], data["churn_90d"], margins=True))
    print(data.groupby("snapshot_date").agg(n=("customer_id", "size"), churn_rate=("churn_90d", "mean")).to_string())


if __name__ == "__main__":
    main()
