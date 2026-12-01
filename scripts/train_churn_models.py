"""Fit validation-selected classifiers and score the chronological test set."""
import pandas as pd

from retention.churn_models import train_and_evaluate
from retention.config import PROCESSED_DATA_DIR, REPORTS_DIR


def main():
    path = PROCESSED_DATA_DIR / "churn_snapshots.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Run build_churn_dataset.py first: {path}")
    data = pd.read_parquet(path)
    out = REPORTS_DIR / "milestone4"
    summary = train_and_evaluate(data, out)
    print(f"Selected model: {summary['selected_model']}")
    print("Test metrics:")
    for name, value in summary["test_metrics"].items():
        print(f"  {name}: {value:.4f}" if isinstance(value, float) else f"  {name}: {value}")
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
