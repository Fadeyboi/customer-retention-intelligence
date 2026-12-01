import numpy as np
import pandas as pd
import pytest

from retention.churn_features import FEATURE_COLUMNS, SPLIT_DATES
from retention.churn_models import metrics_at_top_decile, validate_splits


def test_top_decile_metrics():
    m = metrics_at_top_decile([0, 1, 0, 1, 0, 0, 0, 0, 0, 0], [0.01, .91, .02, .85, .03, .04, .05, .06, .07, .08])
    assert m["precision_at_top_10pct"] == 1.0
    assert m["recall_at_top_10pct"] == 0.5
    assert m["average_precision"] == pytest.approx(1.0)


def test_no_customer_id_as_predictor():
    assert "customer_id" not in FEATURE_COLUMNS
    assert "snapshot_date" not in FEATURE_COLUMNS
    assert "churn_90d" not in FEATURE_COLUMNS


def test_missing_split_months_rejected():
    data = pd.DataFrame({"split": ["train"], "snapshot_date": ["2010-06-01"]})
    with pytest.raises(ValueError, match="Unexpected train"):
        validate_splits(data)


def test_constant_baseline_has_no_meaningful_top_decile():
    m = metrics_at_top_decile([0, 1, 0, 1], [0.5] * 4)
    assert np.isnan(m["precision_at_top_10pct"])
    assert np.isnan(m["recall_at_top_10pct"])
