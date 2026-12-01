import pandas as pd
import pytest

from retention.churn_features import (
    FEATURE_COLUMNS,
    SPLIT_DATES,
    build_one_snapshot,
    validate_invoice_events,
)


def events():
    return pd.DataFrame({
        "customer_id": [1, 1, 1, 2, 3, 4, 4],
        "invoice_no": ["A", "B", "C", "D", "E", "F", "G"],
        "invoice_date": pd.to_datetime([
            "2011-01-15", "2011-02-20", "2011-04-01",
            "2011-02-10", "2010-08-01", "2011-02-15", "2011-05-30",
        ]),
        "invoice_value": [10.0, 20.0, 999.0, 15.0, 20.0, 50.0, 30.0],
    })


def test_history_and_labels_at_boundary():
    result = build_one_snapshot(validate_invoice_events(events()), "2011-03-01").set_index("customer_id")
    assert set(result.index) == {1, 2, 4}
    assert result.loc[1, "frequency_180d"] == 2
    assert result.loc[1, "spend_180d"] == 30.0
    assert result.loc[1, "recency_days"] == 9
    assert result.loc[1, "churn_90d"] == 0
    assert result.loc[2, "churn_90d"] == 1
    # 2011-05-30 midnight equals the exclusive +90-day boundary.
    assert result.loc[4, "churn_90d"] == 1


def test_future_values_cannot_affect_features():
    baseline = validate_invoice_events(events())
    changed = baseline.copy()
    changed.loc[changed["invoice_no"] == "C", "invoice_value"] = 10000000.0
    a = build_one_snapshot(baseline, "2011-03-01").set_index("customer_id")
    b = build_one_snapshot(changed, "2011-03-01").set_index("customer_id")
    pd.testing.assert_frame_equal(a[FEATURE_COLUMNS], b[FEATURE_COLUMNS])


def test_no_labels_without_complete_future():
    with pytest.raises(ValueError, match="Incomplete future"):
        build_one_snapshot(validate_invoice_events(events()), "2011-11-01")


def test_no_incomplete_feature_history():
    with pytest.raises(ValueError, match="Incomplete historical"):
        build_one_snapshot(validate_invoice_events(events()), "2010-01-01")


def test_invoice_ids_must_be_unique_per_customer():
    repeated = pd.concat([events(), events().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="More than one event"):
        validate_invoice_events(repeated)


def test_split_is_fixed_and_purged():
    assert len(SPLIT_DATES["train"]) == 8
    assert len(SPLIT_DATES["validation"]) == 2
    assert len(SPLIT_DATES["test"]) == 2
    assert max(SPLIT_DATES["train"]) + pd.Timedelta(days=90) <= min(SPLIT_DATES["validation"])
    assert max(SPLIT_DATES["validation"]) + pd.Timedelta(days=90) <= min(SPLIT_DATES["test"])
