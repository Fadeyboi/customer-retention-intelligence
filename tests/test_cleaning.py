
import pandas as pd

from retention.cleaning import (
    annotate_transactions,
    select_customer_purchases,
    build_cleaning_audit,
)


def make_sample_data():
    return pd.DataFrame({
        "invoice_no": [
            "100001",
            "C100002",
            "100003",
            "100004",
            "100005",
            "100001",
            "100006",
        ],
        "stock_code": [
            "A", "B", "C", "D", "E", "A", "F"
        ],
        "description": [
            "Item A",
            "Item B",
            "Item C",
            None,
            "Item E",
            "Item A",
            "Item F",
        ],
        "quantity": [2, -1, 3, 1, 1, 2, 1],
        "invoice_date": pd.to_datetime([
            "2010-01-01",
            "2010-01-02",
            "2010-01-03",
            "2010-01-04",
            "2010-01-05",
            "2010-01-01",
            "2010-01-06",
        ]),
        "unit_price": [
            10.0, 5.0, 2.0, 4.0, 0.0, 10.0, 7.0
        ],
        "customer_id": pd.Series(
            [1, 2, None, 3, 4, 1, 5],
            dtype="Int64",
        ),
        "country": ["UK"] * 7,
        "source_sheet": ["Year 2009-2010"] * 7,
    })


def test_annotations_preserve_source_rows():
    df = make_sample_data()
    result = annotate_transactions(df)

    assert len(result) == len(df)
    assert result["source_row_id"].is_unique


def test_cancellations_are_flagged():
    result = annotate_transactions(make_sample_data())

    assert bool(result.loc[1, "is_cancellation"])
    assert not bool(result.loc[1, "is_valid_purchase"])


def test_missing_customer_is_excluded():
    result = annotate_transactions(make_sample_data())

    assert bool(result.loc[2, "is_missing_customer"])
    assert not bool(result.loc[2, "is_valid_purchase"])


def test_missing_description_is_allowed():
    result = annotate_transactions(make_sample_data())

    assert pd.isna(result.loc[3, "description"])
    assert bool(result.loc[3, "is_valid_purchase"])


def test_zero_price_is_excluded():
    result = annotate_transactions(make_sample_data())

    assert bool(result.loc[4, "is_nonpositive_price"])
    assert not bool(result.loc[4, "is_valid_purchase"])


def test_duplicate_is_excluded():
    result = annotate_transactions(make_sample_data())

    assert bool(result.loc[5, "is_duplicate"])
    assert not bool(result.loc[5, "is_valid_purchase"])


def test_valid_purchase_selection():
    annotated = annotate_transactions(make_sample_data())
    purchases = select_customer_purchases(annotated)

    assert len(purchases) == 3
    assert set(purchases["invoice_no"]) == {
        "100001", "100004", "100006"
    }
    assert purchases["customer_id"].notna().all()
    assert (purchases["purchase_value"] > 0).all()


def test_cleaning_audit_reconciles():
    annotated = annotate_transactions(make_sample_data())
    purchases = select_customer_purchases(annotated)

    audit = build_cleaning_audit(annotated, purchases)
    metrics = dict(zip(audit["metric"], audit["value"]))

    assert metrics["total_source_rows"] == 7
    assert metrics["valid_purchase_rows"] == 3
    assert metrics["excluded_rows"] == 4


def test_input_dataframe_is_not_modified():
    df = make_sample_data()
    original = df.copy(deep=True)

    annotate_transactions(df)

    pd.testing.assert_frame_equal(df, original)


def test_cross_sheet_duplicate_is_excluded():
    original = make_sample_data().iloc[[0]].copy()

    duplicate = original.copy()
    duplicate["source_sheet"] = "Year 2010-2011"

    df = pd.concat(
        [original, duplicate],
        ignore_index=True,
    )

    annotated = annotate_transactions(df)
    purchases = select_customer_purchases(annotated)

    assert annotated["is_duplicate"].tolist() == [
        False, True
    ]

    assert annotated["is_cross_sheet_duplicate"].tolist() == [
        False, True
    ]

    # The same transaction must count only once.
    assert len(purchases) == 1
    assert purchases.iloc[0]["purchase_value"] == 20.0
