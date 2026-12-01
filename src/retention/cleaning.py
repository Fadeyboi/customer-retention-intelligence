
import numpy as np
import pandas as pd


ORIGINAL_COLUMNS = [
    "invoice_no",
    "stock_code",
    "description",
    "quantity",
    "invoice_date",
    "unit_price",
    "customer_id",
    "country",
    "source_sheet",
]


# Transaction identity excludes the worksheet name.
# The same transaction may appear in both source sheets.
TRANSACTION_IDENTITY_COLUMNS = [
    column
    for column in ORIGINAL_COLUMNS
    if column != "source_sheet"
]



def annotate_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Add quality flags without removing source transactions."""

    missing = set(ORIGINAL_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    result = df.copy()

    # Preserve the original position for auditing.
    result["source_row_id"] = np.arange(
        1, len(result) + 1, dtype=np.int64
    )

    # Ensure identifiers remain categorical strings.
    result["invoice_no"] = (
        result["invoice_no"].astype("string").str.strip()
    )
    result["stock_code"] = (
        result["stock_code"].astype("string").str.strip()
    )

    result["is_cancellation"] = (
        result["invoice_no"]
        .str.upper()
        .str.startswith("C")
        .fillna(False)
        .astype(bool)
    )

    result["is_negative_quantity"] = (
        result["quantity"] < 0
    )
    result["is_nonpositive_quantity"] = (
        result["quantity"] <= 0
    )
    result["is_nonpositive_price"] = (
        result["unit_price"] <= 0
    )
    result["is_missing_customer"] = (
        result["customer_id"].isna()
    )
    result["is_missing_date"] = (
        result["invoice_date"].isna()
    )

    # Detect duplicates inside each worksheet.
    result["is_duplicate_within_sheet"] = (
        result.duplicated(
            subset=ORIGINAL_COLUMNS,
            keep="first",
        )
    )

    # Detect duplicates across the entire combined dataset.
    # Source sheet is metadata, not transaction identity.
    result["is_duplicate"] = (
        result.duplicated(
            subset=TRANSACTION_IDENTITY_COLUMNS,
            keep="first",
        )
    )

    # Identify additional duplicates caused by worksheet overlap.
    result["is_cross_sheet_duplicate"] = (
            result["is_duplicate"]
            & ~result["is_duplicate_within_sheet"]
    )

    # Monetary value is signed in the master data.
    result["line_total"] = (
        result["quantity"] * result["unit_price"]
    ).round(2)

    # Use a conservative rule for customer purchase events.
    valid = (
        ~result["is_cancellation"]
        & ~result["is_nonpositive_quantity"]
        & ~result["is_nonpositive_price"]
        & ~result["is_missing_customer"]
        & ~result["is_missing_date"]
        & ~result["is_duplicate"]
    )

    result["is_valid_purchase"] = valid

    return result


def select_customer_purchases(
    annotated: pd.DataFrame,
) -> pd.DataFrame:
    """Select positive purchase events for known customers."""

    if "is_valid_purchase" not in annotated.columns:
        raise ValueError("Transactions must be annotated first.")

    purchases = annotated.loc[
        annotated["is_valid_purchase"]
    ].copy()

    # Revenue here is gross positive purchase value,
    # not net revenue after returns or fees.
    purchases["purchase_value"] = purchases["line_total"]

    purchases = purchases.sort_values(
        ["invoice_date", "source_row_id"]
    ).reset_index(drop=True)

    return purchases


def build_cleaning_audit(
    annotated: pd.DataFrame,
    purchases: pd.DataFrame,
) -> pd.DataFrame:
    """Summarise individual flags and final selection."""

    flags = [
        "is_missing_customer",
        "is_cancellation",
        "is_negative_quantity",
        "is_nonpositive_quantity",
        "is_nonpositive_price",
        "is_missing_date",
        "is_duplicate",
        "is_duplicate_within_sheet",
        "is_cross_sheet_duplicate",
    ]

    records = [
        ("total_source_rows", len(annotated)),
        ("valid_purchase_rows", len(purchases)),
        ("excluded_rows", len(annotated) - len(purchases)),
    ]

    for flag in flags:
        records.append((flag, int(annotated[flag].sum())))

    records.append(
        (
            "unique_purchase_customers",
            purchases["customer_id"].nunique(),
        )
    )

    return pd.DataFrame(
        records, columns=["metric", "value"]
    )
