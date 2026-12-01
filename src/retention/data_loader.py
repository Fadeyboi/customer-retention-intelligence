
import pandas as pd

from retention.config import DATASET_PATH


COLUMN_MAPPING = {
    "invoice": "invoice_no",
    "invoiceno": "invoice_no",
    "stockcode": "stock_code",
    "description": "description",
    "quantity": "quantity",
    "invoicedate": "invoice_date",
    "price": "unit_price",
    "unitprice": "unit_price",
    "customerid": "customer_id",
    "country": "country",
}

REQUIRED_COLUMNS = set(COLUMN_MAPPING.values())


def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardise column names across the two Excel sheets."""

    df = df.copy()

    rename_map = {}

    for column in df.columns:
        normalised = (
            str(column)
            .strip()
            .lower()
            .replace(" ", "")
            .replace("_", "")
        )

        if normalised in COLUMN_MAPPING:
            rename_map[column] = COLUMN_MAPPING[normalised]

    df = df.rename(columns=rename_map)

    missing = REQUIRED_COLUMNS - set(df.columns)

    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing)}"
        )

    return df


def enforce_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Convert dataset columns to consistent data types."""

    df = df.copy()

    # Invoice identifiers can contain cancellation codes.
    df["invoice_no"] = (
        df["invoice_no"]
        .astype("string")
        .str.strip()
    )

    # Product codes may contain letters and numbers.
    df["stock_code"] = (
        df["stock_code"]
        .astype("string")
        .str.strip()
    )

    # Descriptions may contain mixed data types.
    df["description"] = (
        df["description"]
        .astype("string")
        .str.strip()
    )

    # Customer IDs should be nullable integers.
    df["customer_id"] = (
        pd.to_numeric(df["customer_id"], errors="raise")
        .astype("Int64")
    )

    # Ensure transaction dates use datetime format.
    df["invoice_date"] = pd.to_datetime(
        df["invoice_date"],
        errors="coerce"
    )

    # Standardise country names.
    df["country"] = (
        df["country"]
        .astype("string")
        .str.strip()
    )

    # Standardise the source sheet identifier.
    df["source_sheet"] = (
        df["source_sheet"]
        .astype("string")
    )

    return df


def load_raw_data() -> pd.DataFrame:
    """Load, combine and standardise both years of Online Retail II."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATASET_PATH}"
        )

    # Load both Excel worksheets.
    sheets = pd.read_excel(
        DATASET_PATH,
        sheet_name=None,
        engine="openpyxl",
    )

    expected_sheets = {
        "Year 2009-2010",
        "Year 2010-2011",
    }

    if not expected_sheets.issubset(sheets):
        raise ValueError(
            f"Expected sheets {expected_sheets}, "
            f"found {set(sheets)}"
        )

    frames = []

    # Standardise each sheet before combining them.
    for sheet_name in sorted(expected_sheets):
        df = sheets[sheet_name]

        print(f"Loading {sheet_name}: {len(df):,} rows")

        df = standardise_columns(df)
        df["source_sheet"] = sheet_name

        frames.append(df)

    # Combine the two years into one DataFrame.
    combined = pd.concat(frames, ignore_index=True)

    # Apply consistent data types to the combined dataset.
    combined = enforce_schema(combined)

    return combined
