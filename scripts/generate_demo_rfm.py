"""Generate audited, wholly synthetic RFM customer profiles.

The 225 synthetic customers are generated from fictional invoice events and
processed by the repository's REAL retention.analytics.build_rfm implementation.
No raw transactions, local outputs, customer IDs or model files are read.

Usage from repository root:
  python scripts/generate_demo_rfm.py --check
  python scripts/generate_demo_rfm.py --write

The default is read-only --check. --write intentionally replaces only the
synthetic CSV, not any historical research outputs.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from retention.analytics import SNAPSHOT_DATE, build_rfm

OUTPUT = ROOT / "dashboard" / "demo_data" / "customer_rfm.csv"
SEED = 20261201
FIRST_DATE = pd.Timestamp("2009-12-01")
EXPECTED_COUNT = 225
COLUMNS = [
    "customer_id", "last_purchase", "frequency", "monetary_value",
    "recency_days", "r_score", "f_score", "m_score", "segment",
]
# Behaviour strata produce variety in recency/frequency; labels are NEVER
# assigned by stratum. The real build_rfm() calculates all labels.
STRATA = (
    (1, 65, 12, 29),     # recent / frequent
    (40, 245, 5, 16),    # mid-tenure / regular
    (190, 600, 7, 24),   # less recent / formerly frequent
    (1, 95, 1, 3),       # newly/recently observed / infrequent
    (95, 650, 1, 9),     # occasional or inactive
)


def synthetic_invoices(seed: int = SEED) -> pd.DataFrame:
    """Fictional customer–invoice events, not actual Online Retail II rows."""
    rng = random.Random(seed)
    records: list[dict] = []
    for stratum, (recency_lo, recency_hi, freq_lo, freq_hi) in enumerate(STRATA):
        for index in range(45):
            customer = f"DEMO-RFM-{stratum:02d}-{index:03d}"
            recency = rng.randint(recency_lo, recency_hi)
            last_day = SNAPSHOT_DATE - pd.Timedelta(days=recency)
            last_day = last_day.normalize()
            frequency = rng.randint(freq_lo, freq_hi)
            max_earlier_days = int((last_day - FIRST_DATE).days)
            # Construct each invoice as a unique event. An observed most-recent
            # purchase is always present, so recency is precisely recoverable.
            offsets = [0]
            offsets.extend(rng.randint(0, max_earlier_days) for _ in range(frequency - 1))
            for purchase_index, offset in enumerate(offsets):
                day = last_day - pd.Timedelta(days=offset)
                invoice_value = round(max(4.0, min(25000.0, rng.lognormvariate(4.9, 0.88))), 2)
                records.append({
                    "customer_id": customer,
                    "invoice_no": f"SYN-{stratum:02d}-{index:03d}-{purchase_index:03d}",
                    "invoice_date": day + pd.Timedelta(hours=12),
                    "invoice_value": invoice_value,
                })
    return pd.DataFrame.from_records(records)


def generate_rfm(seed: int = SEED) -> pd.DataFrame:
    invoices = synthetic_invoices(seed)
    result = build_rfm(invoices, snapshot_date=SNAPSHOT_DATE)
    result = result.sort_values("customer_id").reset_index(drop=True)
    result["last_purchase"] = pd.to_datetime(result["last_purchase"]).dt.strftime("%Y-%m-%d")
    result["monetary_value"] = result["monetary_value"].round(2)
    result = result.loc[:, COLUMNS]
    assert len(result) == EXPECTED_COUNT
    assert result["customer_id"].str.startswith("DEMO-RFM-").all()
    assert result["customer_id"].is_unique
    assert set(result["segment"]) == {
        "Champions", "Loyal", "At risk", "Recent/occasional", "Other",
    }, "All five segments should be represented in the public demo"
    return result


def validate_committed_csv(path: Path = OUTPUT) -> pd.DataFrame:
    """Raise on outdated content, changed seed, schema, or stale labels."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing synthetic demo file: {path}")
    actual = pd.read_csv(path, dtype={"customer_id": "string", "segment": "string"})
    expected = generate_rfm()
    pd.testing.assert_frame_equal(
        actual.reset_index(drop=True), expected,
        check_dtype=False, rtol=0, atol=0.005,
    )
    return actual


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--write", action="store_true", help="Regenerate only dashboard/demo_data/customer_rfm.csv")
    action.add_argument("--check", action="store_true", help="Validate the tracked demo CSV (default)")
    args = parser.parse_args()
    if args.write:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        generate_rfm().to_csv(OUTPUT, index=False, float_format="%.2f")
        print(f"WROTE: {EXPECTED_COUNT} synthetic RFM profiles to {OUTPUT}")
    else:
        validate_committed_csv()
        print(f"PASS: {EXPECTED_COUNT} synthetic profiles match the real RFM pipeline")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
