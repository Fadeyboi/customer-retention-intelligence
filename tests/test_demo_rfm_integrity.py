"""Regression tests for the public synthetic RFM profiles.

These ensure the demo cannot silently drift away from src/retention/analytics.py.
No database, real customer records or model binaries are required.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from retention.analytics import SNAPSHOT_DATE, build_rfm
from scripts.generate_demo_rfm import (
    COLUMNS, EXPECTED_COUNT, OUTPUT, generate_rfm, synthetic_invoices,
    validate_committed_csv,
)


@pytest.fixture(scope="module")
def profiles() -> pd.DataFrame:
    return pd.read_csv(OUTPUT)


def test_public_demo_contains_exactly_225_unique_synthetic_customers(profiles):
    assert len(profiles) == EXPECTED_COUNT
    assert list(profiles.columns) == COLUMNS
    assert profiles["customer_id"].is_unique
    assert profiles["customer_id"].astype(str).str.fullmatch(r"DEMO-RFM-\d{2}-\d{3}").all()
    assert not profiles.isna().any().any()


def test_recency_matches_last_purchase_and_cutoff(profiles):
    last = pd.to_datetime(profiles["last_purchase"], format="%Y-%m-%d")
    assert (last >= pd.Timestamp("2009-12-01")).all()
    assert (last < SNAPSHOT_DATE).all()
    days = (SNAPSHOT_DATE.normalize() - last.dt.normalize()).dt.days
    pd.testing.assert_series_equal(days, profiles["recency_days"], check_names=False)


def test_frequency_and_monetary_are_valid(profiles):
    assert (profiles["frequency"] >= 1).all()
    assert (profiles["monetary_value"] > 0).all()
    assert np.allclose(
        profiles["monetary_value"] * 100,
        (profiles["monetary_value"] * 100).round(), rtol=0, atol=1e-6,
    )
    assert profiles["recency_days"].ge(1).all()


def test_percentile_scores_match_analytics_ties_and_direction(profiles):
    # Same percentile-rank formulas used by the repository's build_rfm().
    expected_r = 6 - np.ceil(
        5 * profiles["recency_days"].rank(method="average", pct=True)
    ).astype(int).clip(1, 5)
    pd.testing.assert_series_equal(expected_r, profiles["r_score"], check_names=False)
    for metric, score in [("frequency", "f_score"), ("monetary_value", "m_score")]:
        expected = np.ceil(5 * profiles[metric].rank(method="average", pct=True)).astype(int).clip(1, 5)
        pd.testing.assert_series_equal(expected, profiles[score], check_names=False)
    for score in ("r_score", "f_score", "m_score"):
        assert profiles[score].between(1, 5).all()


def test_segment_labels_match_priority_order_in_analytics(profiles):
    r = profiles["r_score"]
    f = profiles["f_score"]
    expected = np.select(
        [(r >= 4) & (f >= 4), (r >= 3) & (f >= 3),
         (r <= 2) & (f >= 3), (r >= 4) & (f <= 2)],
        ["Champions", "Loyal", "At risk", "Recent/occasional"], default="Other",
    )
    assert profiles["segment"].tolist() == expected.tolist()
    assert set(profiles["segment"]) == {
        "Champions", "Loyal", "At risk", "Recent/occasional", "Other",
    }


def test_synthetic_invoice_history_recovers_exact_published_rfm(profiles):
    invoices = synthetic_invoices()
    assert len(invoices) > EXPECTED_COUNT
    assert invoices["invoice_no"].is_unique
    assert (invoices["invoice_date"] >= pd.Timestamp("2009-12-01")).all()
    assert (invoices["invoice_date"] < SNAPSHOT_DATE).all()
    assert (invoices["invoice_value"] > 0).all()
    computed = build_rfm(invoices, snapshot_date=SNAPSHOT_DATE)
    computed["last_purchase"] = computed["last_purchase"].dt.strftime("%Y-%m-%d")
    computed["monetary_value"] = computed["monetary_value"].round(2)
    computed = computed[COLUMNS].sort_values("customer_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(computed, profiles, check_dtype=False, atol=.005, rtol=0)


def test_generation_is_deterministic_and_matches_committed_demo(profiles):
    a = generate_rfm()
    b = generate_rfm()
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(a, profiles, check_dtype=False, atol=.005, rtol=0)
    assert len(validate_committed_csv()) == EXPECTED_COUNT


def test_different_seed_changes_fictional_customers():
    original = generate_rfm()
    alternative = generate_rfm(seed=20261202)
    assert original["customer_id"].tolist() == alternative["customer_id"].tolist()
    assert not original["monetary_value"].equals(alternative["monetary_value"])


def test_validate_detects_corruption(tmp_path):
    bad = generate_rfm()
    bad.loc[0, "segment"] = "Other" if bad.loc[0, "segment"] != "Other" else "Champions"
    path = tmp_path / "customer_rfm.csv"
    bad.to_csv(path, index=False)
    with pytest.raises(AssertionError):
        validate_committed_csv(path)


def test_public_release_ignore_rules_are_valid():
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "git diff --cached" not in ignore
    assert ".env" in ignore
    assert "*.parquet" in ignore
    assert "*.joblib" in ignore
    assert "reports/milestone5/" in ignore
    assert not any(
        line.strip().startswith(("dashboard/demo_data/", "/dashboard/demo_data/"))
        for line in ignore.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )
