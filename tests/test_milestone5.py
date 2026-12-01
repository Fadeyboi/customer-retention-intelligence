import numpy as np
import pandas as pd
import pytest

from retention.churn_features import FEATURE_COLUMNS, SPLIT_DATES
from retention.milestone5 import (
    validate_data, fit_calibrated_forest, score_split, evaluation_metrics,
    assign_risk_deciles, risk_decile_table, scenario_table,
    scenario_sensitivity, bootstrap_customer_metrics,
    bootstrap_interval_table, logit_probability, reliability_table,
)


def synthetic_snapshots(n_per_month=45):
    rng = np.random.default_rng(221)
    rows = []
    for split, dates in SPLIT_DATES.items():
        for date in dates:
            for i in range(n_per_month):
                recency = int(rng.integers(1, 91))
                freq = int(rng.integers(1, 11))
                aov = float(rng.uniform(10, 180))
                likelihood = 1 / (1 + np.exp(-(-.65 + .025 * recency - .11 * freq)))
                label = int(rng.random() < likelihood)
                row = dict(customer_id=10000 + i, snapshot_date=date, split=split, churn_90d=label,
                           recency_days=recency, tenure_days=185 + 2 * recency,
                           frequency_30d=max(0, freq - 5), frequency_90d=freq,
                           frequency_180d=freq + 3,
                           spend_30d=max(0, freq - 5) * aov,
                           spend_90d=freq * aov, spend_180d=(freq + 3) * aov,
                           avg_order_value_180d=aov, max_order_value_180d=1.2 * aov,
                           active_months_180d=min(6, max(1, freq)))
                rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def sample_data():
    return synthetic_snapshots()


@pytest.fixture(scope="module")
def fitted(sample_data):
    return fit_calibrated_forest(sample_data)


def test_complete_snapshots_validate(sample_data):
    validate_data(sample_data)


def test_forest_calibration_returns_valid_probabilities(sample_data, fitted):
    scored = score_split(sample_data, fitted, "test")
    assert (scored["risk_probability"].between(0, 1)).all()
    assert scored["risk_probability"].notna().all()
    assert set(fitted.features) == set(FEATURE_COLUMNS)


def test_test_label_change_does_not_change_fitted_model(sample_data):
    changed = sample_data.copy()
    changed.loc[changed["split"] == "test", "churn_90d"] ^= 1
    first = fit_calibrated_forest(sample_data)
    second = fit_calibrated_forest(changed)
    test = sample_data[sample_data["split"] == "test"]
    np.testing.assert_allclose(first.risk_probability(test), second.risk_probability(test))


def test_training_labels_affect_base_fit(sample_data):
    changed = sample_data.copy()
    ix = changed["split"] == "train"
    changed.loc[ix, "churn_90d"] = 1 - changed.loc[ix, "churn_90d"]
    first = fit_calibrated_forest(sample_data)
    second = fit_calibrated_forest(changed)
    test = sample_data[sample_data["split"] == "test"]
    assert not np.allclose(first.predict_raw(test), second.predict_raw(test))


def test_validation_labels_do_not_affect_base_forest(sample_data):
    changed = sample_data.copy()
    ix = changed["split"] == "validation"
    changed.loc[ix, "churn_90d"] = 1 - changed.loc[ix, "churn_90d"]
    first = fit_calibrated_forest(sample_data)
    second = fit_calibrated_forest(changed)
    test = sample_data[sample_data["split"] == "test"]
    np.testing.assert_allclose(first.predict_raw(test), second.predict_raw(test))


def test_risk_deciles_are_snapshot_specific(sample_data, fitted):
    scored = score_split(sample_data, fitted, "test")
    out = assign_risk_deciles(scored)
    assert set(out["risk_decile"]).issubset(set(range(1, 11)))
    assert all(g["risk_decile"].eq(1).sum() > 0 for _, g in out.groupby("snapshot_date"))
    tab = risk_decile_table(scored)
    assert tab["n"].sum() == len(scored)


def test_risk_assignments_ignore_outcome(sample_data, fitted):
    scored = score_split(sample_data, fitted, "test")
    modified = scored.copy()
    modified["churn_90d"] = 1 - modified["churn_90d"]
    original = assign_risk_deciles(scored)
    changed = assign_risk_deciles(modified)
    assert original["risk_decile"].equals(changed["risk_decile"])


def test_scenario_zero_effect_is_negative(sample_data, fitted):
    scored = score_split(sample_data, fitted, "test")
    scenarios = scenario_table(scored, value_cap=120, relative_prevention_rate=0,
                               contact_cost=2)
    assert (scenarios["scenario_net_value_gbp"] < 0).all()
    assert np.allclose(scenarios["scenario_net_value_gbp"],
                       -2 * scenarios["contacts"])


def test_scenario_economics_exact():
    df = pd.DataFrame({"customer_id": [1, 2, 3, 4],
                       "snapshot_date": pd.to_datetime(["2011-08-01"] * 4),
                       "risk_probability": [.8, .5, .1, .05],
                       "avg_order_value_180d": [100, 120, 50, 50]})
    result = scenario_table(df, value_cap=100, target_fraction=.5,
                            gross_margin=.5, relative_prevention_rate=.2,
                            contact_cost=1)
    assert result.iloc[0]["contacts"] == 2
    # 2 targeted: (0.8 + 0.5)*0.2*100*0.5 - 2 = £11
    assert result.iloc[0]["scenario_net_value_gbp"] == pytest.approx(11)


def test_bad_scenario_parameters_rejected(sample_data, fitted):
    scored = score_split(sample_data, fitted, "test")
    with pytest.raises(ValueError):
        scenario_table(scored, value_cap=100, gross_margin=1.2)


def test_calibration_metrics_reliability_and_bootstrap(sample_data, fitted):
    scored = score_split(sample_data, fitted, "test")
    metrics = evaluation_metrics(scored["churn_90d"], scored["risk_probability"])
    assert 0 <= metrics["brier_score"] <= 1
    assert reliability_table(scored, "risk_probability")["n"].sum() == len(scored)
    boot = bootstrap_customer_metrics(scored, n_boot=12)
    ci = bootstrap_interval_table(boot)
    assert len(boot) == 24
    assert set(ci["variant"]) == {"raw", "calibrated"}


def test_logit_clips_zeros_and_ones():
    assert np.isfinite(logit_probability(np.array([0.0, 1.0]))).all()
