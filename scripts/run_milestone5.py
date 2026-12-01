"""Run complete Milestone 5 from the frozen Milestone 4 snapshot dataset."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from retention.config import PROCESSED_DATA_DIR, REPORTS_DIR
from retention.churn_features import FEATURE_COLUMNS
from retention.milestone5 import (
    fit_calibrated_forest, score_split, evaluation_metrics, reliability_table,
    assign_risk_deciles, risk_decile_table, scenario_sensitivity,
    bootstrap_customer_metrics, bootstrap_interval_table, validate_data,
)
from retention.milestone5_explain import shap_importance
from retention.milestone5_report import make_plots, write_report


def main():
    source = PROCESSED_DATA_DIR / "churn_snapshots.parquet"
    if not source.exists():
        raise FileNotFoundError(f"Missing {source}. Run build_churn_dataset.py first.")
    data = pd.read_parquet(source)
    validate_data(data)

    original_metrics = REPORTS_DIR / "milestone4" / "test_metrics.json"
    if not original_metrics.exists():
        raise FileNotFoundError(f"Missing Milestone 4 reference: {original_metrics}")
    old = json.loads(original_metrics.read_text(encoding="utf-8"))
    if old.get("selected_model") != "random_forest":
        raise ValueError("This implementation expects the Milestone 4 selected Random Forest")
    for split, expected_count in old["split_row_counts"].items():
        if len(data.loc[data["split"] == split]) != expected_count:
            raise ValueError(f"{split} row count differs from Milestone 4 reference")
    if "features" in old and old["features"] != FEATURE_COLUMNS:
        raise ValueError("Snapshot feature schema differs from Milestone 4")

    # Optional lineage check: labels and keys must match the saved Milestone 4 test.
    reference_test_path = REPORTS_DIR / "milestone4" / "test_predictions.csv"
    if reference_test_path.exists():
        reference = pd.read_csv(reference_test_path)
        reference["snapshot_date"] = pd.to_datetime(reference["snapshot_date"])
        test_rows = data.loc[data["split"] == "test", [
            "customer_id", "snapshot_date", "churn_90d"
        ]].copy()
        if reference.duplicated(["customer_id", "snapshot_date"]).any():
            raise ValueError("Duplicate rows in Milestone 4 test predictions")
        merged = test_rows.merge(
            reference[["customer_id", "snapshot_date", "churn_90d"]],
            on=["customer_id", "snapshot_date"], how="outer", indicator=True,
            suffixes=("_new", "_prior"), validate="one_to_one"
        )
        if (len(merged) != len(test_rows) or not merged["_merge"].eq("both").all()
                or not merged["churn_90d_new"].eq(merged["churn_90d_prior"]).all()):
            raise ValueError("Test keys/labels do not match original Milestone 4 outputs")

    print("Fitting train-only Random Forest and validation-only sigmoid calibrator...")
    model = fit_calibrated_forest(data)
    validation = score_split(data, model, "validation")
    test = assign_risk_deciles(score_split(data, model, "test"))
    output = REPORTS_DIR / "milestone5"
    output.mkdir(parents=True, exist_ok=True)
    (output / "figures").mkdir(exist_ok=True)

    raw_metrics = evaluation_metrics(test["churn_90d"], test["raw_probability"])
    calibrated_metrics = evaluation_metrics(test["churn_90d"], test["risk_probability"])
    val_raw = evaluation_metrics(validation["churn_90d"], validation["raw_probability"])
    val_cal = evaluation_metrics(validation["churn_90d"], validation["risk_probability"])
    print("Exploratory August–September test diagnostics:")
    print(f"  raw Brier: {raw_metrics['brier_score']:.4f}")
    print(f"  calibrated Brier: {calibrated_metrics['brier_score']:.4f}")
    print(f"  calibrated mean probability: {calibrated_metrics['mean_predicted_risk']:.2%}")
    print(f"  observed rate: {calibrated_metrics['observed_rate']:.2%}")

    columns = ["customer_id", "snapshot_date", "churn_90d", "raw_probability",
               "risk_probability", "risk_decile", "risk_band", "avg_order_value_180d"]
    test[columns].to_csv(output / "test_risk_scored.csv", index=False)
    risk_deciles = risk_decile_table(test)
    risk_deciles.to_csv(output / "risk_deciles_by_snapshot.csv", index=False)
    for col, label in [("raw_probability", "raw"), ("risk_probability", "calibrated")]:
        reliability_table(test, col).to_csv(output / f"reliability_{label}.csv", index=False)

    cap = float(data.loc[data["split"] == "train", "avg_order_value_180d"].quantile(.95))
    if cap <= 0:
        raise ValueError("Non-positive training-derived scenario cap")
    scenarios = scenario_sensitivity(test, value_cap=cap)
    scenarios.to_csv(output / "campaign_sensitivity.csv", index=False)

    print("Computing cluster bootstrap diagnostics...")
    boot = bootstrap_customer_metrics(test, n_boot=200, seed=42)
    ci = bootstrap_interval_table(boot)
    ci.to_csv(output / "cluster_bootstrap_intervals.csv", index=False)

    print("Computing sampled SHAP explanations for train-only Random Forest...")
    importance, local = shap_importance(model, test, n_samples=120, seed=42)
    importance.to_csv(output / "shap_global_importance.csv", index=False)
    local.to_csv(output / "shap_local_examples.csv", index=False)
    make_plots(test, importance, output / "figures")

    metadata = {
        "model": "random_forest_train_only_plus_sigmoid_validation_only",
        "original_milestone4_selected_model": old["selected_model"],
        "base_fit_split": "train",
        "calibration_fit_split": "validation",
        "followup_evaluation_split": "test_already_seen_in_milestone4",
        "calibration_method": "logistic_sigmoid_on_logit_raw_probability",
        "features": model.features,
        "scenario_value_cap_95th_train_aov_gbp": cap,
        "validation_raw": val_raw,
        "validation_calibrated_in_sample": val_cal,
        "test_raw": raw_metrics,
        "test_calibrated_exploratory": calibrated_metrics,
    }
    (output / "evaluation_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    joblib.dump(model, output / "calibrated_risk_model.joblib")
    write_report(out_dir=output, raw_metrics=raw_metrics, calibrated_metrics=calibrated_metrics,
                 validation_raw=val_raw, validation_calibrated=val_cal,
                 risk_deciles=risk_deciles, scenarios=scenarios, importance=importance,
                 ci=ci, n_test_customers=test["customer_id"].nunique())
    print(f"Saved figures, CSVs, model, and Markdown report to {output}")
    print("NOTE: This is a revised fit/calibration protocol, not a calibrated clone of the original train+validation artifact.")


if __name__ == "__main__":
    main()
