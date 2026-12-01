"""Independent verification of Milestone 4 exported results.

Run from project root:
    python scripts/validate_milestone4.py --results-dir reports/milestone4

Requires scikit-learn, already used by the project. Does NOT deserialize joblib.
"""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def close(actual, expected, description, tol=1e-10):
    if not math.isclose(float(actual), float(expected), abs_tol=tol, rel_tol=tol):
        raise AssertionError(f"{description}: expected {expected}, got {actual}")


def score(rows):
    target = [int(r["churn_90d"]) for r in rows]
    prob = [float(r["risk_probability"]) for r in rows]
    if not set(target) <= {0, 1}:
        raise AssertionError("Non-binary target")
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in prob):
        raise AssertionError("Invalid probabilities")
    if len(set(target)) < 2:
        raise AssertionError("ROC AUC needs both target classes")
    count = math.ceil(len(rows) * 0.10)
    top = sorted(rows, key=lambda r: float(r["risk_probability"]), reverse=True)[:count]
    top_positives = sum(int(r["churn_90d"]) for r in top)
    return {
        "n": len(rows),
        "churn_rate": mean(target),
        "average_precision": average_precision_score(target, prob),
        "roc_auc": roc_auc_score(target, prob),
        "brier_score": brier_score_loss(target, prob),
        "precision_at_top_10pct": top_positives / count,
        "recall_at_top_10pct": top_positives / sum(target),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("reports/milestone4"))
    args = parser.parse_args()
    root = args.results_dir
    metadata = json.loads((root / "test_metrics.json").read_text(encoding="utf8"))
    leaderboard = read_csv(root / "validation_leaderboard.csv")
    snapshots = read_csv(root / "test_by_snapshot.csv")
    predictions = read_csv(root / "test_predictions.csv")

    assert metadata["selected_model"] == "random_forest", "Model selection changed"
    assert metadata["test_evaluated_once"] is True
    if len(predictions) != metadata["split_row_counts"]["test"]:
        raise AssertionError("Prediction row count mismatch")
    unique_pairs = {(r["snapshot_date"], r["customer_id"]) for r in predictions}
    if len(unique_pairs) != len(predictions):
        raise AssertionError("Duplicate customer-snapshot pairs")
    if "customer_id" in metadata["features"] or "snapshot_date" in metadata["features"]:
        raise AssertionError("Identifiers/dates should not be predictors")

    actual = score(predictions)
    for metric, val in actual.items():
        close(val, metadata["test_metrics"][metric], f"Overall {metric}")
    selected = max(leaderboard, key=lambda r: float(r["average_precision"]))
    assert selected["model"] == metadata["selected_model"], "Selected model not top AP"

    by_date = {r["snapshot_date"]: r for r in snapshots}
    assert by_date.keys() == set(r["snapshot_date"] for r in predictions)
    for date, expected_row in by_date.items():
        metrics = score([r for r in predictions if r["snapshot_date"] == date])
        for metric, val in metrics.items():
            close(val, expected_row[metric], f"{date} {metric}")

    avg_pred = mean(float(r["risk_probability"]) for r in predictions)
    print(f"PASS: {len(predictions):,} predictions, {len(unique_pairs):,} unique customer-snapshot pairs")
    print(f"PASS: selected model {selected['model']} by validation Average Precision")
    print("PASS: overall metrics and per-snapshot metrics reproduce exactly")
    print(f"Observed inactivity: {actual['churn_rate']:.2%}")
    print(f"Mean predicted inactivity: {avg_pred:.2%}")
    print(f"Calibration-in-the-large gap: {(avg_pred-actual['churn_rate'])*100:+.2f} percentage points")
    print(f"Unique test customers: {len(set(r['customer_id'] for r in predictions)):,}")


if __name__ == "__main__":
    main()
