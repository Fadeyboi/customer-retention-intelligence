"""Initial baseline and predictive models for 90-day customer inactivity."""
from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from retention.churn_features import FEATURE_COLUMNS, SPLIT_DATES

RANDOM_STATE = 42
TARGET = "churn_90d"


def validate_splits(data: pd.DataFrame) -> None:
    for split, dates in SPLIT_DATES.items():
        found = set(pd.to_datetime(data.loc[data["split"] == split, "snapshot_date"]))
        if found != set(dates):
            raise ValueError(f"Unexpected {split} dates: {sorted(found)}")
    # Prevent using label windows that extend into subsequent split periods.
    last_train = max(SPLIT_DATES["train"])
    first_validation = min(SPLIT_DATES["validation"])
    last_validation = max(SPLIT_DATES["validation"])
    first_test = min(SPLIT_DATES["test"])
    horizon = pd.Timedelta(days=90)
    if last_train + horizon > first_validation or last_validation + horizon > first_test:
        raise ValueError("Label windows overlap the next evaluation split")


def make_estimators():
    imputer = SimpleImputer(strategy="median")
    return {
        "majority_baseline": (FEATURE_COLUMNS, DummyClassifier(strategy="prior")),
        "recency_logistic": (
            ["recency_days"],
            make_pipeline(clone(imputer), StandardScaler(), LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ),
        "logistic_regression": (
            FEATURE_COLUMNS,
            make_pipeline(clone(imputer), StandardScaler(), LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ),
        "random_forest": (
            FEATURE_COLUMNS,
            make_pipeline(clone(imputer), RandomForestClassifier(n_estimators=220, min_samples_leaf=15, n_jobs=-1, random_state=RANDOM_STATE)),
        ),
        "gradient_boosting": (
            FEATURE_COLUMNS,
            make_pipeline(clone(imputer), HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0, random_state=RANDOM_STATE)),
        ),
    }


def metrics_at_top_decile(y_true, prob) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=float)
    if not len(y):
        raise ValueError("No evaluation examples")
    n_top = max(1, math.ceil(0.10 * len(y)))
    selected = np.argsort(-p, kind="stable")[:n_top]
    positives = int(y.sum())
    return {
        "n": int(len(y)),
        "churn_rate": float(y.mean()),
        "average_precision": float(average_precision_score(y, p)) if positives else float("nan"),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
        "brier_score": float(brier_score_loss(y, p)),
        # Constant scores cannot produce a meaningful highest-risk group.
        "precision_at_top_10pct": float(y[selected].mean()) if np.ptp(p) > 1e-12 else float("nan"),
        "recall_at_top_10pct": float(y[selected].sum() / positives) if positives and np.ptp(p) > 1e-12 else float("nan"),
    }


def _risk_probability(model, X: pd.DataFrame) -> np.ndarray:
    classes = np.asarray(model.classes_) if hasattr(model, "classes_") else np.asarray(model[-1].classes_)
    if 1 not in classes:
        return np.zeros(len(X), dtype=float)
    return model.predict_proba(X)[:, int(np.where(classes == 1)[0][0])]


def train_and_evaluate(data: pd.DataFrame, output_dir: Path) -> dict:
    """Compare on validation, refit winner on train+validation, test once."""
    validate_splits(data)
    missing = set(FEATURE_COLUMNS + [TARGET, "customer_id", "snapshot_date", "split"]) - set(data.columns)
    if missing:
        raise ValueError(f"Missing modelling columns: {sorted(missing)}")

    train = data.loc[data["split"] == "train"].copy()
    val = data.loc[data["split"] == "validation"].copy()
    test = data.loc[data["split"] == "test"].copy()
    if train[TARGET].nunique() != 2:
        raise ValueError("Training set must contain both churn classes")
    if val[TARGET].nunique() != 2 or test[TARGET].nunique() != 2:
        raise ValueError("Validation and test need both classes for ROC-AUC")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = []
    candidates = make_estimators()
    for name, (features, estimator) in candidates.items():
        fitted = clone(estimator).fit(train[features], train[TARGET].astype(int))
        probs = _risk_probability(fitted, val[features])
        report.append({"model": name, **metrics_at_top_decile(val[TARGET], probs)})

    leaderboard = pd.DataFrame(report).sort_values(
        ["average_precision", "roc_auc"], ascending=False
    ).reset_index(drop=True)
    leaderboard.to_csv(output_dir / "validation_leaderboard.csv", index=False)

    # Do not automatically choose a constant baseline for deployment.
    real_models = leaderboard.loc[leaderboard["model"] != "majority_baseline"]
    chosen = str(real_models.iloc[0]["model"])
    selected_features, estimator = candidates[chosen]

    trainval = pd.concat([train, val], ignore_index=True)
    final_model = clone(estimator).fit(trainval[selected_features], trainval[TARGET].astype(int))
    test_prob = _risk_probability(final_model, test[selected_features])
    test_scores = metrics_at_top_decile(test[TARGET], test_prob)
    scored = test[["customer_id", "snapshot_date", TARGET]].copy()
    scored["risk_probability"] = test_prob
    scored.to_csv(output_dir / "test_predictions.csv", index=False)

    per_snapshot = []
    for date, group in scored.groupby("snapshot_date"):
        per_snapshot.append({"snapshot_date": str(pd.Timestamp(date).date()), **metrics_at_top_decile(group[TARGET], group["risk_probability"])})
    pd.DataFrame(per_snapshot).to_csv(output_dir / "test_by_snapshot.csv", index=False)

    # Save the required feature list with the model to avoid wrong feature order.
    joblib.dump({"pipeline": final_model, "features": selected_features}, output_dir / "churn_model.joblib")
    summary = {
        "selected_model": chosen,
        "selected_using": "validation_average_precision",
        "final_fit": "train_plus_validation",
        "test_evaluated_once": True,
        "features": selected_features,
        "test_metrics": test_scores,
        "split_row_counts": data.groupby("split").size().astype(int).to_dict(),
        "split_churn_rates": data.groupby("split")[TARGET].mean().astype(float).to_dict(),
    }
    with (output_dir / "test_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
    return summary
