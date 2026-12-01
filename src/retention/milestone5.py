"""Milestone 5: leakage-conscious calibration, risk auditing, value scenarios.

Assumes the feature schema and fixed chronological split from Milestone 4.
Calibration is fitted on validation ONLY using a forest fitted on train ONLY.
Neither test labels nor future transaction outcomes are used to fit anything.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from retention.churn_features import FEATURE_COLUMNS
from retention.churn_models import make_estimators, validate_splits

TARGET = "churn_90d"
EPS = 1e-6


def validate_data(data: pd.DataFrame) -> None:
    required = set(FEATURE_COLUMNS + [TARGET, "customer_id", "snapshot_date", "split"])
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    validate_splits(data)
    if data.duplicated(["customer_id", "snapshot_date"]).any():
        raise ValueError("Duplicate customer/snapshot pair")
    if data[FEATURE_COLUMNS].isna().any().any():
        raise ValueError("Missing predictor values")
    if not np.isfinite(data[FEATURE_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite predictor values")
    for name in ("train", "validation", "test"):
        y = data.loc[data["split"].eq(name), TARGET]
        if set(y.dropna().unique()) != {0, 1} or y.isna().any():
            raise ValueError(f"Invalid or single-class target for {name}")


def prob_for_positive(model, X: pd.DataFrame) -> np.ndarray:
    classes = np.asarray(model.classes_)
    where = np.flatnonzero(classes == 1)
    if len(where) != 1:
        raise ValueError("Model must have positive class 1")
    p = model.predict_proba(X)[:, int(where[0])]
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid predicted probability")
    return p


def logit_probability(prob: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(prob, dtype=float), EPS, 1 - EPS)
    if not np.isfinite(p).all():
        raise ValueError("Probabilities must be finite")
    return np.log(p / (1 - p)).reshape(-1, 1)


@dataclass
class CalibratedRiskModel:
    """Transparent fitted model: train-only base, validation-only calibrator."""
    base_model: object
    calibrator: object
    features: list[str]

    def predict_raw(self, df: pd.DataFrame) -> np.ndarray:
        return prob_for_positive(self.base_model, df[self.features])

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        raw = self.predict_raw(df)
        return self.calibrator.predict_proba(logit_probability(raw))

    def risk_probability(self, df: pd.DataFrame) -> np.ndarray:
        return self.predict_proba(df)[:, 1]


def fit_calibrated_forest(data: pd.DataFrame) -> CalibratedRiskModel:
    """Fit a frozen forest and a pre-specified sigmoid-on-logit calibrator.

    Uses validation labels for the calibration mapping, not forest fitting.
    The RF model was selected using validation in Milestone 4: acknowledge
    that reuse as a model-selection caveat in the report.
    """
    validate_data(data)
    training = data.loc[data["split"] == "train"]
    calibration = data.loc[data["split"] == "validation"]
    features, estimator = make_estimators()["random_forest"]
    features = list(features)
    forest = clone(estimator).fit(training[features], training[TARGET].astype(int))
    scores = prob_for_positive(forest, calibration[features])
    # Fixed, documented sigmoid/Platt-style mapping; no test-based tuning.
    calibrator = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000)
    calibrator.fit(logit_probability(scores), calibration[TARGET].astype(int))
    return CalibratedRiskModel(forest, calibrator, features)


def score_split(data: pd.DataFrame, model: CalibratedRiskModel, split: str) -> pd.DataFrame:
    part = data.loc[data["split"] == split].copy()
    if part.empty:
        raise ValueError(f"No rows for split {split}")
    part["raw_probability"] = model.predict_raw(part)
    part["risk_probability"] = model.risk_probability(part)
    return part


def evaluation_metrics(y_true, probabilities) -> dict:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if not len(y) or len(y) != len(p):
        raise ValueError("Invalid metric inputs")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Probabilities must be finite and between 0 and 1")
    result = {
        "n": int(len(y)),
        "observed_rate": float(y.mean()),
        "mean_predicted_risk": float(p.mean()),
        "calibration_gap_pp": float(100 * (p.mean() - y.mean())),
        "brier_score": float(brier_score_loss(y, p)),
        "average_precision": float(average_precision_score(y, p)) if y.sum() else None,
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
    }
    return result


def reliability_table(df: pd.DataFrame, probability_col: str, bins: int = 10) -> pd.DataFrame:
    """Equal-count bins; evaluated only on a labelled diagnostic split."""
    if bins < 2 or not len(df):
        raise ValueError("Need data and >=2 reliability bins")
    ordered = df.sort_values([probability_col, "customer_id", "snapshot_date"], kind="stable").copy()
    ordered["bin"] = (np.arange(len(ordered)) * bins // len(ordered)) + 1
    return (ordered.groupby("bin", as_index=False)
            .agg(n=(TARGET, "size"), observed_rate=(TARGET, "mean"),
                 mean_predicted_risk=(probability_col, "mean")))


def assign_risk_deciles(scored: pd.DataFrame, probability_col: str = "risk_probability") -> pd.DataFrame:
    """Within each snapshot, decile 1 means highest risk (rank, no labels)."""
    required = {"snapshot_date", "customer_id", probability_col}
    if not required.issubset(scored.columns):
        raise ValueError(f"Missing required risk columns: {sorted(required - set(scored.columns))}")
    result = scored.copy()
    if result.duplicated(["customer_id", "snapshot_date"]).any():
        raise ValueError("Duplicate customer/snapshot records")
    if result[probability_col].isna().any():
        raise ValueError("Missing risk probabilities")
    if not result[probability_col].between(0, 1).all():
        raise ValueError("Probabilities outside [0, 1]")
    result["risk_decile"] = 0
    for _, indices in result.groupby("snapshot_date").groups.items():
        ordered = result.loc[indices].sort_values(
            [probability_col, "customer_id"], ascending=[False, True], kind="stable"
        )
        deciles = (np.arange(len(ordered)) * 10 // len(ordered) + 1).clip(1, 10)
        result.loc[ordered.index, "risk_decile"] = deciles
    result["risk_band"] = np.select(
        [result["risk_decile"].eq(1), result["risk_decile"].isin([2, 3])],
        ["Highest 10%", "Next 20%"], default="Remaining 70%"
    )
    return result


def risk_decile_table(scored: pd.DataFrame) -> pd.DataFrame:
    data = assign_risk_deciles(scored)
    if TARGET not in data:
        raise ValueError("Observed labels required for diagnostic risk table")
    return (data.groupby(["snapshot_date", "risk_decile"], as_index=False)
            .agg(n=(TARGET, "size"), actual_inactivity_rate=(TARGET, "mean"),
                 mean_predicted_risk=("risk_probability", "mean")))


def scenario_table(
    scored: pd.DataFrame,
    *,
    value_cap: float,
    contact_cost: float = 1.50,
    gross_margin: float = 0.30,
    relative_prevention_rate: float = 0.10,
    target_fraction: float = 0.10,
) -> pd.DataFrame:
    """COUNTERFACTUAL ASSUMPTION ONLY, not estimated treatment effect.

    Expected scenario net: sum(P(inactivity)*assumed prevention fraction*
    one-order-value-proxy*assumed gross margin) - contacts*per-contact cost.
    Reports per snapshot; never sums repeated customers across months.
    """
    if not (0 < target_fraction <= 1 and 0 <= gross_margin <= 1
            and 0 <= relative_prevention_rate <= 1
            and np.isfinite(value_cap) and value_cap > 0
            and np.isfinite(contact_cost) and contact_cost >= 0):
        raise ValueError("Invalid or out-of-range scenario assumptions")
    if "avg_order_value_180d" not in scored.columns:
        raise ValueError("Missing avg_order_value_180d")
    data = scored.copy()
    if data["avg_order_value_180d"].isna().any() or (data["avg_order_value_180d"] < 0).any():
        raise ValueError("Invalid value proxy")
    rows = []
    for snapshot, group in data.groupby("snapshot_date"):
        ordered = group.sort_values(["risk_probability", "customer_id"], ascending=[False, True])
        n = max(1, math.ceil(target_fraction * len(ordered)))
        targets = ordered.head(n)
        proxy = targets["avg_order_value_180d"].clip(lower=0, upper=value_cap)
        estimated_prevented = float((targets["risk_probability"] * relative_prevention_rate).sum())
        gross_benefit = float((targets["risk_probability"] * relative_prevention_rate * proxy * gross_margin).sum())
        total_cost = float(n * contact_cost)
        rows.append({
            "snapshot_date": str(pd.Timestamp(snapshot).date()),
            "eligible_customers": len(group),
            "contacts": n,
            "mean_target_risk": float(targets["risk_probability"].mean()),
            "assumed_prevention_rate": relative_prevention_rate,
            "contact_cost_gbp": contact_cost,
            "assumed_gross_margin": gross_margin,
            "value_cap_gbp": value_cap,
            "expected_prevented_inactivities": estimated_prevented,
            "scenario_gross_benefit_gbp": gross_benefit,
            "scenario_contact_cost_gbp": total_cost,
            "scenario_net_value_gbp": gross_benefit - total_cost,
        })
    return pd.DataFrame(rows)


def scenario_sensitivity(scored: pd.DataFrame, value_cap: float) -> pd.DataFrame:
    outputs = []
    for effectiveness in (0.0, 0.05, 0.10, 0.20):
        for cost in (1.50, 5.00):
            df = scenario_table(
                scored, value_cap=value_cap,
                relative_prevention_rate=effectiveness, contact_cost=cost,
            )
            outputs.append(df)
    return pd.concat(outputs, ignore_index=True)


def bootstrap_customer_metrics(scored: pd.DataFrame, *, n_boot: int = 200, seed: int = 42) -> pd.DataFrame:
    """Cluster bootstrap: resample customers, preserving their snapshot rows.

    This is implemented with integer positions rather than thousands of
    DataFrame concatenations to keep a multi-million-row workflow practical.
    """
    if n_boot <= 0:
        raise ValueError("n_boot must be positive")
    if scored.empty:
        raise ValueError("No customer records")
    positions = scored.groupby("customer_id", sort=True).indices
    groups = [np.asarray(x, dtype=int) for x in positions.values()]
    y = scored[TARGET].to_numpy(dtype=int)
    raw = scored["raw_probability"].to_numpy(dtype=float)
    cal = scored["risk_probability"].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(n_boot):
        sampled_groups = rng.integers(0, len(groups), len(groups))
        index = np.concatenate([groups[i] for i in sampled_groups])
        for kind, prob in [("raw", raw), ("calibrated", cal)]:
            m = evaluation_metrics(y[index], prob[index])
            rows.append({"bootstrap": b, "variant": kind, **m})
    return pd.DataFrame(rows)

def bootstrap_interval_table(bootstrap: pd.DataFrame) -> pd.DataFrame:
    metrics = ["average_precision", "roc_auc", "brier_score", "calibration_gap_pp"]
    rows = []
    for variant, group in bootstrap.groupby("variant"):
        for metric in metrics:
            vals = pd.to_numeric(group[metric], errors="coerce").dropna()
            rows.append({"variant": variant, "metric": metric,
                         "ci_2_5": float(vals.quantile(0.025)),
                         "ci_97_5": float(vals.quantile(0.975))})
    return pd.DataFrame(rows)
