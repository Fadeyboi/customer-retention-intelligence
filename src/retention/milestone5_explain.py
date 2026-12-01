"""Explain the *uncalibrated train-only forest* using SHAP.

Interpretations are associative predictive contributions, not causal effects.
The external sigmoid calibration mapping changes the final probability scale;
these explanations do NOT directly add up to calibrated probabilities.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def shap_importance(model, test: pd.DataFrame, *, n_samples: int = 120, seed: int = 42):
    import shap

    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    sample = test.sample(n=min(n_samples, len(test)), random_state=seed).copy()
    features = model.features
    # Reuse fitted preprocessing exactly as the RF sees it.
    prep = model.base_model[:-1]
    forest = model.base_model[-1]
    numeric = prep.transform(sample[features])
    numeric = np.asarray(numeric, dtype=float)
    explainer = shap.TreeExplainer(forest, model_output="raw")
    raw = explainer.shap_values(numeric)
    if isinstance(raw, list):
        values = np.asarray(raw[1])
        base = float(np.asarray(explainer.expected_value)[1])
    else:
        values = np.asarray(raw)
        if values.ndim == 3:
            values = values[:, :, 1]
            base = float(np.asarray(explainer.expected_value)[1])
        else:
            base = float(np.asarray(explainer.expected_value).reshape(-1)[-1])
    if values.shape != numeric.shape:
        raise ValueError(f"Unexpected SHAP shape: {values.shape} vs {numeric.shape}")
    predicted = forest.predict_proba(numeric)[:, 1]
    residual = np.max(np.abs((base + values.sum(axis=1)) - predicted))
    if residual > 2e-3:
        raise ValueError(f"SHAP local additivity check failed: {residual}")
    importance = (pd.DataFrame({
        "feature": features,
        "mean_absolute_shap": np.abs(values).mean(axis=0),
        "mean_signed_shap": values.mean(axis=0),
    }).sort_values("mean_absolute_shap", ascending=False))
    # Top 5 features per explained row, signed contributions.
    local_rows = []
    for i, (_, customer) in enumerate(sample.iterrows()):
        for j in np.argsort(-np.abs(values[i]))[:5]:
            local_rows.append({
                "customer_id": customer["customer_id"],
                "snapshot_date": str(pd.Timestamp(customer["snapshot_date"]).date()),
                "feature": features[j],
                "feature_value": float(numeric[i, j]),
                "shap_value_raw_probability": float(values[i, j]),
                "base_raw_probability": base,
                "raw_probability": float(predicted[i]),
            })
    return importance, pd.DataFrame(local_rows)
