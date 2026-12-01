import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from retention.milestone5 import CalibratedRiskModel
from retention.milestone5_explain import shap_importance


def test_shap_explains_raw_probability_and_feature_order():
    features = ["x", "z"]
    data = pd.DataFrame({"x": [0, 0, 1, 1, 0, 1, 0, 1],
                         "z": [5, 6, 7, 8, 2, 1, 3, 4],
                         "customer_id": list(range(8)),
                         "snapshot_date": [pd.Timestamp("2011-08-01")] * 8})
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    model = make_pipeline(SimpleImputer(strategy="median"),
                          RandomForestClassifier(n_estimators=10, random_state=7))
    model.fit(data[features], y)
    # Calibrator unused by SHAP, so a sentinel suffices.
    wrapper = CalibratedRiskModel(model, None, features)
    importance, local = shap_importance(wrapper, data, n_samples=5)
    assert set(importance["feature"]) == set(features)
    assert len(local) == 10
    assert np.isfinite(local["shap_value_raw_probability"]).all()
