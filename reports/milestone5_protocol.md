# Milestone 5 experimental protocol (fixed before rerunning)

- Input: **Milestone 4 `churn_snapshots.parquet`** (25,658 rows expected from the prior run), not the last RFM CSV.
- Class label: `churn_90d = 1` means no qualified purchase during `[snapshot_date, snapshot_date + 90 days)`.
- Eligibility: at least one purchase in the previous 90 days at each historical snapshot.
- Base classifier: same RF configuration from Milestone 4, **retrained only on train** (June 2010–January 2011).
- Calibrator: logistic/sigmoid regression on the **logit of uncalibrated forest probability**, trained only on **validation** (April–May 2011), with fixed regularisation `C=1.0`. This is a Platt-style variant; it is not `CalibratedClassifierCV` and not identical to its default sigmoid mapping.
- Historical test: August–September 2011. It has already been inspected in Milestone 4, so it is an **exploratory follow-up diagnostic, not new unseen confirmatory evidence**.
- The previous Milestone 4 `churn_model.joblib` was refitted on train+validation; it **must not** be reused for validation calibration. Preserve it unchanged as a different fitted artifact.
- Original model selection used the same validation data now used for calibration; mention selection bias. A future, genuinely new holdout period or nested chronological selection/calibration is needed for a stronger deployment claim.
- Metrics: test AP, ROC-AUC, Brier, calibration-in-the-large, reliability diagram, per-month risk deciles; customer-cluster bootstrap intervals are exploratory.
- Explainability: SHAP on a reproducible test subset, explaining **base forest probabilities**. The nonlinear calibration transform is not SHAP-explained. Predictive associations are not causal explanations.
- Risk groups: snapshot-specific top 10%, next 20%, remaining 70% assigned without labels.
- Campaign simulation: illustrative only. Assume one average order is saved for a prevented inactivity event, cap order value using the **training** 95th percentile, margin 30%, targeting top 10%, 0%/5%/10%/20% relative prevention rates and £1.50/£5 contact costs. **Actual intervention effectiveness and LTV are unknown**. Evaluate monthly snapshots separately; people can reappear in multiple months.
- Do not use test labels to select calibration method, model hyperparameters, SHAP samples, risk threshold, or campaign economics assumptions.
- Windows specifics: From project root in PowerShell, set `$env:PYTHONPATH = "src"` and run the commands in README.
