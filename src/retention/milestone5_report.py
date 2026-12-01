"""Report and plotting helpers for Milestone 5."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from retention.milestone5 import reliability_table


def make_plots(test: pd.DataFrame, importance: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfect calibration")
    for col, label in [("raw_probability", "Train-only forest"),
                       ("risk_probability", "Validation-calibrated forest")]:
        curve = reliability_table(test, col)
        ax.plot(curve["mean_predicted_risk"], curve["observed_rate"], "o-", label=label)
    ax.set(xlabel="Mean predicted inactivity probability", ylabel="Observed inactivity rate",
           title="Out-of-time calibration: August–September 2011", xlim=(0, 1), ylim=(0, 1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "calibration_comparison.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    deciles = test.groupby("risk_decile", as_index=False).agg(
        actual_inactivity_rate=("churn_90d", "mean"),
        predicted_risk=("risk_probability", "mean"),
    )
    ax.bar(deciles["risk_decile"], deciles["actual_inactivity_rate"], alpha=0.65,
           label="Observed inactivity")
    ax.plot(deciles["risk_decile"], deciles["predicted_risk"], "o-", color="black",
            label="Mean predicted risk")
    ax.set(xlabel="Risk decile (1 = highest predicted risk)", ylabel="Rate",
           title="Risk ranking and observed inactivity", xticks=range(1, 11), ylim=(0, 1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "risk_deciles.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    top = importance.head(11).sort_values("mean_absolute_shap")
    ax.barh(top["feature"], top["mean_absolute_shap"])
    ax.set(xlabel="Mean |SHAP| (raw forest probability units)",
           title="Global feature importance — train-only forest")
    fig.tight_layout()
    fig.savefig(out_dir / "shap_importance.png", dpi=180)
    plt.close(fig)


def write_report(*, out_dir: Path, raw_metrics: dict, calibrated_metrics: dict,
                 validation_raw: dict, validation_calibrated: dict,
                 risk_deciles: pd.DataFrame, scenarios: pd.DataFrame,
                 importance: pd.DataFrame, ci: pd.DataFrame,
                 n_test_customers: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    def val(x):
        return f"{x:.4f}" if x is not None else "N/A"
    top = risk_deciles.loc[risk_deciles["risk_decile"] == 1]
    top_n = int(top["n"].sum())
    top_rate = float((top["actual_inactivity_rate"] * top["n"]).sum() / top_n)
    top_features = ", ".join(importance.head(5)["feature"].tolist())
    scenario = scenarios.loc[
        (scenarios["assumed_prevention_rate"] == 0.10)
        & (scenarios["contact_cost_gbp"] == 1.50)
    ]
    scenario_lines = "\n".join(
        f"| {r.snapshot_date} | {int(r.contacts)} | £{r.scenario_net_value_gbp:,.2f} |"
        for r in scenario.itertuples(index=False)
    )
    report = f"""# Milestone 5 — Explainability, Calibration & Retention Scenarios

**Status:** Exploratory post-Milestone-4 analysis. The August–September test outcomes
were previously examined in Milestone 4; this is **not** a newly untouched test set.

## 1. Methods and provenance

- **Outcome:** No qualifying repeat purchase over the next 90 days (not permanent churn).
- **Feature source:** `data/processed/churn_snapshots.parquet` from Milestone 4.
- **Base model:** The same Random Forest **hyperparameters** selected in Milestone 4,
  refitted exclusively to June 2010–January 2011 training snapshots.
- **Probability calibration:** A pre-specified logistic sigmoid on the log-odds of
  forest predictions, fitted only to April–May 2011 validation labels.
- **Test diagnostics:** August–September 2011 (3,948 customer-snapshot records;
  {n_test_customers:,} distinct customers). The base model here differs from the
  Milestone 4 train+validation refit. Do **not** compare these numbers as though
  calibration were the only change.
- **Leakage controls:** The base forest does not fit on validation/test labels.
  The calibrator does not fit on test labels. Historical features are calculated
  only before each prediction snapshot. Cohort labels are constructed after it.
- **Limitation:** The Random Forest was originally selected using the same
  validation period later used for calibration. This modest reuse creates
  potential selection bias. An additional future time period or a fully nested
  calibration design would be needed for an independent confirmatory analysis.

## 2. Probability and discrimination diagnostics

| Metric | Raw train-only forest | Calibrated train-only forest |
|---|---:|---:|
| Test ROC-AUC | {val(raw_metrics['roc_auc'])} | {val(calibrated_metrics['roc_auc'])} |
| Test Average Precision | {val(raw_metrics['average_precision'])} | {val(calibrated_metrics['average_precision'])} |
| Test Brier score (lower better) | {val(raw_metrics['brier_score'])} | {val(calibrated_metrics['brier_score'])} |
| Test mean prediction | {raw_metrics['mean_predicted_risk']:.2%} | {calibrated_metrics['mean_predicted_risk']:.2%} |
| Test observed inactivity | {raw_metrics['observed_rate']:.2%} | {calibrated_metrics['observed_rate']:.2%} |
| Calibration-in-the-large gap | {raw_metrics['calibration_gap_pp']:+.2f} pp | {calibrated_metrics['calibration_gap_pp']:+.2f} pp |

**Validation (in-sample for the calibration mapping; optimistic):** raw Brier
{validation_raw['brier_score']:.4f}, calibrated Brier {validation_calibrated['brier_score']:.4f}.
An overall mean prediction gap alone does not prove the model is fully calibrated.
Assess the reliability diagram and per-bin calibration error as well.

![Out-of-time calibration](figures/calibration_comparison.png)

## 3. Targeting / risk segmentation

Customers are ranked within each historical snapshot into ten roughly equal
risk deciles. Decile 1 is the highest-risk 10% and is defined **without labels**.
Across the held-out snapshots, observed inactivity in the top decile is
**{top_rate:.2%}**, versus the overall test rate of
**{calibrated_metrics['observed_rate']:.2%}**. Relative enrichment is
**{top_rate / calibrated_metrics['observed_rate']:.2f}×**.

![Risk deciles](figures/risk_deciles.png)

Interpret the test observations cautiously: customers may occur in both months,
so the customer-snapshot records are not statistically independent.
Cluster bootstrap results are provided in `cluster_bootstrap_intervals.csv`.

## 4. SHAP explanations

Global highest-contribution features for the **uncalibrated train-only forest**:
**{top_features}**.

![SHAP importance](figures/shap_importance.png)

`shap_local_examples.csv` contains signed top-feature contributions for a
reproducible sample of customers. Values explain raw Random Forest
probabilities, **not** the post-calibration probabilities, and **not** causal
impacts of customer behaviour. Use these explanations to describe how the
model forms predictions; do not claim that changing a feature changes churn.

## 5. Illustrative campaign economics (not an estimated causal effect)

- Target the highest 10% within each test-month snapshot.
- Contact cost: £1.50 per targeted customer in the central scenario.
- Assume gross margin is 30%.
- Assume the offer prevents inactivity for **10% of customers who otherwise
  would have become inactive** (an assumed relative prevention rate, not a
  measurement from an A/B test).
- Use one historical average order value as a **proxy** for an avoided lost order;
  cap that proxy at the 95th percentile of **training** customer-snapshot
  values. This is **not** expected customer lifetime value.
- Monthly snapshots are reported separately because many customers appear in
  more than one month; do not sum them into a single campaign ROI.

| Snapshot | Contacts | Illustrative net scenario value |
|---|---:|---:|
{scenario_lines}

Sensitivity analyses (prevention rates 0%, 5%, 10%, 20%; contact costs £1.50
and £5) are provided in `campaign_sensitivity.csv`. The zero-effect scenario
should always be negative after contact costs. **No observed financial uplift
or treatment effect has been established.** Future A/B testing would be
necessary to measure actual campaign effectiveness.

## 6. Uncertainty and limitations

- We supply exploratory 95% percentile intervals from resampling customers
  (not independent snapshot rows). They do not account for all temporal or
  selection uncertainty.
- This dataset is historical, includes wholesale customers, and lacks observed
  campaign treatments, contribution margin, true lifetime value and verified
  permanent churn events.
- SHAP and importance values are descriptive, not intervention effects.
- The original Milestone 4 artefact used a different fit policy (train+validation);
  it is preserved unchanged for comparisons.

## 7. Milestone 6 handover

Build the Streamlit dashboard from `test_risk_scored.csv` and the summaries.
Use `calibrated_risk_model.joblib` for scoring when the historical feature
schema matches. Do not treat a historical test label as available to a live
prediction. For a genuine production pipeline, build fresh features from
transactions only up to the scoring date, and monitor drift and calibration.
"""
    (out_dir / "milestone5_results.md").write_text(report, encoding="utf-8")
