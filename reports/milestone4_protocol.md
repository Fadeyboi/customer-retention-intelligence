# Milestone 4 — Customer inactivity modelling protocol

## Modelling objective

Estimate probability that a previously active identified customer makes **no qualifying positive-value purchase** in the 90 days after a prediction date. This is future purchasing inactivity, **not** confirmed subscription cancellation or permanent churn.

## Source and eligibility

- Source: deduplicated `customer_purchases` in PostgreSQL, following Milestone 3 adjustments.
- Aggregation: distinct `(customer_id, invoice_no)` events, with a single event date and total positive purchase value; invoice-key reuse must be checked.
- Eligible customer: at least one qualifying invoice in `[snapshot - 90 days, snapshot)`.
- Feature history: invoices with event dates in `[snapshot - 180 days, snapshot)`; customer first-seen date uses historical records only.
- Outcome: `1` if no qualifying invoice in `[snapshot, snapshot + 90 days)`; `0` if any.
- Both intervals are half-open to avoid boundary ambiguity.
- We check full history/label coverage against dataset dates; snapshots only begin June 2010 and end September 2011.

## Temporal evaluation plan

| Partition | Snapshot dates | Purpose |
|---|---|---|
| Train | June 2010 – January 2011 | Fit candidates |
| Gap | February – March 2011 | Prevent overlap with train labels |
| Validation | April – May 2011 | Compare candidate models by average precision |
| Gap | June – July 2011 | Prevent overlap with validation labels |
| Test | August – September 2011 | Once-only final evaluation |

Purchase histories from the gap months remain available to form features at later snapshots. A customer may appear in multiple months; the split tests generalisation to future time periods, **not** unseen individuals. Customer rows are not statistically independent. Outcomes for the most recent snapshot end before the dataset ends on 9 December 2011.

## Features

Recency, tenure since first observed purchase, invoice counts over 30/90/180 days, gross positive spend over 30/90/180 days, average and maximum invoice value over 180 days, and unique active months in 180 days. No source-sheet identifiers, customer IDs, future labels, or post-snapshot purchase information are model predictors.

## Models and evaluation

- Baseline: prevalence-only DummyClassifier, plus recency-only logistic regression.
- Full models: logistic regression, random forest, histogram gradient boosting.
- Validation model selection: average precision (PR-AUC summary), with ROC-AUC as tie-break.
- Final model is refit on train plus validation snapshots, then evaluated **once** on held-out test snapshots.
- Report average precision, ROC-AUC, Brier score, and precision/recall for the highest-risk 10% of examples, both overall and by test snapshot.
- Evaluate calibration and feature explanation more deeply in Milestone 5; refrain from claiming revenue uplift without causal intervention evidence.

## Risks and limitations

- Customer eligibility may create selection bias; the model is not intended for already-lapsed customers.
- Repeated customers and limited test months make uncertainty analysis essential in the next milestone.
- Missing IDs exclude anonymous transactions.
- Purchase value is gross positive value, not net revenue adjusted for returns and charges.
- Special stock codes and wholesale behaviour may influence predictions. Record sensitivity analyses.
- The "last observed" cutoff does not establish full customer tenure or future churn beyond the dataset.
- Validate no source invoice keys are reused across widely separated dates.

## Reproducibility

Run `python -m pytest tests/ -v`, `python scripts/build_churn_dataset.py`, and `python scripts/train_churn_models.py` from the existing repository with `PYTHONPATH=src`, after the SQL preflight checks pass. Save Python/package versions and the model selection/evaluation outputs.
