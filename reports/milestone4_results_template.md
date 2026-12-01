# Milestone 4 — Predictive modelling findings

> Complete only after running `build_churn_dataset.py` and `train_churn_models.py` on the **corrected local PostgreSQL** database. Do not use synthetic smoke-test scores in the portfolio or CV.

## Data and target

- Source: deduplicated customer purchase invoices in PostgreSQL.
- Prediction dates: June 2010 – September 2011, at the explicitly enumerated train/validation/test snapshots.
- Target: no purchase in the next 90 days among previously active customers.
- Eligibility: one or more purchases in the prior 90 days.
- Features: past 180 days of purchasing, plus first-observed tenure; computed strictly before each snapshot.

## Customer-snapshot population

Copy the output of `build_churn_dataset.py` here:

| Partition | Rows | Unique customers | Churn rate |
|---|---:|---:|---:|
| Train | TODO | TODO | TODO |
| Validation | TODO | TODO | TODO |
| Test | TODO | TODO | TODO |

## Validation model comparison

Summarise `reports/milestone4/validation_leaderboard.csv`:

| Model | Average precision | ROC-AUC | Brier score | Precision @ highest-risk 10% |
|---|---:|---:|---:|---:|
| Majority baseline | TODO | TODO | TODO | TODO |
| Recency-only logistic | TODO | TODO | TODO | TODO |
| Full logistic regression | TODO | TODO | TODO | TODO |
| Random forest | TODO | TODO | TODO | TODO |
| Gradient boosting | TODO | TODO | TODO | TODO |

**Selected model:** TODO. Selected **using validation average precision only**. Do not use the held-out test set to make repeated model choices.

## Final held-out test

Copy figures from `reports/milestone4/test_metrics.json`, then examine `test_by_snapshot.csv` for temporal stability.

- Average precision: TODO
- ROC-AUC: TODO
- Brier score: TODO
- Precision among highest-risk 10%: TODO
- Recall among highest-risk 10%: TODO
- Prevalence of 90-day inactivity: TODO

Discuss whether model discrimination exceeds the prevalence-only and recency-only baselines and whether the model is useful at a practical targeting budget.

## Data integrity and failure modes

- SQL preflight: TODO (paste key results)
- Invoice-key reuse check: TODO
- Any class-imbalance or distribution drift: TODO
- Differences in test performance between August and September snapshots: TODO
- Large purchasers, unusual product codes, anonymous customers and returns remain limitations requiring sensitivity analysis.

## Conclusion and next steps

Do not claim campaign uplift or causal retention impact. The target is observed inactivity, not proven permanent churn. Milestone 5 will add calibration, explainability, subgroup errors and cost-based targeting simulation.
