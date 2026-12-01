# Milestone 4 — Historical 90-Day Inactivity Prediction

**Project:** Customer Retention Intelligence (UCI Online Retail II)  
**Status:** Model training and initial evaluation completed; calibration and robustness work carried into Milestone 5  
**Evaluation cutoff:** The held-out test consists of 1 August and 1 September 2011 prediction snapshots.  
**Target:** `churn_90d = 1` if an eligible customer makes no qualifying purchase during the next 90 days. This is *inactivity*, not proof of permanent churn.

## 1. Data preparation and evaluation protocol

- Cleaning and exploratory analysis were completed previously, including identifying and correcting duplicate transaction records across overlapping source worksheets.
- Source dataset for this milestone: invoice-level histories derived from `customer_purchases`; script output reported **36,969 validated invoice events** across the available source period.
- Historical customer snapshots: **25,658** examples. A customer can contribute examples at multiple dates, so rows are **not independent customers**.
- Features: `recency_days`, `tenure_days`, `frequency_30d`, `frequency_90d`, `frequency_180d`, `spend_30d`, `spend_90d`, `spend_180d`, `avg_order_value_180d`, `max_order_value_180d`, `active_months_180d`.
- Splits by snapshot date with outcome-window purges: **training** June 2010–January 2011; **validation** April–May 2011; **held-out test** August–September 2011. Intervening snapshot months excluded from model fitting/evaluation, but still usable as transaction history.
- Model selected on **validation Average Precision**, then refitted on training plus validation, and evaluated once on the test partition according to `test_metrics.json`. This is supported by the metadata and console output; an independent code review would be required to confirm all feature/time-window implementation details.
- All **28 repository tests passed**, as reported in the local pytest output.

| Split | Examples | Positive inactivity examples | Inactivity prevalence |
|---|---:|---:|---:|
| Training | 18,043 | 8,188 | 45.38% |
| Validation | 3,667 | 1,507 | 41.10% |
| Test | 3,948 | 1,350 | 34.19% |
| **All** | **25,658** | **11,045** | **43.05%** |

The decline in inactivity prevalence across partitions means probability calibration and time-dependent performance deserve special scrutiny.

## 2. Validation model comparison

| Model | Average Precision | ROC-AUC | Brier score (lower better) | Precision @ top 10% |
|---|---:|---:|---:|---:|
| Random Forest | **0.622053** | **0.745126** | 0.201256 | 68.39% |
| Full Logistic Regression | 0.621848 | 0.744884 | **0.199937** | **71.12%** |
| Gradient Boosting | 0.621021 | 0.743225 | 0.201939 | 67.85% |
| Recency-only Logistic Regression | 0.486536 | 0.590173 | 0.238060 | 53.13% |
| Constant majority baseline | 0.410963 | 0.500000 | 0.243908 | Not meaningful |

**Interpretation:** The Random Forest's Average Precision advantage over full Logistic Regression is only **0.000206** (about two ten-thousandths). Logistic Regression has a slightly better Brier score and notably better top-decile precision on validation. Thus the ranking *technically* selects Random Forest under the prechosen primary metric, but the data do **not** establish a meaningful or statistically reliable advantage. Keep Logistic Regression as a strong alternative, especially for interpretability and calibration.

## 3. Held-out test results — selected Random Forest

| Metric | Value |
|---|---:|
| Snapshot examples | 3,948 |
| Unique customers across both test snapshots | 2,304 |
| Positive inactivity labels | 1,350 |
| Inactivity prevalence | 34.19% |
| Average Precision | **0.5370** |
| ROC-AUC | **0.7368** |
| Brier score | **0.1977** |
| Precision at pooled highest-risk 10% | **57.97%** |
| Recall at pooled highest-risk 10% | **16.96%** |
| Mean predicted probability | **41.61%** |

Sorting all 3,948 test records by predicted risk, the 395 highest-risk records contain **229 observed inactivity outcomes**: `229 / 395 = 57.97%`. This is **1.70×** the overall test prevalence of **34.19%**. It is evidence of discriminatory *risk ranking*, not evidence that outreach would reduce churn.

The model's Average Precision exceeds the constant/non-informative ranking reference (the test prevalence, approximately 0.342). The observed Brier score of 0.1977 is below a fixed-probability baseline using the **training** inactivity prevalence (approximately 0.2375), but this does not remove the need to assess calibration.

### Performance by test snapshot

| Snapshot | Examples | Inactivity prevalence | AP | ROC-AUC | Brier | P@10% |
|---|---:|---:|---:|---:|---:|---:|
| 2011-08-01 | 2,025 | 36.40% | 0.5625 | 0.7387 | 0.1989 | 62.07% |
| 2011-09-01 | 1,923 | 31.88% | 0.5099 | 0.7343 | 0.1965 | 54.92% |

ROC-AUC is relatively stable across these two test snapshots. Average Precision and P@10% decrease, although the underlying positive-class prevalence also decreases. Two consecutive test months do not establish long-run stability.

## 4. Calibration concern

Across the test examples:

- **Mean predicted risk:** 41.61%.
- **Actual inactivity frequency:** 34.19%.
- **Overprediction in aggregate:** **+7.41 percentage points**.

In the predicted 70–80% risk band, the mean prediction is approximately **73.9%** while observed inactivity is approximately **55.2%**. In the 80–90% band, the corresponding values are approximately **83.8%** and **63.9%**. These are unadjusted descriptive groups; some extreme-risk bins have relatively few observations.

The model ranks customers better than simple baselines but its scores should not yet be presented as reliable *absolute probabilities*. The drop in label prevalence between training (45.38%) and test (34.19%) could be one contributing factor; it is not proof of the cause. Inspect reliability diagrams and apply calibration only on an appropriate held-out calibration period, **not** using the reported test outcomes to fit the calibrator.

![Observed versus predicted risk by probability band](figures/test_calibration.png)

## 5. Outstanding methodological checks

1. **Invoice source reconciliation:** 36,969 validated invoice events across the source period versus 36,191 at the 1 December 2011 EDA snapshot is *plausibly* explained by purchases after that cutoff, but confirm with a date-scoped SQL query before treating the difference as reconciled.
2. **Time boundaries:** Review the feature-builder implementation so no future purchase or future-derived label information enters predictors, and ensure each 90-day label has a complete observation window.
3. **Repeated customers:** The 3,948 test records represent 2,304 unique customers. If calculating confidence intervals, resample by customer (not independently by row), and report performance by snapshot as well.
4. **Model selection:** Preserve the original test partition as a single-use assessment. Any model-family or calibration choices suggested by test diagnostics should be validated on a new chronological holdout or rolling-origin evaluation; don't repeatedly tune on the same test labels.
5. **Source-data decisions:** Retain the documented positive-purchase definition, special-code policy, and duplicate sensitivity assumptions when explaining what 'inactivity' means.
6. **Risk operationalisation:** Precision among the highest-risk observations does not demonstrate causal campaign uplift. A real retention intervention would need a randomised controlled experiment or appropriately designed causal analysis.

## 6. Recommended next stage: Milestone 5

- Explain the selected model's behaviour with permutation importance and SHAP, while checking correlated feature effects.
- Examine calibration-in-the-large and a reliability curve on a chronological validation period. Compare calibration alternatives without contaminating the final test.
- Report risk deciles, lift and precision/recall under a fixed customer-contact budget at each snapshot.
- Include clearly labelled *scenario* analyses of intervention cost, offer effectiveness and expected value—not claimed realised revenue improvements.
- Consider an independent repeat-run temporal evaluation and uncertainty intervals clustered by customer.

## 7. Reproducibility and provenance

Source artifacts reviewed: `validation_leaderboard.csv`, `test_predictions.csv`, `test_by_snapshot.csv`, and `test_metrics.json`, plus the user's PyCharm console output. The `churn_model.joblib` binary was **not deserialised** in this review. The `scripts/validate_milestone4.py` script independently recomputes metrics from exported probabilities and labels.

**Suggested resume phrasing:** “Built a leakage-aware customer-inactivity prediction pipeline across 25,658 historical customer snapshots; achieved 0.737 ROC-AUC and 0.537 Average Precision on held-out time periods, with 1.70× risk enrichment in the highest-scored 10%.” Keep probability-calibration caveats in the portfolio report.
