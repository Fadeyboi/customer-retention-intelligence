# Retail Customer Intelligence

**Retention Analytics & Predictive Risk** — an end-to-end retail data science portfolio project combining data-quality engineering, RFM segmentation, cohort retention, time-aware inactivity prediction, explainability and a nine-page Streamlit dashboard.

[GitHub repository](https://github.com/Fadeyboi/customer-retention-intelligence) · [UCI Online Retail II dataset](https://archive.ics.uci.edu/dataset/502/online+retail+ii) · [Deployment guide](docs/DEPLOY_GITHUB.md)

> **Historical research demonstration.** All observations come from 2009–2011, not live commerce. The public dashboard combines validated **aggregate** statistics with **fictional individual customer examples**. Inactivity is not permanent churn. Campaign economics are hypothetical, not measured financial results.

## Project results

| Measure | Corrected historical finding |
|---|---:|
| Original transaction rows examined | 1,067,371 |
| Customers in descriptive RFM analysis | 5,850 |
| Qualifying customer–invoice events before 1 December 2011 | 36,191 |
| Gross positive purchase value (not net revenue) | £16,857,595.81 |
| Previously overcounted positive purchases corrected | £310,656.37 |
| Historical customer-snapshot examples for modelling | 25,658 |
| Later test-window customer snapshots | 3,948 (2,304 unique customers) |
| Exploratory ROC-AUC, train-only calibrated Random Forest | 0.7351 |
| Exploratory Average Precision | 0.5443 |
| Brier score, raw forest → sigmoid calibrated | 0.2068 → 0.1980 |
| Observed 90-day inactivity, highest-risk 10% vs all test snapshots | 61.36% vs 34.19% |

The Brier comparison uses the *same train-only forest* before and after validation-only sigmoid calibration. The later test outcomes had already been examined in earlier modelling, so this is exploratory evidence, not independent prospective validation. The calibrated mean risk still overpredicts observed inactivity by **7.70 percentage points**.

## Dashboard

The Streamlit app provides **Overview**, **Sales & Activity**, **RFM Segments**, **Cohort Retention**, **Risk Explorer**, **SHAP Explanations**, **Model Diagnostics**, **Campaign Planner**, and **Methodology**.

The public app runs in `demo` mode by default and requires **no database, raw transaction data, real customer-level prediction exports, or serialized model**. The aggregate sales, cohorts, segment shares and model diagnostics reflect documented historical findings. Synthetic customer rows are clearly distinguished from those genuine aggregates.

### Run the public demo locally

Use **Python 3.11** and PowerShell (Windows):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r dashboard/requirements.txt
$env:RETENTION_DATA_MODE = "demo"
python -m streamlit run dashboard/app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

### Use local historical exports

Only if you have regenerated the local source datasets and evaluations:

```powershell
$env:RETENTION_DATA_MODE = "local"
python scripts/validate_dashboard.py --mode local
python -m streamlit run dashboard/app.py
```

**Never publish the full local CSV exports or deploy with `RETENTION_DATA_MODE=local`.** The public application is designed as an aggregate-plus-synthetic research demonstration.

## Data processing and RFM methodology

**Source:** Daqing Chen, *Online Retail II*, UCI Machine Learning Repository, [DOI: 10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D), licensed CC BY 4.0 (dataset licence; this does not by itself license the source code in this repository).

The two original worksheets overlap. To prevent double counting, cleaning matches transaction identity without treating the source worksheet as part of the transaction identity. This identified 22,202 additional duplicate flags, including 14,184 previously included positive purchase rows worth £310,656.37. Exact-row matching is an explicit modelling assumption, not proof that every repeated line was entered in error.

The RFM snapshot is **1 December 2011** and includes qualifying invoices strictly before that date (24 full months, December 2009–November 2011). Invalid lines, cancellations, unidentified customers and flagged duplicates are excluded from the positive-purchase analysis. Reported gross positive value does not net off refunds.

- **Recency:** Days between the snapshot date and the customer's most recent qualifying invoice (lower is better).
- **Frequency:** Number of qualifying distinct customer-invoice events (higher is better).
- **Monetary:** Sum of qualifying positive invoice values (higher is better).

RFM scores are percentile ranks (1–5) using average ranks for ties. With `p_R`, `p_F`, and `p_M` the respective percentile ranks, the code applies `R_score = 6 - ceil(5*p_R)`, `F_score = ceil(5*p_F)`, and `M_score = ceil(5*p_M)`, clipped to 1–5. Segments are selected in order: **Champions** (R ≥ 4, F ≥ 4); **Loyal** (R ≥ 3, F ≥ 3 after excluding Champions); **At risk** (R ≤ 2, F ≥ 3); **Recent/occasional** (R ≥ 4, F ≤ 2); otherwise **Other**. Monetary value contributes to the analysis but does not directly determine the segment label.

### Synthetic RFM demo — reproducibility

`dashboard/demo_data/customer_rfm.csv` contains **225 fictional customer profiles**, *not* a sample of the 5,850 historical customers. The profiles are generated from deterministic, fictional invoice histories and processed with the actual `src/retention/analytics.py::build_rfm()` function. Their dates, recency, frequency, monetary totals, percentile scores and segment assignments agree mathematically. The demo scatter plot is illustrative, while the segment-size and purchase-value charts display the separately verified historical aggregates.

Regenerate or verify the synthetic CSV in the full research environment (requires NumPy, Pandas and SQLAlchemy):

```powershell
python scripts/generate_demo_rfm.py --check
# Only when intentionally regenerating the reviewed fictional CSV:
python scripts/generate_demo_rfm.py --write
python -m pytest tests/test_demo_rfm_integrity.py -v
```

No real customer records are read by that generator. The fixed seed is documented in the script. `--check` is read-only; `--write` modifies only the fictional `customer_rfm.csv`.

## Predictive modelling

A **customer snapshot** represents a customer at a historical prediction date. The customer must have a qualifying purchase during the preceding 90 days; the label is `1` if they make **no qualifying purchase during the following 90 days**, and `0` otherwise. This operational inactivity target is not a confirmed loss of the customer.

Features include recency, tenure, rolling invoice frequencies, spending, average and maximum order value, and active months. No customer ID, future label or post-snapshot purchase data is passed to the model as a predictor. Examples were divided chronologically: training June 2010–January 2011, validation/calibration April–May 2011 and later diagnostics August–September 2011, with embargoed periods between groups. Baselines, Logistic Regression, Random Forest and gradient boosting were compared; the selected Random Forest specification was subsequently refitted on training only and calibrated on validation probabilities via a logistic sigmoid on log-odds.

**Limitations:** The same validation period was used in the original model selection and later calibration, so these procedures are not fully independent. Already-examined test results are exploratory. SHAP values describe the raw forest prediction contributions, not causal effects. The campaign simulator assumes an effectiveness rate, cost, gross margin and avoided-order proxy, not measured uplift or return on investment. Wholesale patterns in historical 2009–2011 data should not be treated as representative of modern consumers.

## Reproduce the full research pipeline

To reproduce the historical analysis (rather than run the public demo), download Online Retail II from UCI, configure your own local PostgreSQL database and environment variables, then:

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
python -m pytest tests/ -v
python scripts/inspect_data.py
python scripts/clean_data.py
python scripts/load_database.py
python scripts/run_analytics.py
python scripts/build_churn_dataset.py
python scripts/train_churn_models.py
python scripts/run_milestone5.py
python scripts/validate_dashboard.py --mode local
```

The scripts are listed in dependency order. Database and input paths must be configured in your local environment. Internal historical script names are retained for compatibility and do not appear as stages in the dashboard UI.

## Repository organization

```text
├── dashboard/
│   ├── app.py                    # Public Streamlit entry point
│   ├── core/                     # Read-only tables and presentation helpers
│   ├── views/                    # Nine interactive pages
│   ├── demo_data/                # Reviewed real aggregates + synthetic rows
│   └── requirements.txt          # Lightweight app dependencies
├── src/retention/                # Cleaning, SQL, RFM, retention and ML pipeline
├── scripts/                      # Data, ML, validation, and demo generation
├── tests/                        # Unit and regression tests
├── sql/                          # Historical validation SQL
├── reports/                      # Published aggregate results and methodology
├── docs/                         # Deployment, risk and cleanup guidance
└── .streamlit/config.toml        # Public app theme and viewer toolbar
```

## Safety and deployment

The dashboard deploys with **Python 3.11**, main file `dashboard/app.py`, and adjacent `dashboard/requirements.txt` on Streamlit Community Cloud. Public mode is `demo`. See [deployment instructions](docs/DEPLOY_GITHUB.md).

Files under `data/raw/`, `data/interim/`, `data/processed/`, customer-level prediction reports, `.env`, serialized model files and cache bytecode are intentionally **untracked** in the release. `.gitignore` does **not** automatically untrack previously committed files. If you're applying this as a patch, complete the explicit tracked-file cleanup in [the release audit](docs/PUBLIC_RELEASE_AUDIT.md) and verify the staged diff before committing. Current-branch cleanup does not remove files from previous commits.

The UCI dataset attribution is separate from licensing the project's source code; add a source-code `LICENSE` file only after deciding on your intended reuse terms.

## Acknowledgements

Built with Python, Pandas, PostgreSQL, Scikit-learn, SHAP, Plotly, Streamlit and pytest. Historical source data: Daqing Chen / UCI Machine Learning Repository. Educational portfolio demonstration; no production reliability or commercial effectiveness is claimed.
