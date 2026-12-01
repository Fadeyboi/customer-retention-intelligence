# Milestone 6 — Dashboard Data Audit

**Mode:** local (demo combines historical aggregates and synthetic individuals).

## Historical aggregate outputs

- Gross positive purchase value: **£16,857,595.81**
- Invoice events before descriptive snapshot: **36,191**
- Months: **24**
- Identified RFM customers (historical segments): **5,850**
- Weighted month-one cohort repeat purchasing: **23.45%**

## Model diagnostics (exploratory, already-seen historical test)

- Reported test size: **3,948** snapshots.
- Actual scored rows loaded: **3,948** (historical individual).
- Raw Brier: **0.2068**
- Calibrated Brier: **0.1980**
- Calibrated ROC-AUC: **0.7351**
- Average Precision: **0.5443**
- Average predicted inactivity: **41.90%**
- Observed inactivity: **34.19%**
- Calibrated mean gap: **+7.70 percentage points**

## Local readiness

- Required outputs loaded and validated without a database connection.
- Individual risk files are never copied to `dashboard/demo_data`.
- This audit does **not** prove causal retention uplift or production suitability.
- A browser smoke test is still needed for Streamlit components and interactions.
