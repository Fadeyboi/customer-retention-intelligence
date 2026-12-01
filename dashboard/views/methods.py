from __future__ import annotations

import streamlit as st
from dashboard.core.data import DashboardBundle
from dashboard.core.ui import heading


def render(bundle: DashboardBundle) -> None:
    heading("Reproducibility & limitations", "Methodology",
            "The definitions, data lineage and caveats behind this historical analytics project.")
    st.markdown("""### Data lineage

**UCI Online Retail II** (Daqing Chen, DOI [10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D)) →
Excel import → source-preserving transaction flags → corrected cross-sheet deduplication →
positive customer purchases → SQL invoice aggregation → RFM/cohorts and monthly snapshots →
Random Forest with validation-only sigmoid calibration → historical evaluation.

### Important definitions

- **Descriptive snapshot:** 1 December 2011; complete calendar months December 2009–November 2011.
- **RFM frequency:** count of distinct purchase invoices, not item lines.
- **Monetary:** gross positive purchase value; it does **not** account for returns or all special stock codes as net revenue.
- **Cohort retention:** customer returns to purchasing in a later calendar month, right-censored for months not observed.
- **Inactivity outcome:** eligible customer does not make a qualifying purchase within 90 days following a historical snapshot.
- **Modelling:** training June 2010–January 2011; calibration April–May 2011; test August–September 2011; embargo periods prevent overlapping labels across split boundaries.

### Data quality and analytical evidence

- **Deduplication:** 22,202 additional cross-sheet duplicate occurrences identified; 14,184 previously included purchase lines removed, correcting £310,656.37 of overcounted gross positive purchase value.
- **Historical features:** 25,658 eligible customer-snapshot examples constructed using only purchases observable at each prediction date.
- **Model selection:** Random Forest selected by validation Average Precision, compared with simpler baselines.
- **Probability reliability:** a training-only Random Forest was subsequently fitted with a validation-only sigmoid mapping. Raw-forest SHAP analysis, risk stratification and scenario sensitivity are provided.

### Responsible interpretation

- Data are from 2009–2011 and are not representative of current live shopping patterns.
- A score is not confirmed permanent churn; lack of a repeat order within 90 days is a proxy.
- The calibration still overpredicts observed inactivity on the held-out historical periods.
- The later historical outcomes had already been examined before the calibration follow-up; these diagnostics are exploratory, not a new independent evaluation.
- No control-group interventions or experimentally measured campaign effects are available.
- SHAP contributions are not causal drivers.
- Customer snapshots repeat across months; do not assume row independence.
- The public demo does not include real per-customer exports or serialized model artifacts.

### Model deployment boundary

This is a **retrospective read-only dashboard**. It does not fit models, call PostgreSQL, or perform live scoring. The project contains a separately saved calibrated model, but scoring at a new date would first require recreating the exact feature schema using transactions known strictly before that date and validating data drift and probability calibration.
""")
    st.caption(f"Dashboard mode: {bundle.mode}. Source root: {'local project outputs' if bundle.mode == 'local' else 'bundled aggregated demo outputs and synthetic individuals'}.")
