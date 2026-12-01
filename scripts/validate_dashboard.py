"""Milestone 6 preflight and reproducible dashboard audit (no Streamlit required).

Run: python scripts/validate_dashboard.py --mode local
Optional: --output reports/milestone6_dashboard_audit.md
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from dashboard.core.data import load_bundle
from dashboard.core.logic import monthly_metrics,month_one_retention


def markdown_audit(bundle) -> str:
    agg=monthly_metrics(bundle.table("monthly"))
    rfm=bundle.table("rfm")
    segments=bundle.table("segments")
    risk=bundle.table("risk")
    cal=bundle.summary["test_calibrated_exploratory"]
    raw=bundle.summary["test_raw"]
    cohort=bundle.table("cohorts")
    return f"""# Milestone 6 — Dashboard Data Audit

**Mode:** {bundle.mode} (demo combines historical aggregates and synthetic individuals).

## Historical aggregate outputs

- Gross positive purchase value: **£{agg['total_gross']:,.2f}**
- Invoice events before descriptive snapshot: **{agg['invoices']:,}**
- Months: **{agg['months']}**
- Identified RFM customers (historical segments): **{int(segments['customers'].sum()):,}**
- Weighted month-one cohort repeat purchasing: **{month_one_retention(cohort):.2%}**

## Model diagnostics (exploratory, already-seen historical test)

- Reported test size: **{int(cal['n']):,}** snapshots.
- Actual scored rows loaded: **{len(risk):,}** ({'synthetic demo' if bundle.mode == 'demo' else 'historical individual'}).
- Raw Brier: **{raw['brier_score']:.4f}**
- Calibrated Brier: **{cal['brier_score']:.4f}**
- Calibrated ROC-AUC: **{cal['roc_auc']:.4f}**
- Average Precision: **{cal['average_precision']:.4f}**
- Average predicted inactivity: **{cal['mean_predicted_risk']:.2%}**
- Observed inactivity: **{cal['observed_rate']:.2%}**
- Calibrated mean gap: **{cal['calibration_gap_pp']:+.2f} percentage points**

## Local readiness

- Required outputs loaded and validated without a database connection.
- Individual risk files are never copied to `dashboard/demo_data`.
- This audit does **not** prove causal retention uplift or production suitability.
- A browser smoke test is still needed for Streamlit components and interactions.
"""


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=["local","demo"],default="local")
    parser.add_argument("--output",type=Path,default=None)
    args=parser.parse_args()
    b=load_bundle(project_root=ROOT,mode=args.mode)
    document=markdown_audit(b)
    print(document)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(document,encoding="utf-8")
        print(f"Saved audit to {args.output}")

if __name__=="__main__":
    main()
