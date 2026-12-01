"""Read-only data access for historical dashboard outputs.

Local mode reads historical analysis exports, never the transaction workbook.
Public demo combines actual *aggregated* historical results and clearly marked
synthetic customer rows. No database credentials or pickle loading is required.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEMO = Path(__file__).resolve().parents[1] / "demo_data"

REQUIRED = {
    "monthly": ("data/processed/monthly_sales.csv", "monthly_sales.csv"),
    "segments": ("data/processed/customer_segments.csv", "customer_segments.csv"),
    "cohorts": ("data/processed/cohort_retention.csv", "cohort_retention.csv"),
    "rfm": ("data/processed/customer_rfm.csv", "customer_rfm.csv"),
    "risk": ("reports/milestone5/test_risk_scored.csv", "test_risk_scored.csv"),
    "risk_deciles": ("reports/milestone5/risk_deciles_by_snapshot.csv", "risk_deciles_by_snapshot.csv"),
    "reliability_raw": ("reports/milestone5/reliability_raw.csv", "reliability_raw.csv"),
    "reliability_calibrated": ("reports/milestone5/reliability_calibrated.csv", "reliability_calibrated.csv"),
    "shap_global": ("reports/milestone5/shap_global_importance.csv", "shap_global_importance.csv"),
    "campaign": ("reports/milestone5/campaign_sensitivity.csv", "campaign_sensitivity.csv"),
    "bootstrap": ("reports/milestone5/cluster_bootstrap_intervals.csv", "cluster_bootstrap_intervals.csv"),
}
OPTIONAL = {
    "shap_local": "reports/milestone5/shap_local_examples.csv",
    "leaderboard": "reports/milestone4/validation_leaderboard.csv",
}
COLUMN_REQUIREMENTS = {
    "monthly": {"month", "invoices", "active_customers", "gross_purchase_value"},
    "segments": {"segment", "customers", "gross_purchase_value", "customer_share_pct", "value_share_pct"},
    "cohorts": {"cohort_month", "cohort_age_months", "cohort_size", "active_customers", "retention_rate_pct"},
    "rfm": {"customer_id", "frequency", "monetary_value", "recency_days", "segment"},
    "risk": {"customer_id", "snapshot_date", "churn_90d", "raw_probability", "risk_probability", "risk_decile", "avg_order_value_180d"},
    "risk_deciles": {"snapshot_date", "risk_decile", "n", "actual_inactivity_rate", "mean_predicted_risk"},
    "reliability_raw": {"bin", "n", "observed_rate", "mean_predicted_risk"},
    "reliability_calibrated": {"bin", "n", "observed_rate", "mean_predicted_risk"},
    "shap_global": {"feature", "mean_absolute_shap", "mean_signed_shap"},
    "campaign": {"snapshot_date", "contacts", "assumed_prevention_rate", "contact_cost_gbp", "scenario_net_value_gbp"},
    "bootstrap": {"variant", "metric", "ci_2_5", "ci_97_5"},
}

@dataclass
class DashboardBundle:
    tables: dict[str, pd.DataFrame]
    summary: dict
    mode: str
    root: Path

    def table(self, name: str) -> pd.DataFrame:
        return self.tables[name]


def select_mode(project_root: Path = ROOT, requested: str = "auto") -> str:
    if requested not in {"auto", "local", "demo"}:
        raise ValueError("RETENTION_DATA_MODE must be auto, local, or demo")
    if requested != "auto":
        return requested
    needed = [project_root / local for local, _ in REQUIRED.values()]
    needed.append(project_root / "reports/milestone5/evaluation_summary.json")
    return "local" if all(p.is_file() for p in needed) else "demo"


def load_bundle(*, project_root: Path | None = None, mode: str = "auto") -> DashboardBundle:
    root = Path(project_root) if project_root is not None else Path(os.getenv("RETENTION_PROJECT_ROOT", ROOT))
    selected = select_mode(root, mode)
    tables: dict[str, pd.DataFrame] = {}
    missing = []
    for name, (local, example) in REQUIRED.items():
        file = root / local if selected == "local" else DEMO / example
        if not file.exists():
            missing.append(str(file))
            continue
        tables[name] = pd.read_csv(file)
        bad_columns = COLUMN_REQUIREMENTS[name] - set(tables[name].columns)
        if bad_columns:
            raise ValueError(f"{file}: missing columns {sorted(bad_columns)}")
    summary_path = (root / "reports/milestone5/evaluation_summary.json"
                    if selected == "local" else DEMO / "evaluation_summary.json")
    if not summary_path.is_file():
        missing.append(str(summary_path))
    if missing:
        raise FileNotFoundError("Required dashboard exports missing:\n" + "\n".join(missing) +
                                "\nGenerate the analytics and risk-analysis outputs using the documented project scripts first.")
    with summary_path.open(encoding="utf-8") as f:
        summary = json.load(f)
    for name, relative in OPTIONAL.items():
        file = root / relative if selected == "local" else None
        tables[name] = pd.read_csv(file) if file and file.is_file() else pd.DataFrame()
    validate_tables(tables, summary, selected)
    return DashboardBundle(tables, summary, selected, root)


def validate_tables(tables: dict[str, pd.DataFrame], summary: dict, mode: str) -> None:
    """Structural safeguards, with strict numerical reconciliation only on full local data."""
    for name in REQUIRED:
        if tables[name].empty:
            raise ValueError(f"Empty export: {name}")
    risk = tables["risk"]
    if risk.duplicated(["customer_id", "snapshot_date"]).any():
        raise ValueError("Repeated customer-snapshot keys in scored risk data")
    if risk["churn_90d"].isna().any() or not risk["churn_90d"].isin([0, 1]).all():
        raise ValueError("Historical outcomes must be binary")
    for col in ("raw_probability", "risk_probability"):
        if not risk[col].between(0, 1).all():
            raise ValueError(f"Invalid probabilities in {col}")
    if not risk["risk_decile"].between(1, 10).all():
        raise ValueError("Deciles outside 1..10")
    for label in ("reliability_raw", "reliability_calibrated"):
        if not tables[label]["mean_predicted_risk"].between(0, 1).all():
            raise ValueError(f"Invalid reliability probabilities in {label}")
    if not tables["cohorts"]["retention_rate_pct"].between(0, 100).all():
        raise ValueError("Invalid cohort percentages")
    if not {"test_raw", "test_calibrated_exploratory", "features"}.issubset(summary):
        raise ValueError("Missing model evaluation provenance")
    if mode == "local":
        monthly = tables["monthly"]
        rfm = tables["rfm"]
        segments = tables["segments"]
        if len(rfm) != int(segments["customers"].sum()):
            raise ValueError("RFM customer counts do not reconcile with segments")
        if abs(monthly["gross_purchase_value"].sum() - rfm["monetary_value"].sum()) > .02:
            raise ValueError("Monthly and RFM gross values do not reconcile")
        if len(risk) != int(summary["test_calibrated_exploratory"]["n"]):
            raise ValueError("Scored test population does not match evaluation summary")
