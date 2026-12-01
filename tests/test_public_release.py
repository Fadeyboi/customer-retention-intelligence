"""Statically check the public-facing site; run with pytest."""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_site_brand_and_compatible_streamlit_headings():
    app = (ROOT / "dashboard/app.py").read_text(encoding="utf-8")
    assert 'page_title="Retail Customer Intelligence' in app
    assert 'st.sidebar.markdown("### :material/analytics: Retail Customer Intelligence")' in app
    for p in (ROOT / "dashboard").rglob("*.py"):
        ast.parse(p.read_text(encoding="utf-8"))


def test_no_milestone_writing_on_dashboard_pages():
    # Internal path names retain the old filenames for pipeline compatibility.
    paths = [ROOT / "dashboard/app.py", ROOT / "dashboard/core/ui.py",
             *(ROOT / "dashboard/views").glob("*.py")]
    for p in paths:
        assert "milestone" not in p.read_text(encoding="utf-8").lower(), p


def test_public_demo_contains_synthetic_customer_identifiers():
    import pandas as pd
    rfm = pd.read_csv(ROOT / "dashboard/demo_data/customer_rfm.csv")
    risk = pd.read_csv(ROOT / "dashboard/demo_data/test_risk_scored.csv")
    assert rfm["customer_id"].astype(str).str.startswith("DEMO-").all()
    assert risk["customer_id"].astype(str).str.startswith("DEMO-").all()


def test_devcontainer_does_not_disable_cors_or_xsrf():
    content = (ROOT / ".devcontainer/devcontainer.json").read_text(encoding="utf-8")
    assert "enableCORS false" not in content
    assert "enableXsrfProtection false" not in content
