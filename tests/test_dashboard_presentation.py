"""Regression checks for the portfolio dashboard presentation."""
from pathlib import Path
import ast
import re
import tomllib

ROOT = Path(__file__).resolve().parents[1]
UI_FILES = [* (ROOT / "dashboard").rglob("*.py")]

def test_ui_source_contains_no_emoji():
    emoji = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF]")
    for path in UI_FILES:
        assert not emoji.search(path.read_text(encoding="utf-8")), path

def test_deploy_button_disabled_through_official_config():
    with (ROOT / ".streamlit/config.toml").open("rb") as f:
        config = tomllib.load(f)
    assert config["client"]["toolbarMode"] == "viewer"

def test_native_vector_icons_in_navigation():
    text = (ROOT / "dashboard/app.py").read_text(encoding="utf-8")
    tree = ast.parse(text)
    assert 'page_icon=":material/analytics:"' in text
    page_calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "Page"
    ]
    assert len(page_calls) == 9
    assert all("icon" in {kw.arg for kw in call.keywords} for call in page_calls)
    ui = (ROOT / "dashboard/core/ui.py").read_text(encoding="utf-8")
    assert "PAGE_ICONS" in ui
    assert len(re.findall(r'":material/[a-z_]+:"', ui)) >= 9

def test_rfm_share_explained():
    text = (ROOT / "dashboard/views/segments.py").read_text(encoding="utf-8")
    assert "Customer share = customers in the segment" in text
    assert "Share of customers" in text
    assert "Share of gross purchase value" in text
    ast.parse(text)


def test_risk_page_explains_snapshot_unit_and_outcome_timing():
    text = (ROOT / "dashboard/views/risk.py").read_text(encoding="utf-8")
    assert "What is a customer snapshot?" in text
    assert "two snapshots, not two customers" in text
    assert "before that date" in text
    assert "observed afterward" in text
    assert "Customer snapshots (rows)" in text
    assert "not information available" in text
    ast.parse(text)


def test_page_title_icons_are_supported_material_syntax():
    import sys
    sys.path.insert(0, str(ROOT))
    # Avoid importing Streamlit, which isn't required for the static test.
    source = (ROOT / "dashboard/core/ui.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    icons = next(node.value for node in tree.body if isinstance(node, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == "PAGE_ICONS" for t in node.targets))
    mapping = ast.literal_eval(icons)
    assert len(mapping) == 9
    assert all(re.fullmatch(r":material/[a-z_]+:", value) for value in mapping.values())



def test_heading_icons_compatible_with_pinned_streamlit_151():
    """Before Streamlit 1.63 st.title/header/subheader cannot accept icon=."""
    for path in UI_FILES:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr in {"title", "header", "subheader"}:
                assert all(keyword.arg != "icon" for keyword in node.keywords), path


def test_material_icons_preserved_in_markdown_headings():
    app = (ROOT / "dashboard/app.py").read_text(encoding="utf-8")
    ui = (ROOT / "dashboard/core/ui.py").read_text(encoding="utf-8")
    assert 'st.sidebar.markdown("### :material/analytics: Retail Customer Intelligence")' in app
    assert 'st.markdown(f"# {PAGE_ICONS.get(title,' in ui
    view_code = "\n".join(path.read_text(encoding="utf-8") for path in (ROOT / "dashboard/views").glob("*.py"))
    assert len(re.findall(r'st\.markdown\("### :material/[a-z_]+:', view_code)) >= 14
