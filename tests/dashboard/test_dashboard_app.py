"""Headless UI checks (streamlit.testing): startup, navigation, operator gating, refusal, accessibility, speed."""
import json
import time

import pytest
from streamlit.testing.v1 import AppTest

from app.dashboard import bundle as bundle_io
from app.dashboard.dashboard_app import OPERATOR_VIEWS, chart, md
from app.dashboard.model import DashboardModel
from app.dashboard.ui import PINNED, PIXEL_WIDTHS
from app.dashboard.spec import VIEWS

APP = "app/dashboard/dashboard_app.py"


def _run(monkeypatch, env=None):
    monkeypatch.delenv("MAO_OPERATOR_API_KEY", raising=False)
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    return AppTest.from_file(APP, default_timeout=60).run()


def test_every_view_renders_without_error_and_quickly(monkeypatch):
    at = _run(monkeypatch)
    assert not at.exception and not at.error
    assert list(at.sidebar.radio[0].options) == list(VIEWS)
    for view in VIEWS:
        start = time.perf_counter()
        at.sidebar.radio[0].set_value(view).run()
        elapsed = time.perf_counter() - start
        assert not at.exception and not at.error, view
        assert at.header[0].value == view
        assert elapsed < 10, f"{view} took {elapsed:.1f}s"


def test_overview_shows_status_and_composition(monkeypatch):
    at = _run(monkeypatch)
    text = " ".join(str(df.value.to_csv()) for df in at.dataframe)
    assert "NOT MET" in text and "ROUTE: HOLD" in text and "native_dbsf" in text
    assert "none (not on the request path)" in text


def test_operator_views_need_a_configured_key_and_its_entry(monkeypatch):
    at = _run(monkeypatch)
    assert not set(OPERATOR_VIEWS) & set(at.sidebar.radio[0].options)
    assert not at.sidebar.text_input
    at = _run(monkeypatch, {"MAO_OPERATOR_API_KEY": "k-123456"})
    assert not set(OPERATOR_VIEWS) & set(at.sidebar.radio[0].options)
    at.sidebar.text_input[0].input("wrong").run()
    assert not set(OPERATOR_VIEWS) & set(at.sidebar.radio[0].options)


def test_key_guessing_is_limited_per_session(monkeypatch):
    at = _run(monkeypatch, {"MAO_OPERATOR_API_KEY": "k-123456"})
    for i in range(5):
        at.sidebar.text_input[0].input(f"wrong-{i}").run()
    at.run()  # the fifth miss is counted in its own run; the field is gone from the next one on
    assert not at.sidebar.text_input, "no key field after the attempt limit"
    assert not set(OPERATOR_VIEWS) & set(at.sidebar.radio[0].options)


def test_the_right_key_unlocks_operator_views_which_render_offline(monkeypatch, tmp_path):
    monkeypatch.setenv("MAO_RUN_DIR", str(tmp_path))
    at = _run(monkeypatch, {"MAO_OPERATOR_API_KEY": "k-123456"})
    at.sidebar.text_input[0].input("k-123456").run()
    assert list(at.sidebar.radio[0].options)[-2:] == list(OPERATOR_VIEWS)
    for view in OPERATOR_VIEWS:
        at.sidebar.radio[0].set_value(view).run()
        assert not at.exception and not at.error, view


def test_a_tampered_bundle_is_refused_with_no_data_shown(monkeypatch, bundle_copy):
    path = bundle_copy / "evidence.json"
    path.write_bytes(path.read_bytes().replace(b"HELD", b"PROMOTED", 1))
    monkeypatch.setattr(bundle_io, "DATA_DIR", bundle_copy)
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert at.error and "failed verification" in at.error[0].value
    assert not at.dataframe and not at.sidebar.radio


@pytest.mark.parametrize("view", sorted({a["view"] for a in bundle_io.load()["absolutes"]}))
def test_absolute_context_and_source_are_readable_at_any_width(monkeypatch, bundle, view):
    """The grid clips long cells on narrow screens: each context and source is also given in full as wrapping text,
    and the grid sizes the context column to its longest value and keeps the measure pinned while scrolling."""
    at = _run(monkeypatch)
    at.sidebar.radio[0].set_value(view).run()
    shown = " ".join(m.value for m in at.markdown)
    rows = DashboardModel(bundle).absolutes(view)
    for row in rows:
        assert md(row["context"]) in shown and md(row["source"]) in shown, row["measure"]
    grid = next(df for df in at.dataframe if "context" in df.value.columns)
    config = json.loads(grid.proto.columns)
    if PINNED:  # Streamlit 1.56; the 1.40 runtime has neither pinning nor pixel widths
        assert config["measure"]["pinned"] is True
    if PIXEL_WIDTHS:
        assert config["context"]["width"] >= 7 * max(len(r["context"]) for r in rows)
    else:
        assert config["context"]["width"] == "large"


def test_charts_describe_themselves_and_encode_verdict_by_shape(bundle):
    model = DashboardModel(bundle)
    charts = [c for v in VIEWS for fv in model.families(v) for c in fv.charts]
    for c in charts:
        spec = chart(c)
        assert c.family["baseline"] in spec["description"]
        assert any("shape" in layer.get("encoding", {}) for layer in spec["layer"])


@pytest.mark.parametrize("kind,state", [(None, None), ("benchmark", None), ("no-such-kind", None)])
def test_run_filters_handle_empty_results(bundle, kind, state):
    rows, counts = DashboardModel(bundle).runs(kind, state)
    assert sum(counts.values()) == len(rows)
    if kind == "no-such-kind":
        assert rows == [] and counts == {}
