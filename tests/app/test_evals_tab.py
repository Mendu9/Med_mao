"""The Phase-2 evaluation sections inside the Med MAO app's Eval tab: one app, its existing tabs, seven sections
read only from the verified bundle, the legacy live diagnostics kept apart, and no operator data for the public."""
import ast
import builtins
import os
import socket
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app import medical_updates
from app.dashboard.spec import VIEWS

ROOT = Path(__file__).resolve().parents[2]
APP = str(ROOT / "app" / "streamlit_app.py")
TABS = ["Chat", "Graph Explorer", "Patient Report", "System Health", "Eval Dashboard", "Medical updates"]


def _app(monkeypatch, key=None):
    monkeypatch.delenv("MAO_OPERATOR_API_KEY", raising=False)
    if key:
        monkeypatch.setenv("MAO_OPERATOR_API_KEY", key)
    return AppTest.from_file(APP, default_timeout=60).run()


def _section_picker(at):
    return next(r for r in at.radio if r.key == "_evals_section")


def test_one_app_keeps_its_tabs_and_shows_every_section_in_the_eval_tab(monkeypatch):
    at = _app(monkeypatch)
    assert not at.exception
    lists = (medical_updates.NEWS, medical_updates.TRIALS)  # tabs inside the last tab
    assert [t.label for t in at.tabs if t.label not in lists] == TABS
    assert at.title[0].value == "Med MAO"
    picker = _section_picker(at)
    assert list(picker.options) == list(VIEWS)
    for view in VIEWS:
        _section_picker(at).set_value(view).run()
        assert not at.exception, view
        assert view in [h.value for h in at.header], view
        assert not [e.value for e in at.error if "evidence bundle" in e.value], view


def test_every_displayed_number_keeps_its_source_context_and_limitation(monkeypatch):
    at = _app(monkeypatch)
    seen = set()
    for view in VIEWS:
        _section_picker(at).set_value(view).run()
        for df in at.dataframe:
            columns = set(df.value.columns)
            if "delta vs baseline" in columns:
                assert {"95% interval", "n", "verdict", "decision", "limitations", "source"} <= columns
                seen.add("comparison")
            if {"measure", "value"} <= columns:
                assert {"95% interval", "n", "context", "source"} <= columns
                seen.add("absolute")
    assert seen == {"comparison", "absolute"}


def _legacy_controls(at):
    labels = [b.label for b in at.button]
    return ([t for t in at.toggle if t.key == "_legacy_live_diagnostics"],
            [label for label in labels if "RAGAS" in label or "Retrieval Eval" in label],
            [c for c in at.checkbox if c.key == "retrieval_regen"])


@pytest.mark.parametrize("key", [None, "op-key"])
def test_public_users_get_no_legacy_diagnostic_control(monkeypatch, key):
    """Without an unlocked operator session the tab is read-only: no toggle, no button, no regenerate box."""
    at = _app(monkeypatch, key)
    assert _legacy_controls(at) == ([], [], [])
    assert any("Not Phase-2 evidence" in c.value for c in at.caption)
    assert any("Operator-only" in c.value for c in at.caption)


def test_an_unlocked_operator_gets_the_legacy_panels_behind_a_toggle(monkeypatch):
    monkeypatch.setenv("MAO_OPERATOR_API_KEY", "op-key")
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["_operator_unlocked"] = True
    at.run()
    toggles, buttons, _ = _legacy_controls(at)
    assert [t.value for t in toggles] == [False] and buttons == []
    toggles[0].set_value(True).run()
    _, buttons, regen = _legacy_controls(at)
    assert any("RAGAS" in label for label in buttons) and "Run Retrieval Eval" in buttons and regen


def test_the_legacy_calls_carry_the_operator_key_only_from_an_unlocked_session(monkeypatch):
    import app.streamlit_app as host
    import streamlit as st

    monkeypatch.setenv(host.OPERATOR_KEY_ENV, "op-key")
    monkeypatch.setattr(st, "session_state", {})
    assert host._legacy_eval_headers() == {}
    monkeypatch.setattr(st, "session_state", {"_operator_unlocked": True})
    assert host._legacy_eval_headers() == {"X-MAO-Operator-Key": "op-key"}
    monkeypatch.delenv(host.OPERATOR_KEY_ENV)
    assert host._legacy_eval_headers() == {}


@pytest.mark.parametrize("key", [None, "op-key"])
def test_the_eval_tab_offers_no_operator_view_or_key_field(monkeypatch, key):
    """Operator pages stay in the app's own key-gated navigation; the tab adds no second way in."""
    at = _app(monkeypatch, key)
    assert list(_section_picker(at).options) == list(VIEWS)
    assert not [t for t in at.text_input if t.key == "_dash_operator_key"]
    text = " ".join(str(df.value.to_csv()) for df in at.dataframe)
    assert "doc_id" not in text and "request_run" not in text


def test_the_sections_import_only_the_bundle_reader():
    tree = ast.parse((ROOT / "app" / "dashboard" / "ui.py").read_text(encoding="utf-8"))
    imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | \
               {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert imported <= {"__future__", "contextlib", "inspect", "typing", "streamlit", "app.dashboard", "app.dashboard.model",
                        "streamlit.elements.lib.column_types"}


def _the_eval_tab_body():
    """What the host tab calls, nothing else: render_evals with the section picker."""
    from app.dashboard.ui import render_evals

    render_evals()


def test_every_section_through_the_tab_entry_makes_no_network_call_and_writes_nothing(monkeypatch):
    calls = []

    def blocked(kind):
        def refuse(*args, **kwargs):
            calls.append((kind, args[1:2]))
            raise OSError(f"{kind} blocked in this test")
        return refuse

    real_open, real_path_open = builtins.open, Path.open

    def read_only(opener):
        def open_(file, mode="r", *args, **kwargs):
            if any(flag in mode for flag in "wax+"):
                calls.append(("write", str(file)))
                raise OSError("writes blocked in this test")
            return opener(file, mode, *args, **kwargs)
        return open_

    at = AppTest.from_function(_the_eval_tab_body, default_timeout=60)  # the harness writes its script file here
    monkeypatch.setattr(socket.socket, "connect", blocked("connect"))
    monkeypatch.setattr(socket.socket, "connect_ex", blocked("connect"))
    monkeypatch.setattr(builtins, "open", read_only(real_open))
    monkeypatch.setattr(Path, "open", read_only(real_path_open))
    for name in ("write_text", "write_bytes", "mkdir", "touch", "unlink"):
        monkeypatch.setattr(Path, name, blocked(name))
    monkeypatch.setattr(os, "open", blocked("os.open"))
    at.run()
    for view in VIEWS:
        _section_picker(at).set_value(view).run()
        assert not at.exception and not at.error, view
        assert view in [h.value for h in at.header], view
    assert calls == []


def test_chart_labels_keep_the_latest_decision_in_short_form():
    from app.dashboard import bundle as bundle_io
    from app.dashboard.model import DashboardModel
    from app.dashboard.ui import chart

    model = DashboardModel(bundle_io.load())
    redecided = 0
    for view in VIEWS:
        for fv in model.families(view):
            for c in fv.charts:
                spec = chart(c)
                for row in spec["data"]["values"]:
                    decision = row["decision"]
                    assert row["axis"].startswith(row["candidate"] + " [")
                    if "; re-decided: " in decision:
                        redecided += 1
                        final = decision.split("; re-decided: ")[1].split(" (")[0]
                        assert row["axis"].endswith(f"; now {final}]"), row["axis"]
                    assert len(row["axis"]) - len(row["candidate"]) <= 40, row["axis"]
                assert len({r["axis"] for r in spec["data"]["values"]}) == len(spec["data"]["values"])
    assert redecided > 0


def test_operator_navigation_is_unchanged_by_the_tab(monkeypatch):
    import app.streamlit_app as host

    monkeypatch.delenv(host.OPERATOR_KEY_ENV, raising=False)
    assert [t for t, _, _ in host.navigation_spec()] == ["Med MAO"]
    monkeypatch.setenv(host.OPERATOR_KEY_ENV, "op-key")
    assert [t for t, _, _ in host.navigation_spec()] == ["Med MAO", "Evaluation Lab", "Run Explorer",
                                                         "Run detail"]
