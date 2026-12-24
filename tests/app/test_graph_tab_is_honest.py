"""The graph tab says what its links are, and claims for them only what was measured.

The 43% check judged 173 links of the W9 graph (reports/w9/residuals/graph). The tab draws another graph,
mao/data/entity_graph.json, whose links nobody has judged, so the 43% may be named only as the other graph's result.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import networkx as nx
import pytest
from streamlit.testing.v1 import AppTest

from app import public_page

ROOT = Path(__file__).resolve().parents[2]
APP = str(ROOT / "app" / "streamlit_app.py")


@pytest.fixture()
def graph():
    module = importlib.reload(importlib.import_module("app.graph_explorer"))
    g = nx.MultiDiGraph()
    g.add_node("Stroke", node_type="DISEASE")
    g.add_node("Aspirin", node_type="CHEMICAL")
    g.add_edge("Aspirin", "Stroke", edge_type="co-occurrence")
    return module, g


def _tab(monkeypatch, public: bool):
    importlib.reload(importlib.import_module("app.graph_explorer"))
    for name in ("SPACE_ID", "SPACE_HOST", "SPACE_REPO_NAME", "MAO_HOSTED_SPACE", "MAO_OPERATOR_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    if public:
        monkeypatch.setenv("SPACE_ID", "owner/space")
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, [e.message for e in at.exception]
    return at.tabs[1]


def test_the_judged_graph_is_not_the_graph_on_the_page() -> None:
    shown = json.loads((ROOT / "mao/data/entity_graph.json").read_text(encoding="utf-8"))
    judged = json.loads((ROOT / "reports/w9/residuals/graph/manifest.json").read_text(encoding="utf-8"))["stats"]
    assert (len(shown["nodes"]), len(shown["edges"])) != (judged["nodes"], judged["edges"])
    assert {e["edge_type"] for e in shown["edges"]} == {"co-occurrence"}


def test_the_tab_label_makes_no_claim_about_these_links() -> None:
    assert public_page.GRAPH_TAB_LABEL.startswith("Rejected experiment")
    assert "43%" not in public_page.GRAPH_TAB_LABEL
    assert len(public_page.GRAPH_TAB_LABEL) <= 36, "a longer label hides the other tabs on a phone"


def test_the_note_quotes_the_check_as_measured_and_as_another_graphs(graph) -> None:
    note = graph[0].ABOUT_THE_LINKS
    overall = json.loads((ROOT / "reports/w9/residuals/graph/edge_precision.json").read_text(encoding="utf-8"))["overall"]
    assert f"{overall['supported']} of {overall['n']}" in note
    assert f"{overall['precision']:.0%}" in note
    assert "{:.0%} to {:.0%}".format(*overall["ci95"]) in note
    for phrase in ("named in the same sentence", "Nobody has checked the links on this page", "a different, newer graph",
                   "does not mean", "does not use"):
        assert phrase in note, phrase


@pytest.mark.parametrize("public", [True, False])
def test_the_tab_shows_the_note_and_no_control_that_does_nothing(monkeypatch, public) -> None:
    from app.graph_explorer import ABOUT_THE_LINKS

    tab = _tab(monkeypatch, public)
    assert ABOUT_THE_LINKS in [m.value for m in tab.markdown]
    assert not tab.checkbox, "the edge-label box changed nothing on the drawing"


def test_kinds_differ_by_shape_as_well_as_colour_and_are_named_in_a_legend(graph) -> None:
    module, g = graph
    fig = module._build_plotly_figure(g, {n: (0.0, 0.0, 0.0) for n in g})
    kinds = [t for t in fig.data if t.mode == "markers"]
    assert {t.name for t in kinds} == {"disease", "chemical"}
    assert all(t.showlegend for t in kinds)
    assert len({t.marker.symbol for t in kinds}) == len({t.marker.color for t in kinds}) == 2


def test_the_drawing_has_a_table_of_the_same_names(monkeypatch) -> None:
    tab = _tab(monkeypatch, True)
    table = next(d.value for d in tab.dataframe if "name" in d.value.columns)
    assert list(table.columns) == ["name", "kind", "links shown"]
    shown = next(m for m in tab.metric if m.label == "Names shown")
    assert len(table) == int(shown.value.replace(",", ""))
    assert list(table["links shown"]) == sorted(table["links shown"], reverse=True)
    assert not [m for m in tab.metric if m.label.startswith("Total")], "the drawn part must not be called the total"
