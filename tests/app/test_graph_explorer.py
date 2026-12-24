"""Tests for app/graph_explorer.py — Streamlit + Plotly 3D graph explorer."""
from __future__ import annotations

import networkx as nx
from unittest.mock import MagicMock, patch

from mao.domains import (
    ALZHEIMERS,
    DOMAIN_LABELS,
    GENERAL_HEALTH,
    ORDERED_LABELS,
    RETIRED_TAGS,
    STROKE,
    UNSCOPED,
)


def test_get_node_color_known_type():
    """Nodes with a known node_type get a non-default palette color."""
    from app.graph_explorer import _get_node_color, _DEFAULT_COLOR
    color = _get_node_color("amyloid-beta", {"node_type": "disease"})
    assert color != _DEFAULT_COLOR
    assert color.startswith("#")


def test_get_node_color_unknown_type():
    """Nodes with an unknown type fall back to the default grey color."""
    from app.graph_explorer import _get_node_color, _DEFAULT_COLOR
    color = _get_node_color("unknown-node", {"node_type": "xyzzy"})
    assert color == _DEFAULT_COLOR


def test_node_size_scales_with_degree():
    """Higher degree nodes get larger marker sizes, clamped to [min, max]."""
    from app.graph_explorer import _node_size
    small = _node_size(0)
    medium = _node_size(10)
    large = _node_size(1000)
    assert small <= medium <= large
    assert small >= 4.0
    assert large <= 15.0


def test_classify_node_domain_alzheimer():
    """Node ID containing 'amyloid' is classified into the Alzheimer's domain."""
    from app.graph_explorer import _classify_node_domain
    domain = _classify_node_domain("amyloid-beta", {})
    assert domain == ALZHEIMERS


def test_classify_node_domain_stroke():
    """Node ID containing 'ischemi' is classified into the stroke domain."""
    from app.graph_explorer import _classify_node_domain
    domain = _classify_node_domain("ischemic_stroke", {})
    assert domain == STROKE


def test_classify_node_domain_unknown():
    """A node with no usable tag and no known keyword scopes nothing.

    `UNSCOPED`, not a domain — the explorer used to return the literal
    `"general"`, which is a retired tag, so a node that simply could not be
    placed was reported as belonging to a category that has 300 real documents.
    """
    from app.graph_explorer import _classify_node_domain
    domain = _classify_node_domain("completely_unknown_xyz", {})
    assert domain == UNSCOPED


def test_a_stored_declared_tag_is_trusted_over_the_keyword_scan():
    """F1 — the regression this fix is about.

    The stored `domain` attribute is written by the ingesters. The explorer
    compared it against `("Alzheimer", "alzheimer")`, so once ingestion started
    writing `alzheimers` the branch could never fire and every Alzheimer's node
    fell through to keyword guessing. A node whose id carries no keyword at all
    is the case that makes this visible: only the stored tag can classify it.
    """
    from app.graph_explorer import _classify_node_domain

    assert _classify_node_domain("PMC9102954", {"domain": ALZHEIMERS}) == ALZHEIMERS
    assert _classify_node_domain("PMC9102954", {"domain": GENERAL_HEALTH}) == GENERAL_HEALTH


def test_a_retired_stored_tag_is_not_resolved_through():
    """`RETIRED_TAGS` is a record, not an alias map — here too.

    Honouring `"alzheimer"` in the UI would be exactly the aliasing fix R5's pin
    forbids: it makes two vocabularies look like one at the point of comparison
    and leaves them as far apart as they were.
    """
    from app.graph_explorer import _classify_node_domain

    for retired in RETIRED_TAGS:
        assert _classify_node_domain("PMC9102954", {"domain": retired}) == UNSCOPED


def test_every_filter_option_is_a_value_the_classifier_can_return():
    """The option list and the classifier are one vocabulary or the filter is
    inert: the UI compares `_classify_node_domain(...) == domain_filter`."""
    from app.graph_explorer import _ALL_DOMAINS, _DOMAIN_NODE_KEYWORDS, _classify_node_domain

    assert _ALL_DOMAINS not in DOMAIN_LABELS, "the sentinel must not be a domain"
    assert set(_DOMAIN_NODE_KEYWORDS) <= DOMAIN_LABELS, (
        f"keyword groups {sorted(set(_DOMAIN_NODE_KEYWORDS) - DOMAIN_LABELS)} are "
        "not declared domains, so nothing they classify can ever be filtered to"
    )
    for label in ORDERED_LABELS:
        assert _classify_node_domain("x", {"domain": label}) == label


def test_the_palette_has_a_colour_for_every_declared_domain():
    """`_node_color` looks the domain up as a palette key; a missing key is a
    silent fall-through to grey rather than an error."""
    from app.graph_explorer import _DEFAULT_COLOR, _NODE_TYPE_PALETTE

    for label in ORDERED_LABELS:
        assert _NODE_TYPE_PALETTE.get(label, _DEFAULT_COLOR) != _DEFAULT_COLOR, (
            f"no colour declared for {label!r}"
        )


def test_render_graph_explorer_disabled(monkeypatch):
    """render_graph_explorer shows warning when MAO_DISABLE_GRAPH=1."""
    monkeypatch.setenv("MAO_DISABLE_GRAPH", "1")
    mock_st = MagicMock()
    with patch.dict("sys.modules", {"streamlit": mock_st}):
        import importlib
        import app.graph_explorer as ge
        importlib.reload(ge)
        ge.render_graph_explorer()
    mock_st.warning.assert_called_once()


def test_render_graph_explorer_empty_graph(monkeypatch):
    """render_graph_explorer shows info message when graph has no nodes."""
    monkeypatch.setenv("MAO_DISABLE_GRAPH", "0")
    mock_st = MagicMock()
    # st.columns must return a list of context-manager mocks, not a single MagicMock
    col = MagicMock()
    col.__enter__ = MagicMock(return_value=col)
    col.__exit__ = MagicMock(return_value=False)
    mock_st.columns.return_value = [col, col, col]
    mock_st.selectbox.return_value = "All"
    mock_st.slider.return_value = 200
    mock_st.text_input.return_value = ""
    mock_st.checkbox.return_value = False
    empty_graph = nx.MultiDiGraph()
    with patch.dict("sys.modules", {"streamlit": mock_st}):
        import importlib
        import app.graph_explorer as ge
        importlib.reload(ge)
        with patch.object(ge, "_load_graph", return_value=empty_graph):
            ge.render_graph_explorer()
    mock_st.warning.assert_called()
