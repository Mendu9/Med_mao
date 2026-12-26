"""Streamlit 3D Plotly knowledge graph explorer for MAO."""
from __future__ import annotations

import logging
import os
from typing import Any

import streamlit as st

from mao.domains import (
    ALZHEIMERS,
    GENERAL_HEALTH,
    ORDERED_LABELS,
    STROKE,
    UNSCOPED,
    is_domain,
)

logger = logging.getLogger(__name__)

#: What a visitor reads above the drawing. The check's figures are reports/w9/residuals/graph/edge_precision.json
#: ("overall"); it judged the W9 graph, not the one drawn here (tests/app/test_graph_tab_is_honest.py).
ABOUT_THE_LINKS = (
    "Each dot is a disease or a chemical named in a research article, picked out by a program that makes mistakes. A "
    "line joins two names that were named in the same sentence. **A line does not mean that one thing causes, prevents "
    "or treats the other.**\n\n"
    "**Nobody has checked the links on this page.** For a different, newer graph, "
    "an AI judge accepted only 75 of 173 sampled links: 43% (95% interval 36% to 51%). Searching with graphs was "
    "rejected after that, and the search in this app does not use one."
)

# ---------------------------------------------------------------------------
# Color palette — kept identical to the original file so streamlit_app.py
# _NODE_COLORS dict stays in sync with the graph display.
# ---------------------------------------------------------------------------
_NODE_TYPE_PALETTE: dict[str, str] = {
    "disease":            "#e07b54",  # orange-red
    "chemical":           "#5b9bd5",  # blue
    "DISEASE":            "#e07b54",
    "CHEMICAL":           "#5b9bd5",
    "drug":               "#9b59b6",  # purple
    "gene/protein":       "#27ae60",  # green
    "phenotype":          "#f39c12",  # amber
    "effect/phenotype":   "#f39c12",
    "biological_process": "#16a085",  # teal
    "pathway":            "#2980b9",  # dark blue
    "anatomy":            "#8e44ad",  # violet
    "entity":             "#7ec8a4",  # mint (extracted, untyped)
    "ENTITY":             "#7ec8a4",
    # Domain fallback, keyed by the DECLARED labels (R5). These were
    # "alzheimer"/"stroke"/"general" — a sixth spelling of the retrieval domain
    # vocabulary, reading the same stored `domain` attribute the ingesters
    # write. `_node_color` looks the key up as `domain.lower()`, so a key that
    # is not a declared label silently falls through to grey.
    ALZHEIMERS:           "#e07b54",
    STROKE:               "#5b9bd5",
    GENERAL_HEALTH:       "#7ec8a4",
}

_DEFAULT_COLOR = "#95a5a6"  # grey for unknown types

#: The "no filter" option. Deliberately not a domain label, and asserted by
#: `tests/app/test_graph_explorer.py` to be distinct from every declared one.
_ALL_DOMAINS = "All"

# Node types produced by generic spaCy en_core_web_sm that are NOT biomedical.
# Nodes carrying any of these types are stripped from the display graph.
_NON_BIOMEDICAL_TYPES: frozenset[str] = frozenset({
    "PERSON", "ORG", "GPE", "LOC", "NORP", "FAC",
    "CARDINAL", "ORDINAL", "PERCENT", "MONEY",
    "DATE", "TIME", "EVENT", "LANGUAGE", "LAW",
    "WORK_OF_ART", "PRODUCT",
})

# Domain keyword sets for domain-filter fallback (when node_type not set)
# Keyed by DECLARED domain labels, not by display names. The keys are compared
# against, and returned as, the same vocabulary the retriever matches on; how
# they are SHOWN is `_display_name`'s problem and nothing else's.
_DOMAIN_NODE_KEYWORDS: dict[str, list[str]] = {
    ALZHEIMERS: [
        "apoe", "app", "psen", "trem2", "abca7", "mapt",
        "amyloid", "tau", "lewy", "necroptosis", "microglia",
        "cholinergic", "nmda", "presenilin", "secretase",
        "alzheim", "alzhe", "dementia", "mci",
        "memantine", "donepezil", "donanemab", "lecanemab",
        "csf", "pet", "fdg",
        "alois", "braak",
        "HP:0002511", "MONDO:0004975",
        # Additional biomedical keywords
        "bdnf", "vegf", "mtor", "autophagy", "lysosome",
        "synuclein", "tdp-43", "fus", "granulin", "progranulin",
        "galantamine", "rivastigmine", "cognitive",
        "hippocampus", "entorhinal", "prefrontal",
        "neuritic", "tangle", "plaque", "synapt",
    ],
    STROKE: [
        "stroke", "ischemi", "hemorrhag", "subarachnoid", "lacunar",
        "emboli", "tia", "infarct",
        "cerebrovascular", "cerebral", "wernicke", "broca",
        "aphasia", "apraxia", "dysphagia", "nihss",
        "alteplase", "clopidogrel", "aspirin", "tpa",
        "doppler", "holter", "ecg", "pfo",
        "HP:0001297", "MONDO:0005098",
        # Additional biomedical keywords
        "thrombect", "penumbra", "collateral",
        "rankin", "anticoagul", "warfarin",
        "dabigatran", "rivaroxaban", "apixaban",
        "carotid", "atrial",
    ],
}

_EDGE_COLORS: dict[str, str] = {
    "ontology":      "#f39c12",
    "semantic":      "#27ae60",
    "curated":       "#9b59b6",
    "co-occurrence": "rgba(85,85,119,0.6)",
}
_DEFAULT_EDGE_COLOR = "#3d4757"  # opaque: 3-D lines ignore a see-through colour and drew white over the dots


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_node_color(node_id: str, attrs: dict[str, Any]) -> str:
    """Return a hex color for a node based on its node_type attribute."""
    node_type = attrs.get("node_type", "")
    if node_type and node_type in _NODE_TYPE_PALETTE:
        return _NODE_TYPE_PALETTE[node_type]
    label = str(node_id).lower()
    for domain, keywords in _DOMAIN_NODE_KEYWORDS.items():
        if any(kw in label for kw in keywords):
            return _NODE_TYPE_PALETTE.get(domain.lower(), _DEFAULT_COLOR)
    return _DEFAULT_COLOR


def _display_name(label: str) -> str:
    """How a declared domain label is SHOWN. Derived, so it cannot drift.

    A display string is not a vocabulary: it is a pure function of the label,
    so there is nothing here for a future edit to get out of step with.
    """
    return label.replace("_", " ").title()


def _classify_node_domain(node_id: str, attrs: dict[str, Any]) -> str:
    """The declared domain of a graph node, or `UNSCOPED` if nothing says.

    R5 — this read the same stored `domain` attribute the ingesters write and
    compared it against `("Alzheimer", "alzheimer")` / `("Stroke", "stroke")`,
    a sixth spelling of the one vocabulary. Once ingestion started writing
    `alzheimers`, the stored-tag branch could never match it and the filter
    fell through to keyword guessing on every Alzheimer's node — the same
    silent-inertness R5 is about, one layer up in the UI.

    The stored tag is now trusted whenever it IS a declared label, and the
    keyword scan is the fallback for nodes that carry no usable tag.
    """
    stored = str(attrs.get("domain", ""))
    if is_domain(stored):
        return stored
    label = str(node_id).lower()
    for domain, keywords in _DOMAIN_NODE_KEYWORDS.items():
        if any(kw in label for kw in keywords):
            return domain
    return UNSCOPED


def _node_size(degree: int, min_size: float = 4.0, max_size: float = 15.0) -> float:
    """Map node degree to a Plotly marker size in [min_size, max_size].

    Uses log1p scaling so hub nodes don't overwhelm the visualisation.
    """
    import math
    scaled = math.log1p(degree) * 2.5
    return max(min_size, min(max_size, scaled))


def _load_graph() -> Any:
    """Load the MAO knowledge graph. Returns an empty DiGraph on failure."""
    import networkx as nx
    try:
        from mao.rag.graph_builder import load_graph as _load, clean_graph
        g = _load()
        g = clean_graph(g)  # Remove any non-biomedical nodes
        return g
    except Exception as exc:
        logger.warning("load_graph() failed: %s", exc)
        return nx.DiGraph()


def _compute_layout(
    g: Any,
    layout_choice: str,
) -> dict[Any, tuple[float, float, float]]:
    """Compute 3-D node positions for the requested layout strategy.

    Returns:
        Mapping from node id to (x, y, z) float tuple.
    """
    import math
    import networkx as nx

    if layout_choice == "3D Force":
        pos2d: dict[Any, Any] = nx.spring_layout(g, seed=42, k=0.3)
        degrees = dict(g.degree())
        max_deg = max(degrees.values(), default=1)
        return {
            n: (float(xy[0]), float(xy[1]), degrees.get(n, 0) / max_deg)
            for n, xy in pos2d.items()
        }

    if layout_choice == "3D Sphere":
        nodes = list(g.nodes())
        total = len(nodes)
        pos_sphere: dict[Any, tuple[float, float, float]] = {}
        for i, node in enumerate(nodes):
            # Fibonacci sphere — uniformly distributes points on a unit sphere
            phi = math.acos(1 - 2 * (i + 0.5) / max(total, 1))
            theta = math.pi * (1 + 5 ** 0.5) * i
            pos_sphere[node] = (
                math.sin(phi) * math.cos(theta),
                math.sin(phi) * math.sin(theta),
                math.cos(phi),
            )
        return pos_sphere

    # "2D Spring" — spring layout projected at z=0
    pos2d_spring: dict[Any, Any] = nx.spring_layout(g, seed=42, k=0.3)
    return {n: (float(xy[0]), float(xy[1]), 0.0) for n, xy in pos2d_spring.items()}


#: Node shapes: the kind is never shown by colour alone.
_KIND_SYMBOLS = {"disease": "circle", "chemical": "diamond"}


def _kind(attrs: dict[str, Any]) -> str:
    return str(attrs.get("node_type") or "entity").lower()


def _hover_text(g: Any, n: Any, degree: int) -> str:
    """A node's name, kind, number of links and up to five of the names it is linked with."""
    attrs = dict(g.nodes[n])
    try:
        nbrs = list(dict.fromkeys(list(g.successors(n))[:3] + list(g.predecessors(n))[:2]))[:5]
    except Exception:
        nbrs = []
    lines = [
        f"<b>{n}</b>",
        f"kind: {_kind(attrs)}",
        f"links shown: {degree}",
        f"named with: {', '.join(str(nb) for nb in nbrs) if nbrs else 'none'}",
    ]
    if attrs.get("ontology_id"):
        lines.append(f"id: {attrs['ontology_id']}")
    if attrs.get("source"):
        lines.append(f"source: {attrs['source']}")
    return "<br>".join(lines)


def _build_plotly_figure(
    g: Any,
    pos: dict[Any, tuple[float, float, float]],
) -> Any:
    """Build and return a Plotly Figure with Scatter3d edge and node traces.

    Args:
        g:   NetworkX graph (already sliced to display subset).
        pos: Node-id -> (x, y, z) position mapping.

    Returns:
        plotly.graph_objects.Figure
    """
    import plotly.graph_objects as go
    import plotly.io as pio

    # Python's own json: Plotly would pick orjson, whose 3.13.0 can write past its memory (no fixed version yet).
    pio.json.config.default_engine = "json"

    nodes = list(g.nodes())
    degrees = dict(g.degree())

    # --- Edge trace ---------------------------------------------------------
    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    edge_z: list[float | None] = []

    for u, v, _edata in g.edges(data=True):
        x0, y0, z0 = pos.get(u, (0.0, 0.0, 0.0))
        x1, y1, z1 = pos.get(v, (0.0, 0.0, 0.0))
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        edge_z.extend([z0, z1, None])

    edge_trace = go.Scatter3d(
        x=edge_x,
        y=edge_y,
        z=edge_z,
        mode="lines",
        line={"width": 1, "color": _DEFAULT_EDGE_COLOR},
        hoverinfo="none",
        showlegend=False,
        name="edges",
    )

    # --- Node traces: one per kind, so that each has a legend entry, a colour and a shape of its own ---------
    by_look: dict[tuple[str, str], list[Any]] = {}
    for n in nodes:
        attrs = dict(g.nodes[n])
        look = (_kind(attrs), _get_node_color(str(n), attrs))
        by_look.setdefault(look, []).append(n)

    node_traces = [
        go.Scatter3d(
            x=[pos.get(n, (0.0, 0.0, 0.0))[0] for n in members],
            y=[pos.get(n, (0.0, 0.0, 0.0))[1] for n in members],
            z=[pos.get(n, (0.0, 0.0, 0.0))[2] for n in members],
            mode="markers",
            marker={
                "size":    [_node_size(degrees.get(n, 0)) for n in members],
                "color":   colour,
                "symbol":  _KIND_SYMBOLS.get(kind, "square"),
                "opacity": 0.9,
                "line":    {"width": 0.5, "color": "rgba(255,255,255,0.2)"},
            },
            text=[str(n) for n in members],
            hovertext=[_hover_text(g, n, degrees.get(n, 0)) for n in members],
            hoverinfo="text",
            showlegend=True,
            name=kind,
        )
        for (kind, colour), members in sorted(by_look.items())
    ]

    # --- Figure layout ------------------------------------------------------
    fig = go.Figure(data=[edge_trace, *node_traces])
    fig.update_layout(
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        scene={
            "bgcolor": "#0e1117",
            "xaxis": {
                "showgrid": False, "zeroline": False,
                "showticklabels": False, "title": "",
            },
            "yaxis": {
                "showgrid": False, "zeroline": False,
                "showticklabels": False, "title": "",
            },
            "zaxis": {
                "showgrid": False, "zeroline": False,
                "showticklabels": False, "title": "",
            },
            "camera": {
                "eye": {"x": 1.4, "y": 1.4, "z": 0.8},
                "up":  {"x": 0.0, "y": 0.0, "z": 1.0},
            },
        },
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        height=560,
        legend={"font": {"color": "#e0e0e0", "size": 14}, "x": 0.01, "y": 0.99, "itemsizing": "constant"},
        hoverlabel={"bgcolor": "#1e1e2e", "font_color": "#e0e0e0"},
    )
    return fig


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def render_graph_explorer() -> None:
    """Render the full graph explorer UI into the current Streamlit context.

    Called by streamlit_app.py inside the 'Graph Explorer' tab.
    Handles MAO_DISABLE_GRAPH=1 and empty-graph edge cases gracefully.

    Does NOT call st.set_page_config() and does NOT import gradio.
    """
    st.markdown("## Links between medical names")
    st.markdown(ABOUT_THE_LINKS)

    # Guard: MAO_DISABLE_GRAPH=1 disables graph loading (HF Spaces CPU constraint)
    if os.getenv("MAO_DISABLE_GRAPH", "0") == "1":
        st.warning(
            "Graph explorer is disabled in this environment "
            "(MAO_DISABLE_GRAPH=1). "
            "Run locally with the full stack to enable it."
        )
        return

    # --- Controls -----------------------------------------------------------
    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([2, 2, 3])

    with ctrl_col1:
        domain_filter: str = st.selectbox(
            "Subject",
            # Derived from the declaration, so the option list and the values
            # `_classify_node_domain` returns cannot disagree. `general_health`
            # is offered now: it is a real corpus category with its own
            # documents, and there was never a reason it could not be filtered.
            options=[_ALL_DOMAINS, *ORDERED_LABELS],
            index=0,
            format_func=lambda option: (
                option if option == _ALL_DOMAINS else _display_name(option)
            ),
            key="ge_domain",
        )  # type: ignore[assignment]

    with ctrl_col2:
        layout_choice: str = st.selectbox(
            "Layout",
            options=["3D Force", "3D Sphere", "2D Spring"],
            index=0,
            key="ge_layout",
        )  # type: ignore[assignment]

    with ctrl_col3:
        max_nodes: int = st.slider(
            "Most names to show",
            min_value=50,
            max_value=500,
            value=200,
            step=50,
            key="ge_max_nodes",
            help="The names with the most links are shown first.",
        )

    # --- Load graph ---------------------------------------------------------
    with st.spinner("Loading knowledge graph..."):
        g = _load_graph()

    if g.number_of_nodes() == 0:
        st.warning(
            "Knowledge graph is empty. Run data ingestion first:\n\n"
            "```bash\npython -m mao.data.ingest_wikipedia\n```"
        )
        return

    # --- Filter non-biomedical nodes (PERSON, GPE, LOC, etc.) ---------------
    display_nodes = [
        n for n in g.nodes()
        if g.nodes[n].get("node_type", "ENTITY") not in _NON_BIOMEDICAL_TYPES
    ]
    if len(display_nodes) < g.number_of_nodes():
        g = g.subgraph(display_nodes).copy()

    # Capture full-graph stats before any slicing
    full_node_count = g.number_of_nodes()
    full_edge_count = g.number_of_edges()

    # --- Domain filter ------------------------------------------------------
    if domain_filter != _ALL_DOMAINS:
        matched: set = {
            n for n in g.nodes()
            if _classify_node_domain(str(n), dict(g.nodes[n])) == domain_filter
        }
        neighbours: set = set()
        for n in matched:
            try:
                neighbours.update(g.successors(n))
                neighbours.update(g.predecessors(n))
            except Exception:
                pass
        keep = matched | neighbours
        if keep:
            g = g.subgraph(keep).copy()
        else:
            st.warning(
                f"No names found for '{_display_name(domain_filter)}'. "
                f"Try '{_ALL_DOMAINS}' or a different subject."
            )
            return

    # --- Cap to max_nodes by degree -----------------------------------------
    top_nodes = sorted(g.degree(), key=lambda x: x[1], reverse=True)[:max_nodes]
    top_node_set = {n for n, _ in top_nodes}
    g = g.subgraph(top_node_set).copy()

    # --- Stats row ----------------------------------------------------------
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Names shown", f"{g.number_of_nodes():,}")
    s2.metric("Links shown", f"{g.number_of_edges():,}")
    s3.metric("Names in the whole graph", f"{full_node_count:,}")
    s4.metric("Links in the whole graph", f"{full_edge_count:,}")

    # --- Layout + render ----------------------------------------------------
    with st.spinner(f"Computing {layout_choice} layout for {g.number_of_nodes()} nodes..."):
        pos = _compute_layout(g, layout_choice)

    try:
        import plotly.graph_objects as go

        fig = _build_plotly_figure(g, pos)
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("The names shown, as a table"):
            st.dataframe(
                [{"name": str(n), "kind": _kind(dict(g.nodes[n])), "links shown": degree}
                 for n, degree in sorted(g.degree(), key=lambda x: (-x[1], str(x[0])))],
                hide_index=True, use_container_width=True,
            )

    except ImportError:
        st.error(
            "plotly is not installed. Add `plotly>=5.18.0` to requirements.txt "
            "and reinstall: `pip install plotly>=5.18.0`"
        )
        return




def build_graph_explorer_tab(*args, **kwargs):
    """Compatibility stub for legacy frontend.py import — does nothing."""
