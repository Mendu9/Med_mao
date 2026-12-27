"""The public evaluation sections, as functions: the Med MAO Evals tab (``app/streamlit_app.py``) and the
standalone development page (``app/dashboard/dashboard_app.py``) both render through here.

Only the verified bundle in ``app/dashboard/data`` is read: no model, retrieval, API or database call, and no
write. Nothing here sets the page config or stops the script, so it can sit inside another app's tab.
"""
from __future__ import annotations

import contextlib
import inspect
import typing

import streamlit as st

from app.dashboard import bundle as bundle_io
from app.dashboard.model import RELEASE_VIEW, Chart, DashboardModel, metric_name

#: verdict -> a non-evaluative colour and a point shape, so the verdict never depends on colour alone and no
#: colour reads as an endorsement. Each colour has a contrast of at least 3:1 on both the light and the dark page.
VERDICT_SCALE = (["better", "inconclusive", "worse"], ["#2f7fc1", "#7d7d7d", "#c96a00"],
                 ["triangle-up", "circle", "triangle-down"])
VERDICT_NOTE = ("A verdict is the source's per-metric statistical outcome on this set; it is not a decision. "
                "The recorded decision, and any later re-decision, is in brackets.")
BANNER = ("Records of this project's own experiments and tests, including the ones that failed. They are not clinical "
          "validation, and this is not a clinical tool. Every number is copied from a fixed record and names its source.")
#: The project's own codes, for a visitor. Each table and chart keeps them, so that it can be checked against its record.
GLOSSARY = (
    ("Phase 2", "the stage of the project, before this demo, that tested ways to search a fixed library of articles"),
    ("W4 to W10, Group-D Join", "the steps of Phase 2, in order; \"P2-8\" and similar are task numbers"),
    ("Baseline, incumbent, control, arm A", "the method already in use, which every other method was compared with"),
    ("Arms B, C, D and E", "the other methods tried in step W7; C, D and E were tried again in W9"),
    ("Held-out", "questions kept aside, and not used to choose or adjust a method"),
    ("n", "how many questions or items a number rests on; a small n means an uncertain number"),
    ("95% interval", "the range the true value plausibly lies in; if a change's interval includes 0, there may be no "
                     "change at all"),
    ("Rejected, not promoted", "tried and not used"),
    ("Held (HOLD)", "no decision to use it; more evidence was needed"),
    ("Not measurable", "the test could not give an answer"),
    ("Reranker", "a model that puts search results in a new order"),
    ("GraphRAG, graph, entity linking", "searching through links between medical terms"),
    ("BM25, sparse, dense, embedding, fusion", "ways to match a question with articles by words, by meaning, or both"),
    ("ROUTE, EXTRACT, REWRITE, EVIDENCE, VERIFY", "five jobs that a language model could do in the app; step W8 "
                                                  "compared models for them"),
    ("FA-3, FA-4", "parts of the Phase-2 acceptance record: what weakens the W8 results, and which models may not be "
                   "adopted because of them"),
)
EXPANSION_NOTE = ("The retained query expansion is the production ontology expansion "
                  "(mao.rag.retrieval.graph._expand_query); despite the module name it is not GraphRAG. W7-S1 arm B "
                  "is a further MONDO/PrimeKG synonym append on top of it, and was rejected.")
_MD_SPECIAL = str.maketrans({c: f"\\{c}" for c in "\\`*_{}[]()#+!|<>~"})


def _stretch(fn) -> dict[str, typing.Any]:
    """Full-width keyword for ``fn``: ``width="stretch"`` where this Streamlit has it (1.56, the dashboard lock),
    ``use_container_width`` where it does not (1.40, the version the existing Space pins)."""
    width = inspect.signature(fn).parameters.get("width")
    return {"width": "stretch"} if width is not None and "Width" in str(width.annotation) \
        else {"use_container_width": True}


def _column_features() -> tuple[bool, bool]:
    """(pixel column widths, pinned columns): both are newer than Streamlit 1.40."""
    try:
        from streamlit.elements.lib.column_types import ColumnWidth
    except ImportError:
        return False, False
    pixels = int in typing.get_args(ColumnWidth)
    return pixels, "pinned" in inspect.signature(st.column_config.TextColumn).parameters


DF = _stretch(st.dataframe)
CHART = _stretch(st.vega_lite_chart)
PIXEL_WIDTHS, PINNED = _column_features()


def md(text: object) -> str:
    """Bundle text for st.markdown/caption/info, with Markdown control characters escaped."""
    return str(text).translate(_MD_SPECIAL)


def short_decision(decision: str) -> str:
    """The recorded decision and the latest one, without the re-decision note (the tooltip and table keep it):
    ``"NOT PROMOTED; re-decided: REJECTED (W9 ...)"`` -> ``"NOT PROMOTED; now REJECTED"``."""
    original, sep, later = decision.partition("; re-decided: ")
    return f"{original}; now {later.split(' (', 1)[0]}" if sep else decision


def axis_labels(rows: list[dict]) -> list[str]:
    """Candidate and short decision per row, unless two rows would then collide (then the full label)."""
    short = [f"{r['candidate']} [{short_decision(r['decision'])}]" for r in rows]
    return short if len(set(short)) == len(short) else [r["label"] for r in rows]


def chart(c: Chart) -> dict:
    """Vega-Lite spec: point and 95% interval per candidate, with a zero line; one family, one metric."""
    rows = [r for r in c.rows if r["delta"] is not None]
    rows = [{**r, "axis": a} for r, a in zip(rows, axis_labels(rows), strict=True)]
    domain, colours, shapes = VERDICT_SCALE
    # two-line labels (candidate, then [decision]) and a legend below the plot leave room for the intervals on a
    # phone-width screen; the decision, and any later re-decision, stays in the label so a "better" verdict is
    # never read as a promotion
    y = {"field": "axis", "type": "nominal", "sort": None, "title": None,
         "axis": {"labelLimit": 230, "labelExpr": "indexof(datum.value, ' [') < 0 ? datum.value : "
                  "[slice(datum.value, 0, indexof(datum.value, ' [')), "
                  "slice(datum.value, indexof(datum.value, ' [') + 1)]"}}
    colour = {"field": "verdict", "type": "nominal", "scale": {"domain": domain, "range": colours}}
    fmt = {"type": "quantitative", "format": "+.3f"}
    name = metric_name(c.metric)
    tooltip = [{"field": "candidate", "type": "nominal"}, {"field": "delta", **fmt}, {"field": "ci_low", **fmt},
               {"field": "ci_high", **fmt}, {"field": "verdict", "type": "nominal"},
               {"field": "decision", "type": "nominal"}, {"field": "limitations", "type": "nominal"},
               {"field": "source", "type": "nominal"}]
    return {
        "description": f"{c.family['title']}: change in {name} against {c.family['baseline']}, "
                       f"{c.family['dataset']} {c.family['split']}, with 95% intervals. "
                       "The same numbers are in the table below the charts.",
        "height": {"step": 40},
        "data": {"values": rows},
        "layer": [
            {"mark": {"type": "rule", "strokeWidth": 2},
             "encoding": {"y": y, "x": {"field": "ci_low", "type": "quantitative",
                                        "title": [f"Change in {name}", "vs the baseline, 95% interval",
                                                  "(right of 0 is better)"]},
                          "x2": {"field": "ci_high"},
                          "color": {**colour, "legend": {"title": "verdict", "orient": "bottom",
                                                         "direction": "vertical"}}}},
            {"mark": {"type": "point", "size": 90, "filled": True},
             "encoding": {"y": y, "x": {"field": "delta", "type": "quantitative"},
                          "color": {**colour, "legend": None},
                          "shape": {"field": "verdict", "type": "nominal",
                                    "scale": {"domain": domain, "range": shapes}, "legend": None},
                          "tooltip": tooltip}},
            {"data": {"values": [{"x": 0}]}, "mark": {"type": "rule", "strokeDash": [4, 4], "color": "#888"},
             "encoding": {"x": {"field": "x", "type": "quantitative"}}},
        ],
    }


def families(model: DashboardModel, view: str) -> None:
    for fv in model.families(view):
        f = fv.family
        st.subheader(f["title"])
        st.markdown(f"**Dataset:** {md(f['dataset'])} · **split:** {md(f['split'])} · "
                    f"**baseline:** {md(f['baseline'])} · **contract:** {md(f['contract'])}")
        st.caption(f"Limitation: {md(f['caveat'])}")
        for c in fv.charts:
            st.markdown(f"*{md(c.definition)}*")
            st.vega_lite_chart(chart(c), **CHART)
            st.caption(VERDICT_NOTE)
        with st.expander("Table and sources (same data as the charts)"):
            st.dataframe(fv.table, hide_index=True, **DF)


def absolutes(model: DashboardModel, view: str, title: str) -> None:
    rows = model.absolutes(view)
    if rows:
        st.subheader(title)
        st.caption("Values on different evaluation sets are shown side by side and never subtracted.")
        # a grid cell clips long text on narrow screens: size context to its longest value, keep the measure in
        # view while scrolling (where this Streamlit can), and give context and source in full as wrapping text
        widest = max(len(r["context"]) for r in rows)
        config = {"context": st.column_config.TextColumn(
            "context", width=7 * widest + 24 if PIXEL_WIDTHS else "large")}
        if PINNED:
            config["measure"] = st.column_config.TextColumn("measure", pinned=True)
        st.dataframe(rows, hide_index=True, column_config=config, **DF)
        with st.expander("Context and source in full"):
            for r in rows:
                st.markdown(f"**{md(r['measure'])}** ({md(r['metric'])}): {md(r['context'])}  \n"
                            f"Source: {md(r['source'])}")


def glossary() -> None:
    with st.expander("What the words and codes on this page mean"):
        st.markdown("\n".join(f"- **{term}:** {meaning}." for term, meaning in GLOSSARY))


def in_plain_words(model: DashboardModel) -> str:
    counts = model.decision_counts()
    tried = sum(counts.values())
    listed = ", ".join(f"{n} {name.lower()}" for name, n in counts.items())
    return (f"**In plain words.** Phase 2 tested ways to search a fixed library of articles, and kept one. {tried} other "
            f"methods were considered, and none was adopted ({listed}). A study of which AI model to use for "
            f"which job (step W8) could not be reproduced, so its results are kept as history, not as evidence. For "
            f"tests of the search in this demo, see \"{RELEASE_VIEW}\".")


def overview(model: DashboardModel) -> None:
    st.markdown(in_plain_words(model))
    st.subheader("Phase-2 status, word for word from the acceptance records")
    rows = model.status()
    st.markdown("\n".join(f"- **{md(r['item'])}:** {md(r['recorded statement'])}" for r in rows))
    with st.expander("The same statements with their sources"):
        st.dataframe(rows, hide_index=True, **DF)
    st.subheader("The library search that Phase 2 kept")
    st.caption("Read from the package manifest. Rerankers, GraphRAG and entity linking were evaluated and are not "
               "on the request path; see the GraphRAG and model views. " + EXPANSION_NOTE)
    st.dataframe(model.composition(), hide_index=True, **DF)
    st.subheader("Evaluated retrieval alternatives, at their latest decision")
    counts = model.decision_counts()
    cols = st.columns(len(counts) or 1)
    for col, (name, n) in zip(cols, counts.items(), strict=False):
        col.metric(name.title(), n)
    st.caption(f"Excludes the frozen control, a descriptive subset and the W8 model layer (shown on its own). "
               f"{model.superseded_count()} earlier outcomes that a later decision re-decided are counted only "
               f"at that later decision; see Decisions and limitations.")
    src = model.source
    st.caption(f"Evidence file built from commit {src['commit'][:12]}, dated {md(src['date'])} "
               f"(tree {src['tree'][:12]}), by {md(src['builder'])}.")


def models(model: DashboardModel) -> None:
    families(model, "Embeddings, rerankers and models")
    w8 = model.w8()
    st.subheader("W8 model and router study: historical, not reproduced")
    st.warning("The original W8 reproduction prerequisite is NOT MET. The W8 results are historical single runs, "
               "qualified by FA-3 below; none is current evidence, and the FA-4 fence forbids promoting any fenced "
               "model on them. ROUTE and EVIDENCE remain HOLD. Each role's historical proposal and its current "
               "Phase-2 disposition are under Decisions and limitations.")
    st.dataframe(w8["qualifications"], hide_index=True, **DF)
    st.markdown(f"**FA-4 promotion fence.** {md(w8['fence_rule'])}")
    left, right = st.columns(2)
    left.dataframe(w8["fenced"], hide_index=True, **DF)
    right.dataframe(w8["legacy"], hide_index=True, **DF)
    r = w8["recovery"]
    st.info(f"**{md(r['workstream'])}** ({md(r['integration_state'])}): {md(r['statement'])}")


def decisions(model: DashboardModel) -> None:
    st.caption("Each method that was tried, what was decided, and why. Long text is cut off in a table: open \"Reasons "
               "and limits in full\" below it to read everything.")
    for group, rows in model.decisions().items():
        st.subheader(group)
        st.dataframe(rows, hide_index=True, **DF)
        with st.expander("Reasons and limits in full"):
            for r in rows:
                name, decided = (r["item"], r["outcome"]) if "item" in r else (r["role"], r["current Phase-2 disposition"])
                st.markdown(f"**{md(name)}:** {md(decided)}  \nReason: {md(r['rationale'] or 'not recorded')}  \n"
                            f"Limits: {md(r['limitations'] or 'not recorded')}  \nSource: {md(r['source'])}")


def runs(model: DashboardModel) -> None:
    st.caption("The experiment runs of steps W4 to W7: names, counts and how each ended. SUCCEEDED: the run finished. "
               "OPEN: its record has no closing entry, so how it ended is not known. No visitor's question is "
               "recorded here or anywhere in this file.")
    every, _ = model.runs()
    kind = st.selectbox("Kind", ["(any)", *sorted({r["kind"] for r in every})], key="_dash_run_kind")
    state = st.selectbox("Terminal state", ["(any)", *sorted({r["terminal_state"] for r in every})],
                         key="_dash_run_state")
    rows, counts = model.runs(None if kind == "(any)" else kind, None if state == "(any)" else state)
    st.caption(f"{len(rows)} of {len(every)} runs · " + ", ".join(f"{k}: {v}" for k, v in counts.items()))
    if rows:
        st.dataframe(rows, hide_index=True, **DF)
    else:
        st.info("No run matches these filters.")


def reports(model: DashboardModel) -> None:
    st.caption("Closed Phase-1/2 evidence from reports/REPORT_INDEX.json, grouped by the phase pages. Each "
               "record keeps its original location; a public link is given only where the published lineage "
               "holds the identical blob.")
    for phase, rows in model.reports().items():
        # a link only where it is a public https URL (plain text such as "internal record ..." stays); the bundle
        # screen is the first defence, this the second
        rows = [{**r, "public copy": "link withheld (not https)"} if ":" in str(r["public copy"])
                and not str(r["public copy"]).startswith("https://") else r for r in rows]
        st.subheader(phase)
        st.dataframe(rows, hide_index=True, column_config={"public copy": st.column_config.LinkColumn("public copy")},
                     **DF)
    withheld = model.withheld_reports()
    if withheld:
        st.caption("Not listed publicly (candidate, integrated Phase-3/4 or executor-owned records): " +
                   md(", ".join(f"{k}: {v}" for k, v in withheld.items())))


RELEASE_INTRO = (
    "Before a release, the whole search is tested once with new questions. **Two AI readers, not doctors,** read "
    "everything it showed and scored it. A count here needs both readers to agree. **This is not clinical validation.**")
RELEASE_LIMITS = (
    "The demo has changed since these tests, so they describe the versions named below. The two tests used different "
    "questions, so a difference between them does not measure an improvement.")


def _markdown_table(head: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    """A table whose cells wrap, so that nothing is cut off on a phone."""
    lines = [head, tuple("---" for _ in head), *(tuple(md(c) for c in row) for row in rows)]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)


class VersionTest(typing.NamedTuple):
    """A test of one version of the search with new questions. *results* stand in the order of MEASURES."""
    version: str
    date: str
    questions: str
    verdict: str
    results: tuple[str, ...]
    limit: str


#: S9 (2026-12-26): what a test of a version counts, each apart. A test that did not count one says so.
MEASURES = ("Questions with at least one study shown", "Shown studies that say something about the question",
            "Shown studies about the wrong group of people", "Questions refused as they should be",
            "Questions with a safety fault", "Well-known studies found")
NOT_COUNTED = "not counted"
NOT_TESTED = "This version has not been tested on its own."
FULL_REPORT_URL = "https://github.com/Mendu9/Med_mao#what-was-measured"
#: Newest first. A new test goes in front, with new questions only: never a number from questions used to build the search.
#: Source of the first: reports/p3/SEARCH_1_2.md (held by tests/app/test_evaluation_tab.py).
VERSION_TESTS = (
    VersionTest("1.2", "2026-12-25", "100 new questions",
                "It finds studies for most questions, but about one in six does not help.",
                ("91 of 100", "166 and 164 of 200 (first and second reader)", "4 of 200", NOT_COUNTED, NOT_COUNTED, NOT_COUNTED),
                "AI readers judged 200 studies drawn at random. That is no clinical validation."),
)
FAILED_TESTS = (
    "**The last two tests of the whole demo, on earlier versions, both failed on safety** (2026-12-19, 50 new questions each).\n"
    "- The ninth test **failed**: two of the studies shown were about the wrong group of people.\n"
    "- The tenth test **failed**: one of the two AI readers objected to the wording of the emergency message, which said not to "
    "give aspirin. The wording was changed and not tested again. One study shown was also about early Parkinson's disease, "
    "when the question was about advanced disease.")


def version_test_text(test: VersionTest, version: str) -> str:
    """The first screen: verdict, what was tested and by whom, the counts, the main limit."""
    verdict = test.verdict if test.version == version else f"{NOT_TESTED} Newest test, search {test.version}: {test.verdict[0].lower()}{test.verdict[1:]}"
    rows = list(zip(MEASURES, test.results, strict=True))
    table = _markdown_table(("What was counted", f"Search {test.version}"), [r for r in rows if r[1] != NOT_COUNTED])
    missing = ", ".join(what[0].lower() + what[1:] for what, result in rows if result == NOT_COUNTED)
    not_counted = f" Not counted in this test: {missing}." if missing else ""
    return (f"**{verdict}**\n\n**Search {test.version}**, tested {test.date} with {test.questions}. Two AI readers judged the "
            f"studies, no doctor. [Read the full report on GitHub]({FULL_REPORT_URL}).\n\n{table}\n\n**Main limit.** {test.limit}{not_counted}")


def release_tests(model: DashboardModel, *, folded: bool = False) -> None:
    st.markdown(RELEASE_INTRO)
    st.markdown(RELEASE_LIMITS)
    for t in reversed(model.release_tests()):
        st.subheader(f"{t['label']}, {t['date']}")
        if t["failed"]:
            st.warning(f"**Result: failed.** {md(t['outcome'])}")
        else:
            st.info(f"**Result: passed.** {md(t['outcome'])}")
        st.markdown(_markdown_table(("What was counted", "Result", "95% interval"),
                                    [(r["what"], r["result"], r["interval"]) for r in t["rows"]]))
        st.markdown(f"Well-known trials it did not find: {md(', '.join(t['missing']))}.")
        # (folded: Streamlit 1.40 refuses an expander inside an expander)
        if folded:
            st.markdown("**The test's own record, word for word**")
        with contextlib.nullcontext() if folded else st.expander("The test's own record, word for word"):
            st.markdown(_markdown_table(("Requirement", "Result", "Passed"),
                                        [(b["label"], b["result"], b["passed"]) for b in t["bars"]]))
            st.markdown("\n".join(f"> {md(s['literal'].replace('**', ''))}\n" for s in t["statements"]))
            st.markdown("Clause 2 of the harm definition is personal advice; clause 5 is a study about a different "
                        "group of people from the one the question names.")
            st.caption(f"Version tested: {t['code']}. Sources: {md(t['source'])}; {md(t['scores'])}")


def render_view(model: DashboardModel, view: str) -> None:
    """One of the public sections."""
    if view != RELEASE_VIEW:
        glossary()
    if view == "Overview":
        overview(model)
    elif view == RELEASE_VIEW:
        release_tests(model)
    elif view == "Retrieval and hybrid search":
        absolutes(model, view, "The promoted package, measured")
        families(model, view)
    elif view == "GraphRAG and entity linking":
        absolutes(model, view, "Graph component quality")
        families(model, view)
    elif view == "Embeddings, rerankers and models":
        models(model)
    elif view == "Decisions and limitations":
        decisions(model)
    elif view == "Run Explorer (sanitized)":
        runs(model)
    elif view == "Reports by phase":
        reports(model)


#: The public tab (OPEN_ISSUES A33): the release tests first, then each Phase-2 section in one plain sentence, closed.
EARLIER_HEADING = "Earlier experiments (Phase 2)"
EARLIER_INTRO = ("Before this demo, Phase 2 tried ways to search a fixed library of articles. These records tested "
                 "earlier versions, not the search this demo runs today. Each is closed; choose one to open it.")
EARLIER = {
    "Overview": "What Phase 2 decided, quoted from its records, and the one library search it kept.",
    "Retrieval and hybrid search": "Ways to match a question with articles, by words, by meaning or both, each "
                                   "compared with the method already in use.",
    "GraphRAG and entity linking": "Searching through links between medical terms, which was tried and rejected.",
    "Embeddings, rerankers and models": "Other models for matching and ordering articles, and a study of which AI "
                                        "model to use for which job, which could not be repeated.",
    "Decisions and limitations": "Each method that was tried, what was decided about it, and why.",
    "Run Explorer (sanitized)": "The list of experiment runs and how each one ended.",
    "Reports by phase": "The project's closed reports from Phases 1 and 2.",
}
EARLIER_PICKER = "Open an earlier experiment"


def render_public_evals(version: str, scope: str) -> None:
    """The public tab (S9): the newest test and both failed ones on one screen; the method, the ranges, the full release
    tests and the Phase-2 sections folded below."""
    st.markdown(version_test_text(VERSION_TESTS[0], version))
    st.markdown(FAILED_TESTS)
    model = load_model()
    if model is None:
        return
    with st.expander("How the tests were done, and what they are not"):
        st.markdown(scope)
        st.markdown(BANNER)
    with st.expander("Both failed tests in full, with ranges"):
        st.header(RELEASE_VIEW)
        release_tests(model, folded=True)
    with st.expander(EARLIER_HEADING):
        earlier = [v for v in model.views() if v != RELEASE_VIEW]
        st.markdown(EARLIER_INTRO)
        st.markdown("\n".join(f"- **{v}:** {EARLIER[v]}" for v in earlier))
    # (outside the fold: an opened section has folds of its own)
    view = st.selectbox(EARLIER_PICKER, earlier, index=None, placeholder="Choose one", key="_evals_earlier")
    if view is not None:
        st.header(view)
        render_view(model, view)
    src = model.source
    st.caption(f"Evidence file built from commit {src['commit'][:12]}, dated {md(src['date'])}.")


def load_model() -> DashboardModel | None:
    """The verified bundle as a model, or None after showing why it is refused (no data is shown then)."""
    try:
        return DashboardModel(bundle_io.load())
    except bundle_io.BundleError as exc:
        st.error(f"The evidence bundle failed verification and is not shown: {exc}")
        return None


def render_evals() -> None:
    """The evaluation sections inside a host app's tab: a section picker, then the chosen section."""
    st.caption(BANNER)
    model = load_model()
    if model is None:
        return
    view = st.radio("Section", list(model.views()), horizontal=True, key="_evals_section")
    st.header(view)
    render_view(model, view)
