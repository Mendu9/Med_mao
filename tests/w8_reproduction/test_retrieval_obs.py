"""Retrieval integrity fault injection (protocol 1.2.8: Retrieval integrity, Qdrant observation scope; tests
(d), (g)). The REAL pinned ``native_hybrid_search`` / ``_expand_query`` run against fakes: no Qdrant service, no
encoder, no network."""
from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import httpx
import networkx as nx
import pytest
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException

from scripts.w8_repro.failures import FailureKind
from scripts.w8_repro.retrieval_obs import Observer, check_graph_identity, observe, observed_query


def _graph(nodes: int) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    for i in range(nodes):
        g.add_node(f"n{i}", name=f"term{i}")
    return g


@pytest.fixture()
def fake_retrieval(monkeypatch) -> SimpleNamespace:
    """Fakes for the pinned retrieval path's I/O; the pinned control flow itself is real."""
    import mao.rag.ontology_loader as ontology
    import mao.rag.retrieval.graph as graph
    import mao.rag.retrieval.hybrid as hybrid

    state = SimpleNamespace(points=[SimpleNamespace(id=1, score=0.9, payload={"doc_id": "D1", "text": "t"}),
                                    SimpleNamespace(id=2, score=0.8, payload={"doc_id": "D2", "text": "t"})],
                            raise_qp=None, graph_nodes=3, synonym_raise=None, synonyms={})
    client = object.__new__(QdrantClient)

    def query_points(self: Any, *args: Any, **kwargs: Any) -> Any:
        if state.raise_qp is not None:
            raise state.raise_qp
        return SimpleNamespace(points=state.points)

    def build_synonym_map(g: Any) -> dict[str, str]:
        if state.synonym_raise is not None:
            raise state.synonym_raise
        return state.synonyms

    monkeypatch.setattr(QdrantClient, "query_points", query_points)
    monkeypatch.setattr(QdrantClient, "get_aliases", lambda self, *a, **k: SimpleNamespace(aliases=[]))
    monkeypatch.setattr(graph, "load_graph", lambda *a, **k: _graph(state.graph_nodes))
    monkeypatch.setattr(ontology, "build_synonym_map", build_synonym_map)
    monkeypatch.setattr(hybrid, "_read_client", lambda: client)
    monkeypatch.setattr(hybrid, "check_serving", lambda c, p, force=False: "target")
    monkeypatch.setattr(hybrid, "_package_vocabulary", lambda p: {})
    monkeypatch.setattr(hybrid, "query_vector", lambda q, v, t: SimpleNamespace(indices=[], values=[]))
    monkeypatch.setattr(hybrid, "embed_query", lambda q: [0.0, 0.0, 0.0, 0.0])
    return state


def _search(query: str) -> list[str]:
    from mao.rag.retrieval import pipeline
    from mao.rag.retrieval.graph import _expand_query
    from mao.rag.retrieval.hybrid import native_hybrid_search

    package = pipeline.promoted_package()
    chunks = native_hybrid_search(_expand_query(query), package, depth=10)
    return [str(c["doc_id"]) for c in chunks]


def test_a_successful_retrieval_without_fallback_passes(fake_retrieval: SimpleNamespace) -> None:
    observer = Observer()
    with observe(observer):
        ranking, obs = observed_query(observer, "q1", lambda: _search("asthma"))
    assert ranking == ["D1", "D2"]
    assert obs.problems() == []                     # an empty synonym map is the frozen outcome, not a failure


def test_a_vector_store_failure_is_no_longer_swallowed_into_an_empty_list(fake_retrieval: SimpleNamespace,
                                                                         monkeypatch) -> None:
    """D-03 v1 (SR-01): the leg used to return [] here, which this observer existed to catch (check3/check4).
    It now raises a typed PackageUnavailable after its bounded retry, so the failure cannot pass as a ranking;
    the content-free log sink still sees every attempt, by template only. The failed query is STILL recorded,
    so the harness keeps its taxonomy: a vector-store transport failure is TRANSPORT (recoverable, one
    resumption), not UNCLASSIFIABLE (cell not measurable)."""
    import mao.rag.retrieval.hybrid as hybrid

    monkeypatch.setattr(hybrid, "_sleep", lambda seconds: None)
    fake_retrieval.raise_qp = ResponseHandlingException(httpx.ConnectError("down"))
    observer = Observer()
    with observe(observer):
        with pytest.raises(hybrid.PackageUnavailable) as caught:
            observed_query(observer, "q1", lambda: _search("asthma"))
        templates = [r["template"] for r in observer._sink]  # type: ignore[attr-defined]
    assert caught.value.classification == "transient"
    [obs] = observer.queries                         # recorded although it raised
    problems = " ".join(obs.problems())
    assert "check3" in problems and "check4" in problems
    assert obs.failure_cause() is FailureKind.TRANSPORT
    failed = [t for t in templates if t.startswith("native hybrid search failed")]
    assert len(failed) == hybrid.DEFAULT_RETRIEVAL_ATTEMPTS
    assert "down" not in " ".join(templates)         # templates only, never the message


def test_the_harness_classifies_a_raised_transport_failure_as_transport(fake_retrieval: SimpleNamespace,
                                                                         monkeypatch) -> None:
    """End to end through the scoring pass and the unit's failure classification (execute._retrieval_failures):
    a Qdrant blip that outlives the retry budget must resume the cell (TRANSPORT), not end it (UNCLASSIFIABLE)."""
    import mao.rag.retrieval.hybrid as hybrid
    from scripts.w8_repro.execute import _retrieval_failures
    from scripts.w8_repro.rewrite_scoring import run_pass

    monkeypatch.setattr(hybrid, "_sleep", lambda seconds: None)
    fake_retrieval.raise_qp = ResponseHandlingException(httpx.ConnectError("down"))
    observer = Observer()
    with observe(observer):
        result = run_pass(["q1"], {"q1": "asthma"}, package_digest="d", retrieve=lambda q: _search(q),
                          score=lambda ranking, qid: {}, observer=observer, append_ranking=lambda k, r: None,
                          checkpoint=lambda qid, entry: None)
    assert result.raised == {"q1": "PackageUnavailable"}
    assert _retrieval_failures(result.failed, observer) == [FailureKind.TRANSPORT]


def test_a_raised_transient_package_failure_without_a_query_record_is_transport() -> None:
    """A transient failure before any query_points call (e.g. the serving check) is classified from the
    raised PackageUnavailable(classification="transient") itself."""
    from scripts.w8_repro.retrieval_obs import QueryObservation

    obs = QueryObservation("q1", raised="transient")
    assert obs.failure_cause() is FailureKind.TRANSPORT
    assert QueryObservation("q1", raised="serving").failure_cause() is None


def test_a_swallowed_expansion_failure_is_detected(fake_retrieval: SimpleNamespace) -> None:
    fake_retrieval.synonym_raise = RuntimeError("pronto missing")
    observer = Observer()
    with observe(observer):
        ranking, obs = observed_query(observer, "q1", lambda: _search("asthma"))
    assert ranking == ["D1", "D2"]                   # the pinned code fell back to the un-expanded query
    assert any("check2" in p for p in obs.problems())


def test_a_failed_graph_load_is_detected(fake_retrieval: SimpleNamespace) -> None:
    fake_retrieval.graph_nodes = 0
    observer = Observer()
    with observe(observer):
        _ranking, obs = observed_query(observer, "q1", lambda: _search("asthma"))
    assert any("graph not loaded" in p for p in obs.problems())


def test_a_missing_or_empty_ranking_is_detected(fake_retrieval: SimpleNamespace) -> None:
    fake_retrieval.points = []
    observer = Observer()
    with observe(observer):
        ranking, obs = observed_query(observer, "q1", lambda: _search("asthma"))
    assert ranking == [] and any("check4" in p for p in obs.problems())


def test_wrappers_pass_through_and_are_restored_after_an_exception(fake_retrieval: SimpleNamespace) -> None:
    import mao.rag.retrieval.graph as graph

    before = (QdrantClient.__dict__["query_points"], QdrantClient.__dict__["get_aliases"], graph.load_graph)
    error = ResponseHandlingException(httpx.ConnectError("down"))
    fake_retrieval.raise_qp = error
    client = object.__new__(QdrantClient)
    observer = Observer()
    with pytest.raises(KeyError), observe(observer):
        with pytest.raises(ResponseHandlingException) as info:
            client.query_points(collection_name="c")
        assert info.value is error                   # the same exception object
        fake_retrieval.raise_qp = None
        result = client.query_points(collection_name="c")
        assert result.points is fake_retrieval.points  # the same return object
        raise KeyError("leave the scope by an exception")
    after = (QdrantClient.__dict__["query_points"], QdrantClient.__dict__["get_aliases"], graph.load_graph)
    assert after == before


def test_graph_identity_check(monkeypatch, tmp_path) -> None:
    import mao.rag.graph_builder as gb

    assert check_graph_identity({"MAO_DISABLE_GRAPH": "0"}) == []           # "0" is the frozen enabled state
    assert 'MAO_DISABLE_GRAPH is "1"' in check_graph_identity({"MAO_DISABLE_GRAPH": "1"})
    monkeypatch.setattr(gb, "GRAPH_PATH", tmp_path / "missing.json")
    assert "graph file missing" in check_graph_identity({})
    other = tmp_path / "entity_graph.json"
    other.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(gb, "GRAPH_PATH", other)
    assert any("blob id differs" in p for p in check_graph_identity({}))


class TestPackageGuard:
    @pytest.fixture()
    def fake_client(self, monkeypatch) -> SimpleNamespace:
        import qdrant_client

        state = SimpleNamespace(raise_ga=None, target="mao_knowledge__hx_73380376ef0e")

        class FakeClient(QdrantClient):
            def __init__(self, *a: Any, **k: Any) -> None:  # no connection
                pass

        def get_aliases(self: Any) -> Any:
            if state.raise_ga is not None:
                raise state.raise_ga
            return SimpleNamespace(aliases=[SimpleNamespace(alias_name="mao_retrieval",
                                                            collection_name=state.target)])

        monkeypatch.setattr(QdrantClient, "get_aliases", get_aliases)
        monkeypatch.setattr(qdrant_client, "QdrantClient", FakeClient)
        return state

    def test_verified_guard(self, fake_client: SimpleNamespace) -> None:
        from scripts.w8_repro.rewrite_scoring import guarded_package_state

        observer = Observer()
        with observe(observer):
            _state, problem = guarded_package_state(observer)
        assert problem is None

    def test_unreadable_alias_is_classified_by_its_observed_cause(self, fake_client: SimpleNamespace) -> None:
        from scripts.w8_repro.rewrite_scoring import guarded_package_state

        fake_client.raise_ga = ResponseHandlingException(httpx.ConnectTimeout("t"))
        observer = Observer()
        with observe(observer):
            _state, problem = guarded_package_state(observer)
        assert problem == "unreadable:timeout"

    def test_a_moved_alias_is_a_mismatch(self, fake_client: SimpleNamespace) -> None:
        from scripts.w8_repro.rewrite_scoring import guarded_package_state

        fake_client.target = "some_other_collection"
        observer = Observer()
        with observe(observer):
            _state, problem = guarded_package_state(observer)
        assert problem == "mismatch"


def test_log_observation_keeps_the_template_not_the_formatted_message(fake_retrieval: SimpleNamespace) -> None:
    observer = Observer()
    with observe(observer):
        _ranking, obs = observed_query(observer, "q1", lambda: (logging.getLogger("mao.rag.retrieval.graph")
                                                               .debug("Query expanded: %s", "patient text"), [])[1])
    flat = repr(obs.to_json())
    assert "patient text" not in flat and "Query expanded: %s" in flat
