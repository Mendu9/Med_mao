"""D-03 v1, rule (e): the measured RE-1 event sequence of a SERVED retrieval is unchanged.

`SEQUENCE_AT_BASE` was recorded by running this file against the base of the D-03 v1 work
(`b7bdcc1`, before any D-03 v1 code change), through the REAL `pipeline.retrieve` and the REAL
`native_hybrid_search` against a reachable faked package. It is the sequence the RE-1 record of
a successful request carries; D-03 v1 must not add, drop or reorder anything in it. The tier
decision and the refusal live on the failure path only.
"""
from __future__ import annotations

from typing import Any

from mao.observability import recorder as rec
from mao.observability import retrieval_observer
from mao.rag.retrieval import pipeline
from tests.rag.reachable_package import reachable_package

#: First request of a process (the serving check runs), then a second inside the TTL (it does not).
SEQUENCE_AT_BASE = [
    ("verification.completed", "retrieve.serving"),
    ("retrieval.completed", "retrieve.fusion"),
    ("rerank.completed", "retrieve.rerank"),
    ("evidence.selected", "retrieve.rerank"),
]
SEQUENCE_AT_BASE_WITHIN_TTL = SEQUENCE_AT_BASE[1:]


def _served(query: str) -> tuple[list[tuple[str, str]], rec.RunRecorder, list[Any]]:
    recorder = rec.RunRecorder()
    uninstall = retrieval_observer.install()
    try:
        with rec.bind(recorder):
            results = pipeline.retrieve(query, top_k=3)
    finally:
        uninstall()
    return [(e.type, e.stage_id) for e in recorder.events], recorder, results


def test_the_success_path_sequence_is_the_base_sequence() -> None:
    with reachable_package() as reachable:
        first, recorder, results = _served("amyloid plaque")
        second, _, again = _served("amyloid plaque")
    assert results and [r.metadata["doc_id"] for r in results] == ["PMC3", "PMC2", "PMC7"]
    assert first == SEQUENCE_AT_BASE
    assert second == SEQUENCE_AT_BASE_WITHIN_TTL
    assert recorder.refused == 0 and recorder.dropped == 0
    assert reachable.client.calls == ["get_aliases", "query_points:mao_retrieval", "query_points:mao_retrieval"]
    assert [r.metadata["doc_id"] for r in again] == [r.metadata["doc_id"] for r in results]


def test_the_serving_check_event_says_it_passed() -> None:
    with reachable_package():
        recorder = rec.RunRecorder()
        with rec.bind(recorder):
            pipeline.retrieve("amyloid", top_k=3)
    serving = [e for e in recorder.events if e.type == "verification.completed"]
    assert [e.attrs for e in serving] == [{"verifier_id": "retrieval.serving_alias", "level": "alias_check",
                                          "passed": True}]
