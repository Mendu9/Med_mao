"""D-03 HA s.4.5 (T-39, B-4): an outage is not a score.

`run_retrieval_eval` caught every exception as zero results, so an unreachable cluster was published
as MRR 0 and stored. It now propagates, and the operator route answers 503 with the one refusal token.
An evaluation never measures the replica either.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

import pytest
from fastapi import HTTPException

from mao.agents.evidence_refusal import EVIDENCE_REFUSAL
from mao.api.routes import evaluation
from mao.eval import retrieval_metrics
from mao.rag.retrieval import hybrid as hybrid_leg
from mao.rag.retrieval import serving
from mao.trust.egress.gateway import EgressRefused
from tests.rag.reachable_package import reachable_package
from tests.rag.test_ha_seam import Faulty

DATASET = [{"question": "What slows the heart?", "relevant_chunk_ids": ["c3"]},
           {"question": "What is amyloid?", "relevant_chunk_ids": ["c2"]}]
SECRET = "https://cluster.example.invalid:6333"


@pytest.fixture()
def stored(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    kept: list[Any] = []
    monkeypatch.setattr(retrieval_metrics, "load_golden_dataset", lambda *a, **k: list(DATASET))
    monkeypatch.setattr(retrieval_metrics, "_store_retrieval_eval", lambda *a, **k: kept.append(a), raising=True)
    monkeypatch.setattr(hybrid_leg, "_sleep", lambda s: None)
    return kept


def _route() -> Any:
    return asyncio.run(evaluation.eval_retrieval(k=3))


def _assert_503(caught: Any, caplog: pytest.LogCaptureFixture) -> None:
    assert caught.value.status_code == 503
    assert caught.value.detail == {"error": EVIDENCE_REFUSAL}
    assert caught.value.__cause__ is None and caught.value.__suppress_context__
    assert SECRET not in caplog.text


def test_an_outage_is_a_503_and_nothing_is_stored(stored, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    with reachable_package(Faulty(ConnectionError(SECRET))) as r:
        r.client.target = r.package.collection
        with pytest.raises(HTTPException) as caught:
            _route()
    _assert_503(caught, caplog)
    assert stored == []


def test_an_evaluation_refuses_to_measure_the_replica(stored, caplog, monkeypatch) -> None:
    served = serving.ServedChunks([], tier=serving.TIER_REPLICA, reason="transient")
    monkeypatch.setattr("mao.rag.retriever.retrieve", lambda *a, **k: served)
    with pytest.raises(HTTPException) as caught:
        _route()
    _assert_503(caught, caplog)
    assert stored == []


@pytest.mark.parametrize("exc", [EgressRefused("policy"), serving.RetrievalFault("ranking")])
def test_the_other_typed_failures_end_the_run_too(exc: Exception, stored, monkeypatch) -> None:
    def fail(*a: Any, **k: Any) -> Any:
        raise exc

    monkeypatch.setattr("mao.rag.retriever.retrieve", fail)
    with pytest.raises(type(exc)):
        retrieval_metrics.run_retrieval_eval(k=3)
    assert stored == []


def test_a_served_evaluation_still_scores(stored) -> None:
    with reachable_package():
        summary = retrieval_metrics.run_retrieval_eval(k=3)
    assert summary["samples"] == 2 and summary["mrr"] > 0
