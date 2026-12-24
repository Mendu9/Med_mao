"""D-03 v1 (SR-01), items 1 and 2: one retrieval seam, a bounded retry, and no empty-list outage.

Every fault here is injected AT THE CLIENT (rule b): a fake `query_points` or `get_aliases` that
raises, a client constructor that cannot build, an alias that moved. Nothing above the client is
replaced, so `pipeline.retrieve`, `native_hybrid_search`, `check_serving` and the egress
authorisation are the production code. Injecting above the seam is how H1 (`check_serving`
outside the `try`, `TimeoutError` not caught) stayed invisible for three review rounds.
"""
from __future__ import annotations

import ast
import dataclasses
import logging
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from mao.observability import recorder as rec
from mao.rag.retrieval import hybrid as hybrid_leg
from mao.rag.retrieval import pipeline
from mao.rag.retrieval_package import RetrievalPackageError
from mao.rag.vector_store import VectorStoreError
from scripts.groupd_join import BASELINE
from tests.rag.reachable_package import reachable_package
from tests.rag.test_promoted_retrieval import _FakeClient

ROOT = Path(__file__).resolve().parents[2]
SECRET = "Harold-Nkemdirim-4471"  # a string a transport error might echo back; must never be logged


def _unexpected(status: int) -> UnexpectedResponse:
    return UnexpectedResponse(status, "status", SECRET.encode(), httpx.Headers())


class _Faulty(_FakeClient):
    """The fake cluster, with a fault programme: each entry is raised by the next call, then healthy."""

    def __init__(self, target: str | None, *, query: list[BaseException] | None = None,
                 aliases: list[BaseException] | None = None) -> None:
        super().__init__(target)
        self.query_faults = list(query or [])
        self.alias_faults = list(aliases or [])

    def get_aliases(self) -> Any:
        if self.alias_faults:
            self.calls.append("get_aliases:failed")
            raise self.alias_faults.pop(0)
        return super().get_aliases()

    def query_points(self, **kwargs: Any) -> Any:
        if self.query_faults:
            self.calls.append("query_points:failed")
            self.kwargs = kwargs
            raise self.query_faults.pop(0)
        return super().query_points(**kwargs)


@pytest.fixture()
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    slept: list[float] = []
    monkeypatch.setattr(hybrid_leg, "_sleep", slept.append)
    monkeypatch.setattr(hybrid_leg, "_random", lambda: 1.0)
    monkeypatch.delenv(hybrid_leg.RETRIEVAL_ATTEMPTS_ENV, raising=False)
    monkeypatch.delenv(hybrid_leg.RETRIEVAL_DEADLINE_ENV, raising=False)
    return slept


def _always(exc: BaseException, n: int = 20) -> list[BaseException]:
    return [exc] * n


TRANSIENT_FAULTS = [
    pytest.param(TimeoutError("timed out"), id="TimeoutError"),
    pytest.param(ConnectionError("refused"), id="ConnectionError"),
    pytest.param(ResponseHandlingException(httpx.ConnectError(SECRET)), id="ResponseHandlingException"),
    pytest.param(_unexpected(503), id="UnexpectedResponse-503"),
]


class TestAQueryFaultIsAPackageFailureNotAnEmptyList:
    @pytest.mark.parametrize("fault", TRANSIENT_FAULTS)
    def test_a_transient_fault_is_retried_then_raised_as_package_unavailable(self, fault, no_sleep) -> None:
        with reachable_package(_Faulty(None)) as r:
            r.client.target = r.package.collection
            r.client.query_faults = _always(fault)
            with pytest.raises(hybrid_leg.PackageUnavailable) as caught:
                pipeline.retrieve("amyloid", top_k=3)
        assert caught.value.classification == "transient"
        assert r.client.calls.count("query_points:failed") == hybrid_leg.DEFAULT_RETRIEVAL_ATTEMPTS
        assert len(no_sleep) == hybrid_leg.DEFAULT_RETRIEVAL_ATTEMPTS - 1
        # one forced serving re-check per call, not per attempt
        assert r.client.calls.count("get_aliases") == 2

    def test_a_deterministic_fault_is_not_retried(self, no_sleep) -> None:
        with reachable_package(_Faulty(None)) as r:
            r.client.target = r.package.collection
            r.client.query_faults = _always(_unexpected(400))
            with pytest.raises(hybrid_leg.PackageUnavailable) as caught:
                pipeline.retrieve("amyloid", top_k=3)
        assert caught.value.classification == "unknown"
        assert r.client.calls.count("query_points:failed") == 1 and no_sleep == []

    def test_a_transient_fault_that_clears_is_served(self, no_sleep) -> None:
        with reachable_package(_Faulty(None)) as r:
            r.client.target = r.package.collection
            r.client.query_faults = [TimeoutError("slow"), ConnectionError("reset")]
            results = pipeline.retrieve("amyloid", top_k=3)
        assert [x.metadata["doc_id"] for x in results] == ["PMC3", "PMC2", "PMC7"]
        assert r.client.calls.count("query_points:failed") == 2 and len(no_sleep) == 2

    def test_the_retry_sends_the_measured_query_unchanged(self, no_sleep) -> None:
        with reachable_package(_Faulty(None)) as r:
            r.client.target = r.package.collection
            r.client.query_faults = [TimeoutError("slow")]
            sent: list[dict[str, Any]] = []
            real = r.client.query_points

            def spy(**kwargs: Any) -> Any:
                sent.append(kwargs)
                return real(**kwargs)

            r.client.query_points = spy
            pipeline.retrieve("amyloid", top_k=3)
        assert len(sent) == 2 and sent[0] == sent[1]

    def test_a_query_that_served_zero_hits_is_an_answer_not_a_failure(self) -> None:
        class Empty(_FakeClient):
            def query_points(self, **kwargs: Any) -> Any:
                self.calls.append("query_points:empty")
                return SimpleNamespace(points=[])

        with reachable_package(Empty("unused")) as r:
            r.client.target = r.package.collection
            assert pipeline.retrieve("amyloid", top_k=3) == []


class TestEveryPreQueryStepMapsInsideTheSeam:
    """H1: a failure BEFORE the query is still a package failure, and is still typed."""

    @pytest.mark.parametrize("fault", TRANSIENT_FAULTS)
    def test_the_first_serving_check_failing_is_a_package_failure(self, fault, no_sleep) -> None:
        with reachable_package(_Faulty(None, aliases=[fault])) as r:
            r.client.target = r.package.collection
            with pytest.raises(hybrid_leg.PackageUnavailable) as caught:
                pipeline.retrieve("amyloid", top_k=3)
        assert caught.value.classification == "transient"
        assert not any(c.startswith("query_points") for c in r.client.calls)

    def test_a_moved_alias_is_a_serving_failure(self) -> None:
        with reachable_package(_FakeClient("mao_knowledge__dx_decoy0000000")):
            with pytest.raises(hybrid_leg.PackageUnavailable) as caught:
                pipeline.retrieve("amyloid", top_k=3)
        assert caught.value.classification == "serving"
        assert isinstance(caught.value.__cause__, hybrid_leg.PackageServingError)

    def test_an_alias_that_moves_after_a_failed_query_is_a_serving_failure(self, no_sleep) -> None:
        with reachable_package(_Faulty(None)) as r:
            r.client.target = r.package.collection
            pipeline.retrieve("amyloid", top_k=3)
            r.client.target = "mao_knowledge__dx_decoy0000000"
            r.client.query_faults = [TimeoutError("slow")]
            with pytest.raises(hybrid_leg.PackageUnavailable) as caught:
                pipeline.retrieve("amyloid", top_k=3)
        assert caught.value.classification == "serving"
        assert r.client.calls.count("query_points:failed") == 1  # a moved alias is never retried

    def test_a_missing_credential_is_a_package_failure(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from mao.rag import vector_store

        def no_credentials() -> Any:
            raise VectorStoreError("VECTOR_BACKEND=qdrant requires QDRANT_CLUSTER_ENDPOINT and QDRANT_API_KEY")

        real_read_client = hybrid_leg._read_client
        with reachable_package() as r:
            r.mp.setattr(hybrid_leg, "_read_client", real_read_client)
            r.mp.setattr(hybrid_leg, "_client", None)
            r.mp.setattr(vector_store, "cfg", dataclasses.replace(vector_store.cfg, qdrant_api_key=""))
            r.mp.setattr(hybrid_leg, "build_qdrant_client", vector_store.build_qdrant_client)
            with pytest.raises(hybrid_leg.PackageUnavailable) as caught:
                pipeline.retrieve("amyloid", top_k=3)
            r.mp.setattr(hybrid_leg, "build_qdrant_client", no_credentials)
            with pytest.raises(hybrid_leg.PackageUnavailable):
                pipeline.retrieve("amyloid", top_k=3)
        assert isinstance(caught.value.__cause__, VectorStoreError)

    def test_a_package_that_does_not_verify_is_a_package_failure(self, tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
        with reachable_package() as r:
            r.mp.setattr(pipeline, "_package", None)
            r.mp.setattr(pipeline, "PROMOTED_PACKAGE_PATH", tmp_path / "absent.json")
            with pytest.raises(hybrid_leg.PackageUnavailable) as caught:
                pipeline.retrieve("amyloid", top_k=3)
        assert isinstance(caught.value.__cause__, RetrievalPackageError)

    def test_no_verified_corpus_is_a_serving_failure(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        real_vocabulary = hybrid_leg._package_vocabulary
        with reachable_package() as r:
            r.mp.setattr(hybrid_leg, "_package_vocabulary", real_vocabulary)
            r.mp.setattr(hybrid_leg, "_vocabulary", None)
            r.mp.setattr("mao.rag.retrieval.sparse._verified_texts", None)
            # Not `DATA_DIR`: a machine with a .env and a machine without one must see the same thing.
            r.mp.setattr("mao.rag.retrieval.sparse.VOCABULARY_PATH", tmp_path / "absent.txt")
            with pytest.raises(hybrid_leg.PackageUnavailable) as caught:
                pipeline.retrieve("amyloid", top_k=3)
        assert caught.value.classification == "serving"

    def test_the_composed_message_names_types_only(self, no_sleep) -> None:
        with reachable_package(_Faulty(None, aliases=[ConnectionError(SECRET)])) as r:
            r.client.target = r.package.collection
            with pytest.raises(hybrid_leg.PackageUnavailable) as caught:
                pipeline.retrieve("amyloid", top_k=3)
        assert SECRET not in str(caught.value) and "ConnectionError" in str(caught.value)


class TestAnAuthorisationRefusalIsNotAPackageFailure:
    def test_egress_refused_propagates_unchanged_and_is_never_retried(self, no_sleep,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
        from mao.trust.egress.gateway import EgressRefused

        def refuse(texts: Any) -> None:
            raise EgressRefused("vector_store/evidence_search: identifier at egress")

        with reachable_package() as r:
            r.mp.setattr("mao.trust.egress.sinks.authorise_vector_query", refuse)
            with pytest.raises(EgressRefused) as caught:
                pipeline.retrieve("amyloid", top_k=3)
        assert not isinstance(caught.value, hybrid_leg.PackageUnavailable)
        assert r.client.calls == [] and no_sleep == []

    def test_the_classification_says_authorisation(self) -> None:
        from mao.trust.egress.gateway import EgressRefused

        assert hybrid_leg.classify_failure(EgressRefused("x")) == "authorisation"


class TestTheBudgetIsBounded:
    @pytest.mark.parametrize("raw, expected", [("", 3), ("1", 1), ("0", 3), ("-2", 3), ("x", 3), ("100000", 10)])
    def test_attempts_clamp(self, monkeypatch: pytest.MonkeyPatch, raw: str, expected: int) -> None:
        monkeypatch.setenv(hybrid_leg.RETRIEVAL_ATTEMPTS_ENV, raw)
        assert hybrid_leg.retrieval_attempts() == expected

    @pytest.mark.parametrize("raw, expected", [("", 8.0), ("2.5", 2.5), ("0", 8.0), ("inf", 8.0), ("nan", 8.0),
                                               ("1e9", 30.0), ("x", 8.0)])
    def test_deadline_clamps(self, monkeypatch: pytest.MonkeyPatch, raw: str, expected: float) -> None:
        monkeypatch.setenv(hybrid_leg.RETRIEVAL_DEADLINE_ENV, raw)
        assert hybrid_leg.retrieval_deadline() == expected

    def test_a_spent_deadline_starts_no_further_attempt(self, monkeypatch: pytest.MonkeyPatch,
                                                         no_sleep: list[float]) -> None:
        """The budget runs from the first failure (the first attempt is the measured call and is not
        timed): failures at +0.0 and +0.6 leave budget for a third attempt, which fails at +1.2 and
        spends it, so no fourth attempt starts although ten are allowed."""
        now = [100.0]
        monkeypatch.setattr(hybrid_leg, "_clock", lambda: now[0])
        monkeypatch.setenv(hybrid_leg.RETRIEVAL_ATTEMPTS_ENV, "10")
        monkeypatch.setenv(hybrid_leg.RETRIEVAL_DEADLINE_ENV, "1")

        class Slow(_Faulty):
            def query_points(self, **kwargs: Any) -> Any:
                now[0] += 0.6  # each failing attempt takes 0.6 s of the 1 s budget
                return super().query_points(**kwargs)

        with reachable_package(Slow(None)) as r:
            r.client.target = r.package.collection
            r.client.query_faults = _always(TimeoutError("slow"))
            with pytest.raises(hybrid_leg.PackageUnavailable):
                pipeline.retrieve("amyloid", top_k=3)
        assert r.client.calls.count("query_points:failed") == 3
        assert all(0 <= s <= 1.0 for s in no_sleep)

    def test_a_backoff_never_sleeps_past_what_is_left(self, monkeypatch: pytest.MonkeyPatch,
                                                       no_sleep: list[float]) -> None:
        now = [100.0]

        def sleep(seconds: float) -> None:
            no_sleep.append(seconds)
            now[0] += seconds

        monkeypatch.setattr(hybrid_leg, "_clock", lambda: now[0])
        monkeypatch.setattr(hybrid_leg, "_sleep", sleep)
        monkeypatch.setenv(hybrid_leg.RETRIEVAL_ATTEMPTS_ENV, "10")
        monkeypatch.setenv(hybrid_leg.RETRIEVAL_DEADLINE_ENV, "0.3")
        with reachable_package(_Faulty(None)) as r:
            r.client.target = r.package.collection
            r.client.query_faults = _always(TimeoutError("slow"))
            with pytest.raises(hybrid_leg.PackageUnavailable):
                pipeline.retrieve("amyloid", top_k=3)
        assert no_sleep and sum(no_sleep) <= 0.3 + 1e-9


class TestNothingOfTheFailureLeaks:
    def test_no_exception_message_is_logged_on_recovery(self, caplog: pytest.LogCaptureFixture,
                                                        no_sleep) -> None:
        caplog.set_level(logging.DEBUG)
        faults = [ResponseHandlingException(httpx.ConnectError(SECRET)), ConnectionError(SECRET)]
        with reachable_package(_Faulty(None, query=faults)) as r:
            r.client.target = r.package.collection
            assert pipeline.retrieve("amyloid", top_k=3)
        assert SECRET not in caplog.text and "ResponseHandlingException" in caplog.text

    def test_no_exception_message_is_logged_on_exhaustion(self, caplog: pytest.LogCaptureFixture,
                                                          no_sleep) -> None:
        caplog.set_level(logging.DEBUG)
        with reachable_package(_Faulty(None)) as r:
            r.client.target = r.package.collection
            r.client.query_faults = _always(ConnectionError(SECRET))
            with pytest.raises(hybrid_leg.PackageUnavailable):
                pipeline.retrieve("amyloid", top_k=3)
        assert SECRET not in caplog.text and "ConnectionError" in caplog.text

    def test_a_failure_is_never_written_to_the_semantic_cache(self, no_sleep) -> None:
        stored: list[Any] = []
        with reachable_package(_Faulty(None)) as r:
            r.client.target = r.package.collection
            r.cache.set = lambda key, value: stored.append(value)
            r.client.query_faults = _always(TimeoutError("slow"))
            with pytest.raises(hybrid_leg.PackageUnavailable):
                pipeline.retrieve("amyloid", top_k=3)
        assert stored == []


class TestTheFailureIsRecordedOutsideTheMeasuredWindow:
    """Rule (e): the failure is ONE declared `fallback` event, and it is really recorded."""

    def test_one_fallback_to_refusal_and_it_is_recorded(self, no_sleep) -> None:
        recorder = rec.RunRecorder()
        with reachable_package(_Faulty(None)) as r, rec.bind(recorder):
            r.client.target = r.package.collection
            r.client.query_faults = _always(TimeoutError("slow"))
            with pytest.raises(hybrid_leg.PackageUnavailable):
                pipeline.retrieve("amyloid", top_k=3)
        fallbacks = [e.attrs for e in recorder.events if e.type == "fallback"]
        assert fallbacks == [{"from": "retrieval.hybrid", "to": "refusal", "reason_token": "transient"}]
        assert recorder.refused == 0
        assert "empty_result" not in str([e.attrs for e in recorder.events])

    def test_a_pre_query_failure_is_recorded_too(self) -> None:
        recorder = rec.RunRecorder()
        with reachable_package(_FakeClient("mao_knowledge__dx_decoy0000000")), rec.bind(recorder):
            with pytest.raises(hybrid_leg.PackageUnavailable):
                pipeline.retrieve("amyloid", top_k=3)
        assert [(e.type, e.attrs.get("passed"), e.attrs.get("to")) for e in recorder.events] == [
            ("verification.completed", False, None),
            ("fallback", None, "refusal"),
        ]
        assert recorder.refused == 0


def _query_calls(source: str) -> list[str]:
    return [ast.dump(node) for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "query_points"]


def test_every_query_the_leg_can_send_is_the_measured_query() -> None:
    """The retry re-sends the baseline call: every `query_points` call in the leg is AST-identical to it."""
    base = subprocess.run(["git", "show", f"{BASELINE}:mao/rag/retrieval/hybrid.py"], cwd=ROOT,
                          capture_output=True, check=True).stdout.decode("utf-8")
    head = (ROOT / "mao" / "rag" / "retrieval" / "hybrid.py").read_text(encoding="utf-8")
    (measured,) = _query_calls(base)
    calls = _query_calls(head)
    assert len(calls) == 2, "the first attempt in native_hybrid_search and the retry in _query_with_retry"
    assert set(calls) == {measured}
