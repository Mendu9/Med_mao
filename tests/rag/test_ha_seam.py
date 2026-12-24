"""D-03 HA (OB-1), rule (b): one seam decides the tier, and every fault is injected at the client.

`mao.rag.retrieval.serving` is the only module that picks a tier. The cloud leg's faults here are the
fake cluster's `query_points` / `get_aliases` raising, or a client that cannot be built; the replica
leg's are real files in a real Qdrant local-mode store (`tests.rag.local_replica`). Nothing above the
client is replaced (T-20 below holds this file and its siblings to that).
"""
from __future__ import annotations

import ast
import copy
import logging
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from mao.observability import recorder as rec
from mao.rag.reranker import RankedChunk
from mao.rag.retrieval import hybrid as hybrid_leg
from mao.rag.retrieval import pipeline, serving
from mao.rag.retrieval_package import RetrievalPackageError
from mao.trust.egress.gateway import EgressRefused
from tests.rag.reachable_package import reachable_package
from tests.rag.test_promoted_retrieval import _FakeClient

ROOT = Path(__file__).resolve().parents[2]
SECRET = "Harold-Nkemdirim-4471"  # synthetic; a string an exception might echo back

CLIENT_FAULTS = [
    ("timeout", "transient", TimeoutError("timed out")),
    ("connection", "transient", ConnectionError("refused")),
    ("response_handling", "transient", ResponseHandlingException(httpx.ConnectError("down"))),
    ("unexpected_503", "transient", UnexpectedResponse(503, "status", b"", httpx.Headers())),
    ("unexpected_400", "unknown", UnexpectedResponse(400, "status", b"", httpx.Headers())),
]
FAULT_PARAMS = [pytest.param(kind, exc, id=name) for name, kind, exc in CLIENT_FAULTS]


class Faulty(_FakeClient):
    """The fake cluster, every query (or alias listing) raising *fault*."""

    def __init__(self, fault: BaseException, *, at: str = "query") -> None:
        super().__init__(None)
        self.fault, self.at = fault, at

    def get_aliases(self) -> Any:
        if self.at == "aliases":
            raise self.fault
        return super().get_aliases()

    def query_points(self, **kwargs: Any) -> Any:
        if self.at == "query":
            raise self.fault
        return super().query_points(**kwargs)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hybrid_leg, "_sleep", lambda seconds: None)


def down(fault: BaseException, **kwargs: Any):
    """A reachable package whose cluster fails with *fault*."""
    return reachable_package(Faulty(fault, **kwargs))


class TestTheCloudLeg:
    def test_a_served_list_is_tier_cloud(self) -> None:  # T-36
        with reachable_package() as r:
            hit = pipeline.retrieve("amyloid", top_k=3)
        assert isinstance(hit, serving.ServedChunks) and isinstance(hit, list)
        assert (hit.tier, hit.reason) == (serving.TIER_CLOUD, "") and len(hit) == 3
        assert r.client.calls

    def test_zero_hits_is_an_answer_at_tier_cloud_and_the_replica_is_not_asked(self, monkeypatch) -> None:  # T-03
        asked: list[str] = []
        monkeypatch.setattr("mao.trust.egress.sinks.authorise_vector_query", lambda texts: asked.extend(texts))

        class Empty(_FakeClient):
            def query_points(self, **kwargs: Any) -> Any:
                return SimpleNamespace(points=[])

        with reachable_package(Empty(None)) as r:
            r.client.target = r.package.collection
            out = pipeline.retrieve("amyloid", top_k=3)
        assert out == [] and out.tier == serving.TIER_CLOUD
        assert len(asked) == 1  # the cloud leg's one authorisation; no second leg ran

    def test_a_cached_list_is_tier_cloud(self) -> None:  # T-36
        stored = [RankedChunk(text="t", score=0.5, metadata={"chunk_id": "c1"})]
        with reachable_package() as r:
            r.cache.get = lambda key: stored
            out = pipeline.retrieve("amyloid", top_k=3)
        assert isinstance(out, serving.ServedChunks) and out.tier == serving.TIER_CLOUD and out == stored

    def test_what_the_cache_stores_is_a_list_json_and_pickle_accept(self) -> None:
        with reachable_package() as r:
            kept: list[Any] = []
            r.cache.set = lambda key, value: kept.append(value)
            pipeline.retrieve("amyloid", top_k=3)
        assert kept and type(kept[0]) is list


class TestNoReplicaIsExactlyV1:
    @pytest.mark.parametrize("kind, fault", FAULT_PARAMS)
    def test_a_client_fault_is_package_unavailable(self, kind: str, fault: BaseException) -> None:  # T-01, second half
        with down(fault) as r:
            r.client.target = r.package.collection
            with pytest.raises(hybrid_leg.PackageUnavailable) as caught:
                pipeline.retrieve("amyloid", top_k=3)
        assert caught.value.classification == kind

    def test_one_fallback_event_to_refusal(self) -> None:
        recorder = rec.RunRecorder()
        with down(TimeoutError("x")) as r, rec.bind(recorder):
            r.client.target = r.package.collection
            with pytest.raises(hybrid_leg.PackageUnavailable):
                pipeline.retrieve("amyloid", top_k=3)
        assert [e.attrs for e in recorder.events if e.type == "fallback"] == [
            {"from": "retrieval.hybrid", "to": "refusal", "reason_token": "transient"}]
        assert recorder.refused == 0

    def test_an_unconfigured_replica_costs_no_second_authorisation_and_no_embedding(self, monkeypatch) -> None:  # C-4
        seen: list[str] = []
        monkeypatch.setattr("mao.trust.egress.sinks.authorise_vector_query", lambda texts: seen.append("authorise"))
        with down(TimeoutError("x")) as r:
            r.client.target = r.package.collection
            r.mp.setattr(hybrid_leg, "embed_query", lambda q: seen.append("embed") or [0.1, 0.2])
            with pytest.raises(hybrid_leg.PackageUnavailable):
                pipeline.retrieve("amyloid", top_k=3)
        assert seen == ["authorise", "embed"]  # the cloud leg's, once each

    def test_a_package_that_will_not_load_is_unavailable_and_no_replica_is_opened(self, tmp_path, monkeypatch) -> None:
        """T-08 / B-3: there is no package to check a replica against."""
        monkeypatch.setenv("MAO_RETRIEVAL_REPLICA_PATH", str(tmp_path / "work"))
        monkeypatch.setenv("MAO_RETRIEVAL_REPLICA_IMAGE_PATH", str(tmp_path / "image"))
        with reachable_package() as r:
            r.mp.setattr(pipeline, "_package", None)
            r.mp.setattr(pipeline, "PROMOTED_PACKAGE_PATH", tmp_path / "absent.json")
            with pytest.raises(hybrid_leg.PackageUnavailable) as caught:
                pipeline.retrieve("amyloid", top_k=3)
        assert isinstance(caught.value.__cause__, RetrievalPackageError)
        assert not (tmp_path / "work").exists()


class TestAnEgressRefusalIsNotAnOutage:
    def test_it_propagates_with_no_failover_and_no_event(self) -> None:  # T-07
        recorder, calls = rec.RunRecorder(), []

        def refuse(texts: Any) -> None:
            calls.append(list(texts))
            raise EgressRefused("vector_store/evidence_search: identifier at egress")

        with reachable_package() as r, rec.bind(recorder):
            r.mp.setattr("mao.trust.egress.sinks.authorise_vector_query", refuse)
            with pytest.raises(EgressRefused):
                pipeline.retrieve("amyloid", top_k=3)
        assert len(calls) == 1 and not [e for e in recorder.events if e.type == "fallback"]


class TestARankingFaultIsNotAnOutageAndQuotesNothing:
    @pytest.mark.parametrize("where", ["_expand_query", "_passthrough", "_mmr_dedup"])
    def test_it_is_a_retrieval_fault_naming_a_type(self, where: str, caplog: pytest.LogCaptureFixture) -> None:  # T-25
        def boom(*args: Any, **kwargs: Any) -> Any:
            raise ValueError(f"could not rank {SECRET}")

        caplog.set_level(logging.DEBUG)
        with reachable_package() as r:
            r.mp.setattr(pipeline, where, boom)
            try:
                pipeline.retrieve(f"amyloid {SECRET}", top_k=3)
            except serving.RetrievalFault as exc:
                logging.getLogger("run_graph").exception("Graph invocation failed: %s", exc)
                assert "ValueError" in str(exc) and exc.__cause__ is None
            else:
                pytest.fail("the fault was swallowed")
        logged = caplog.text + "".join(r.exc_text or "" for r in caplog.records)
        assert SECRET not in logged.replace(f"amyloid {SECRET} expanded", "")

    def test_a_package_reranker_fault_is_too(self) -> None:  # T-25: the rerank() branch itself
        import dataclasses

        with reachable_package() as r:
            components = {**r.package.components, "reranker": {"model_id": "x"}}
            r.mp.setattr(pipeline, "_package", dataclasses.replace(r.package, components=components))
            r.mp.setattr(pipeline, "rerank", lambda *a, **k: (_ for _ in ()).throw(KeyError(SECRET)))
            with pytest.raises(serving.RetrievalFault) as caught:
                pipeline.retrieve("amyloid", top_k=3)
        assert SECRET not in str(caught.value) and not isinstance(caught.value, hybrid_leg.PackageUnavailable)

    @pytest.mark.parametrize("exc", [EgressRefused("x"), hybrid_leg.PackageUnavailable("x"), serving.RetrievalFault("x")])
    def test_the_typed_outcomes_pass_through_unchanged(self, exc: Exception) -> None:  # C-6
        with pytest.raises(type(exc)) as caught:
            with serving.ranking_faults():
                raise exc
        assert caught.value is exc

    def test_an_observer_fault_keeps_its_own_type(self) -> None:
        previous = pipeline.set_stage_observer(lambda *a: (_ for _ in ()).throw(LookupError("observer")))
        try:
            with reachable_package(), pytest.raises(LookupError):
                pipeline.retrieve("amyloid", top_k=3)
        finally:
            pipeline.set_stage_observer(previous)


class TestServedChunks:
    def test_the_tier_is_required(self) -> None:
        with pytest.raises(TypeError):
            serving.ServedChunks([1])  # type: ignore[call-arg]
        with pytest.raises(ValueError):
            serving.ServedChunks([1], tier="unavailable")

    def test_copies_keep_the_tier_and_a_slice_is_a_plain_list(self) -> None:
        served = serving.ServedChunks([1, 2], tier=serving.TIER_REPLICA, reason="transient")
        for other in (copy.copy(served), copy.deepcopy(served), pickle.loads(pickle.dumps(served))):
            assert other == [1, 2] and other.tier == serving.TIER_REPLICA and other.reason == "transient"
        assert type(served[:1]) is list

    def test_the_weakest_tier_wins(self) -> None:
        cloud = serving.ServedChunks([1], tier=serving.TIER_CLOUD)
        replica = serving.ServedChunks([], tier=serving.TIER_REPLICA, reason="transient")
        assert serving.weakest_of([cloud, replica]) == (serving.TIER_REPLICA, "transient")
        assert serving.weakest_of([cloud, [1, 2]]) == (serving.TIER_CLOUD, "")
        assert serving.weakest_of([]) == (serving.TIER_CLOUD, "")


#: T-20: the HA fault tests. A module here may not replace a leg of the seam.
HA_TEST_MODULES = (
    "tests/rag/local_replica.py",
    "tests/api/ha_app.py",
    "tests/rag/test_ha_seam.py",
    "tests/rag/test_ha_tier_two.py",
    "tests/rag/test_replica_identity.py",
    "tests/rag/test_replica_concurrency.py",
    "tests/rag/test_replica_staging.py",
    "tests/agents/test_an_egress_refusal_is_not_an_outage.py",
    "tests/agents/test_tier3_when_the_replica_refuses.py",
    "tests/agents/test_no_residue_when_the_package_fails.py",
    "tests/agents/test_no_residue_at_tier_two.py",
    "tests/api/test_history_never_replays_the_refusal.py",
    "tests/api/test_tier_label_reaches_every_surface.py",
    "tests/api/test_eval_outage_is_a_503.py",
    "tests/observability/test_ha_event_sequence.py",
)
#: The legs of the seam, and the verifier (C-5: tests patch its constants, never it).
SEAM_FUNCTIONS = {"native_hybrid_search", "replica_search", "serve_candidates", "verify_replica"}


def _patched_names(source: str) -> set[str]:
    """Every attribute name a `setattr` in *source* replaces, in either spelling."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "setattr":
            for arg in node.args[:2]:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    found.add(arg.value.rsplit(".", 1)[-1])
    return found


def test_no_ha_fault_test_replaces_a_leg_of_the_seam() -> None:
    for rel in HA_TEST_MODULES:
        path = ROOT / rel
        assert path.is_file(), rel
        assert not _patched_names(path.read_text(encoding="utf-8")) & SEAM_FUNCTIONS, rel


def test_the_seam_guard_would_notice() -> None:
    assert _patched_names("mp.setattr(serving, 'native_hybrid_search', f)") & SEAM_FUNCTIONS
    assert _patched_names("mp.setattr('mao.rag.retrieval.replica.replica_search', f)") & SEAM_FUNCTIONS
