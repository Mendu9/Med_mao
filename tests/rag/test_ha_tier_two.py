"""D-03 HA: a cloud failure is served by the verified replica (T-01, T-36, T-37), and by nothing unverified."""
from __future__ import annotations

from typing import Any

import pytest

from mao.rag.retrieval import hybrid as hybrid_leg
from mao.rag.retrieval import pipeline, replica, replica_identity, serving
from mao.rag.vector_store import VectorStoreError
from mao.trust.egress.gateway import EgressRefused
from tests.rag.local_replica import CloudDown, fake_package, replica_env
from tests.rag.test_ha_seam import FAULT_PARAMS, Faulty
from tests.rag.test_promoted_retrieval import _FakeClient


def _healthy() -> _FakeClient:
    return _FakeClient(fake_package().collection)


@pytest.mark.parametrize("kind, fault", FAULT_PARAMS)
def test_each_client_fault_is_served_by_the_replica(kind: str, fault: BaseException, tmp_path) -> None:
    with replica_env(tmp_path, client=Faulty(fault)) as r:
        r.client.target = r.package.collection
        out = pipeline.retrieve("amyloid", top_k=3)
    assert isinstance(out, serving.ServedChunks)
    assert (out.tier, out.reason) == (serving.TIER_REPLICA, kind)
    assert len(out) == 3 and all(c.metadata["doc_id"].startswith("RPMC") for c in out)


@pytest.mark.parametrize("client", [
    pytest.param(lambda: CloudDown(None), id="alias-listing"),
    pytest.param(lambda: _FakeClient("mao_knowledge__dx_decoy0000000"), id="moved-alias"),
])
def test_so_is_a_serving_check_failure(client, tmp_path) -> None:
    with replica_env(tmp_path, client=client()):
        assert pipeline.retrieve("amyloid", top_k=3).tier == serving.TIER_REPLICA


def test_so_is_a_missing_credential(tmp_path) -> None:
    def no_credentials() -> Any:
        raise VectorStoreError("no credential")

    with replica_env(tmp_path) as r:
        r.mp.setattr(hybrid_leg, "_read_client", no_credentials)
        assert pipeline.retrieve("amyloid", top_k=3).tier == serving.TIER_REPLICA


def test_a_served_cloud_list_never_touches_the_replica(tmp_path) -> None:
    with replica_env(tmp_path, client=_healthy()) as r:
        out = pipeline.retrieve("amyloid", top_k=3)
        assert out.tier == serving.TIER_CLOUD and r.queried == []


def test_the_replica_returns_what_the_cloud_code_would_from_the_same_store(tmp_path) -> None:
    """Same query, same fusion, same order, same fields: the cloud leg's own code, pointed at this store."""
    with replica_env(tmp_path) as r:
        ours = replica.replica_search("amyloid plaque", r.package, 100)
        local = r.opened[-1].client
        r.mp.setattr(hybrid_leg, "_read_client", lambda: local)
        r.mp.setattr(hybrid_leg, "check_serving", lambda client, package, **k: package.collection)
        theirs = hybrid_leg.native_hybrid_search("amyloid plaque", r.package, 100)
    # Local mode's DBSF differs in the last bit between identical calls; everything else is exact.
    assert [c.pop("score") for c in ours] == pytest.approx([c.pop("score") for c in theirs], rel=1e-12)
    assert ours == theirs and len(ours) == 6


def test_an_egress_refusal_in_the_replica_leg_propagates(tmp_path) -> None:  # T-07
    calls: list[Any] = []

    def second_refuses(texts: Any) -> None:
        calls.append(texts)
        if len(calls) == 2:
            raise EgressRefused("vector_store/evidence_search")

    with replica_env(tmp_path) as r:
        r.mp.setattr("mao.trust.egress.sinks.authorise_vector_query", second_refuses)
        with pytest.raises(EgressRefused):
            pipeline.retrieve("amyloid", top_k=3)
        assert r.queried == [] and replica._latched is False


class TestNothingFromTheReplicaOutlivesItsVerification:  # T-37, B-2
    def test_a_tier_two_list_is_not_cached_and_a_latch_then_refuses(self, tmp_path) -> None:
        store: dict[str, Any] = {}
        with replica_env(tmp_path) as r:
            r.cache.get = store.get
            r.cache.set = store.__setitem__
            assert pipeline.retrieve("amyloid", top_k=3).tier == serving.TIER_REPLICA
            assert store == {}
            r.mp.setattr(replica, "_latched", True)
            with pytest.raises(hybrid_leg.PackageUnavailable) as caught:
                pipeline.retrieve("amyloid", top_k=3)
        assert caught.value.classification == "transient"  # the CLOUD leg's class

    def test_a_tier_one_list_is_cached(self, tmp_path) -> None:
        store: dict[str, Any] = {}
        with replica_env(tmp_path, client=_healthy()) as r:
            r.cache.set = store.__setitem__
            pipeline.retrieve("amyloid", top_k=3)
        assert store


def test_an_unpinned_replica_never_serves(tmp_path) -> None:  # T-11
    with replica_env(tmp_path, pin=None) as r:
        with pytest.raises(hybrid_leg.PackageUnavailable):
            pipeline.retrieve("amyloid", top_k=3)
        assert r.opened == [] and not r.work.exists()


def test_tier_two_ships_unpinned() -> None:
    """The owner pins it after gate 3. Shipping a value here would be a pin no gate had validated."""
    assert replica_identity.EXPECTED_CONTENT_DIGEST is None
