"""D-03 HA rule (e), T-18: the RE-1 sequence of a tier-2 retrieval. No new event type; v1's sequence is unchanged."""
from __future__ import annotations

from mao.observability import recorder as rec
from mao.observability import retrieval_observer
from mao.rag.retrieval import pipeline, serving
from tests.rag.local_replica import replica_env
from tests.rag.test_ha_seam import Faulty


def test_the_tier_two_sequence(tmp_path) -> None:
    recorder = rec.RunRecorder()
    with replica_env(tmp_path, client=Faulty(ConnectionError("down"))) as r:
        r.client.target = r.package.collection
        uninstall = retrieval_observer.install()
        try:
            with rec.bind(recorder):
                chunks = pipeline.retrieve("amyloid", top_k=3)
                inside = [(e.type, e.stage_id) for e in recorder.events]
                state: dict = {}
                serving.note_tier(state, chunks)
        finally:
            uninstall()
    assert inside[-3:] == [("retrieval.completed", "retrieve.fusion"), ("rerank.completed", "retrieve.rerank"),
                           ("evidence.selected", "retrieve.rerank")]
    assert inside[:-3] and {t for t, _ in inside[:-3]} == {"verification.completed"}  # the cloud leg's own
    after = recorder.events[len(inside):]
    assert [(e.type, e.attrs) for e in after] == [
        ("fallback", {"from": "retrieval.hybrid", "to": "replica", "reason_token": "transient"})]
    assert recorder.refused == 0 and recorder.dropped == 0 and state["evidence_tier"] == "replica"
