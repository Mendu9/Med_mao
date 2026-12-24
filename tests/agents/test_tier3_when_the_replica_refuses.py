"""D-03 HA T-40: cloud down AND the replica refusing is exactly v1's refusal, at every site, with no call after it."""
from __future__ import annotations

from typing import Any

import pytest

from mao.agents.evidence_refusal import EVIDENCE_REFUSAL, REFUSAL_MESSAGE
from mao.rag.retrieval import replica, replica_identity
from tests.api.ha_app import ROUTES, SITES, ha_app

SYNTHESIS = {"clinical.synthesis", "clinical.extraction", "graphrag.synthesis", "summarizer.synthesis", "summarizer.map",
             "summarizer.reduce", "judge.safety", "council.accuracy", "council.hallucination", "council.safety",
             "domain_supervisor.reconcile", "senior_supervisor.completeness"}


def _unpinned(app: Any) -> None:
    app.mp.setattr(replica_identity, "EXPECTED_CONTENT_DIGEST", None)


def _another_digest(app: Any) -> None:
    app.mp.setattr(replica_identity, "EXPECTED_CONTENT_DIGEST", "f" * 64)
    app.mp.setattr(replica, "_handle", None)


def _latched(app: Any) -> None:
    app.mp.setattr(replica, "_latched", True)


def _unconfigured(app: Any) -> None:
    app.mp.delenv(replica.IMAGE_PATH_ENV)


def _busy(app: Any) -> None:
    app.mp.setenv(replica.WAIT_ENV, "0.01")

    class Held:
        def acquire(self, timeout: float = 0) -> bool:
            return False

    app.mp.setattr(replica, "_lock", Held())


def _query_fails(app: Any) -> None:
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("local store")

    app.replica.opened[-1].client.query_points = broken


WAYS = [_unpinned, _another_digest, _latched, _unconfigured, _busy, _query_fails]


@pytest.fixture
def app(tmp_path):
    with ha_app(tmp_path) as a:
        yield a


def _assert_tier3(app: Any, path: str, site: str) -> None:
    text, meta, _ = app.ask(path, app.route(site))
    assert text.split() == REFUSAL_MESSAGE.split() and meta["refusal"] == EVIDENCE_REFUSAL
    assert not any(k.startswith("evidence_tier") for k in meta)
    assert not {c.prompt_name for c in app.provider.calls} & SYNTHESIS
    assert app.evidence_calls == []  # no PubMed, no web search
    assert app.memory.calls == [] and app.redis == {}


@pytest.mark.parametrize("way", WAYS, ids=lambda f: f.__name__.strip("_"))
def test_each_way_the_replica_can_refuse(way, app) -> None:
    way(app)
    _assert_tier3(app, "/chat", "graphrag")


@pytest.mark.parametrize("path", ROUTES)
@pytest.mark.parametrize("site", SITES)
def test_at_every_site_on_both_routes(site: str, path: str, app) -> None:
    _latched(app)
    _assert_tier3(app, path, site)


def test_one_sub_query_failing_both_legs_refuses_the_whole_answer(app) -> None:
    client, calls = app.replica.opened[-1].client, []
    real = client.query_points

    def second_fails(**kwargs: Any) -> Any:
        calls.append(kwargs)
        if len(calls) == 2:
            raise RuntimeError("local store")
        return real(**kwargs)

    client.query_points = second_fails
    _assert_tier3(app, "/chat", "graphrag-decomposed")
    assert len(calls) == 2
