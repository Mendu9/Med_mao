"""D-03 HA T-30: a tier-2 answer is labelled on both routes from every retrieval site, and kept nowhere."""
from __future__ import annotations

import asyncio
from typing import Any

import pytest

from mao.api import sse
from mao.api.chat_support import _may_cache_response
from mao.api.finalize import finalize_response
from mao.api.protected_input import EVIDENCE_TIER_NOTICE
from mao.core.state import make_initial_state
from tests.api.ha_app import ROUTES, SITES, ha_app
from tests.rag.local_replica import fake_package
from tests.rag.test_promoted_retrieval import _FakeClient

KEYS = {"evidence_tier": "replica", "evidence_tier_notice": EVIDENCE_TIER_NOTICE}


def _label(meta: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in meta.items() if k.startswith("evidence_tier")}


@pytest.fixture
def served(tmp_path):
    with ha_app(tmp_path) as app:
        yield app


@pytest.fixture
def cloud(tmp_path):
    with ha_app(tmp_path, client=_FakeClient(fake_package().collection)) as app:
        yield app


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("site", SITES)
class TestEverySiteOnBothRoutes:  # C-2
    def test_tier_two_is_labelled_and_kept_nowhere(self, site: str, route: str, served) -> None:
        text, meta, _ = served.ask(route, served.route(site))
        assert _label(meta) == KEYS
        assert text.strip() and EVIDENCE_TIER_NOTICE not in text
        assert served.replica.queried, "the replica was never queried"
        assert EVIDENCE_TIER_NOTICE not in served.provider.text() and served.provider.sent
        assert served.memory.calls == []  # C-3
        assert served.redis == {}

    def test_tier_one_carries_neither_key(self, site: str, route: str, cloud) -> None:
        body = cloud.route(site)
        body["metadata"] = {**body.get("metadata", {}), "evidence_tier": "replica", "evidence_tier_notice": "spoof"}
        text, meta, _ = cloud.ask(route, body)
        assert _label(meta) == {} and text.strip()
        assert cloud.replica.queried == []


def test_a_tier_one_answer_is_still_remembered_and_cached(cloud) -> None:
    """Non-vacuity for the two empty stores above."""
    cloud.ask("/chat", cloud.route("clinical-text"))
    assert cloud.memory.calls
    assert {k.split(":")[0] for k in cloud.redis} >= {"session"} and len(cloud.redis) == 2


def test_a_spoofed_label_on_a_route_that_keeps_caller_metadata_is_removed(cloud) -> None:
    text, meta, _ = cloud.ask("/chat", {"query": "hello", "user_id": "u", "metadata": dict(KEYS)})
    assert _label(meta) == {} and text


def test_a_callers_own_metadata_is_not_changed() -> None:
    mine = {"evidence_tier": "x", "kept": 1}
    out = asyncio.run(finalize_response({"response": "a", "metadata": mine, "output_blocked": True}, "s"))
    assert out["metadata"] == {"kept": 1} and mine == {"evidence_tier": "x", "kept": 1}


class TestABlockedBodyHasNoLabel:
    def test_finalize(self) -> None:
        state = {**make_initial_state("q", "u"), "response": "Withheld.", "output_blocked": True,
                 "output_blocked_by": "judge", "evidence_tier": "replica"}
        out = asyncio.run(finalize_response(state, "s"))
        assert _label(out["metadata"]) == {}

    def test_it_is_never_cached(self) -> None:
        base = {"response": "a", "output_blocked": False}
        assert _may_cache_response(base) is True
        assert _may_cache_response({**base, "evidence_tier": "replica"}) is False


def test_the_frame_carries_the_keys_only_when_present() -> None:
    assert "evidence_tier" not in sse.meta_payload({"metadata": {}}, "a", 1.0)
    assert EVIDENCE_TIER_NOTICE in sse.meta_payload({"metadata": dict(KEYS)}, "a", 1.0)
