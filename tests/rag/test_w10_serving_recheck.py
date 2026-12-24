"""W7-R10 (W10 / O1R): the serving alias is re-checked on a TTL and right after a failed query."""
from __future__ import annotations

from typing import Any

import pytest

from mao.observability import recorder as rec
from mao.rag.retrieval import hybrid as hybrid_leg
from tests.rag.test_promoted_retrieval import _FakeClient, leg  # noqa: F401  (fixture)


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture()
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    fake = _Clock()
    monkeypatch.setattr(hybrid_leg, "_clock", fake)
    monkeypatch.delenv(hybrid_leg.SERVING_RECHECK_TTL_ENV, raising=False)
    return fake


def _alias_reads(client: _FakeClient) -> int:
    return client.calls.count("get_aliases")


class _FailingClient(_FakeClient):
    def __init__(self, target: str | None) -> None:
        super().__init__(target)
        self.fail_query = False

    def query_points(self, **kwargs: Any) -> Any:
        if self.fail_query:
            self.calls.append("query_points:failed")
            raise RuntimeError("Wrong input: Not existing vector name error: bm25")
        return super().query_points(**kwargs)


class TestTheTtl:
    def test_a_stable_alias_is_read_once_per_ttl_and_results_are_unchanged(self, leg: Any, clock: _Clock,  # noqa: F811
                                                                           monkeypatch: pytest.MonkeyPatch) -> None:
        package, _ = leg
        client = _FakeClient(package.collection)
        monkeypatch.setattr(hybrid_leg, "_read_client", lambda: client)
        first = hybrid_leg.native_hybrid_search("amyloid", package, depth=100)
        clock.now += 299.0
        second = hybrid_leg.native_hybrid_search("amyloid", package, depth=100)
        assert _alias_reads(client) == 1
        clock.now += 2.0  # past the default 300 s
        third = hybrid_leg.native_hybrid_search("amyloid", package, depth=100)
        assert _alias_reads(client) == 2
        assert first == second == third  # a re-check that passes changes nothing about the results

    def test_an_alias_moved_after_the_ttl_raises(self, leg: Any, clock: _Clock,  # noqa: F811
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
        package, _ = leg
        client = _FakeClient(package.collection)
        monkeypatch.setattr(hybrid_leg, "_read_client", lambda: client)
        hybrid_leg.native_hybrid_search("amyloid", package, depth=100)
        client.target = "mao_knowledge__dx_e9e0f4cda01f"  # the alias moves under the running process
        clock.now += 10.0
        hybrid_leg.native_hybrid_search("amyloid", package, depth=100)  # within the TTL: still trusted
        clock.now += 300.0
        with pytest.raises(hybrid_leg.PackageServingError, match="resolves to 'mao_knowledge__dx_e9e0f4cda01f'"):
            hybrid_leg.native_hybrid_search("amyloid", package, depth=100)
        with pytest.raises(hybrid_leg.PackageServingError):  # and it stays refused: nothing re-caches it
            hybrid_leg.native_hybrid_search("amyloid", package, depth=100)

    @pytest.mark.parametrize("raw, expected", [("", 300.0), ("60", 60.0), ("0", 0.0), ("-5", 300.0), ("x", 300.0),
                                               ("nan", 300.0)])
    def test_the_ttl_is_env_configurable(self, monkeypatch: pytest.MonkeyPatch, raw: str, expected: float) -> None:
        monkeypatch.setenv(hybrid_leg.SERVING_RECHECK_TTL_ENV, raw)
        assert hybrid_leg.serving_recheck_ttl() == expected

    def test_a_zero_ttl_checks_every_query(self, leg: Any, clock: _Clock,  # noqa: F811
                                           monkeypatch: pytest.MonkeyPatch) -> None:
        package, _ = leg
        monkeypatch.setenv(hybrid_leg.SERVING_RECHECK_TTL_ENV, "0")
        client = _FakeClient(package.collection)
        monkeypatch.setattr(hybrid_leg, "_read_client", lambda: client)
        for _ in range(3):
            hybrid_leg.native_hybrid_search("amyloid", package, depth=100)
        assert _alias_reads(client) == 3


class TestTheFailureRecheck:
    def test_a_failed_query_with_a_moved_alias_raises_at_once(self, leg: Any, clock: _Clock,  # noqa: F811
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
        package, _ = leg
        client = _FailingClient(package.collection)
        monkeypatch.setattr(hybrid_leg, "_read_client", lambda: client)
        hybrid_leg.native_hybrid_search("amyloid", package, depth=100)
        client.target, client.fail_query = "mao_knowledge__dx_e9e0f4cda01f", True
        with pytest.raises(hybrid_leg.PackageServingError):
            hybrid_leg.native_hybrid_search("amyloid", package, depth=100)  # well inside the TTL
        assert client.calls[-2:] == ["query_points:failed", "get_aliases"]

    def test_a_failed_query_with_a_stable_alias_is_unavailable_not_empty(self, leg: Any, clock: _Clock,  # noqa: F811
                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
        """D-03 v1 (SR-01): it used to degrade to [], which the agents could not tell from "no match"."""
        package, _ = leg
        client = _FailingClient(package.collection)
        monkeypatch.setattr(hybrid_leg, "_read_client", lambda: client)
        hybrid_leg.native_hybrid_search("amyloid", package, depth=100)
        client.fail_query = True
        with pytest.raises(hybrid_leg.PackageUnavailable) as caught:
            hybrid_leg.native_hybrid_search("amyloid", package, depth=100)
        assert caught.value.classification == "unknown"  # a rejected prefetch is not retried
        assert client.calls.count("query_points:failed") == 1
        assert _alias_reads(client) == 2

    def test_a_recheck_that_cannot_run_leaves_the_next_query_to_resolve(self, leg: Any, clock: _Clock,  # noqa: F811
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
        package, _ = leg

        class Flaky(_FailingClient):
            aliases_down = False

            def get_aliases(self) -> Any:
                if self.aliases_down:
                    self.calls.append("get_aliases:failed")
                    raise ConnectionError("down")
                return super().get_aliases()

        client = Flaky(package.collection)
        monkeypatch.setattr(hybrid_leg, "_read_client", lambda: client)
        hybrid_leg.native_hybrid_search("amyloid", package, depth=100)
        client.fail_query = client.aliases_down = True
        with pytest.raises(hybrid_leg.PackageUnavailable):
            hybrid_leg.native_hybrid_search("amyloid", package, depth=100)
        assert hybrid_leg._serving_checked_for is None
        client.fail_query = client.aliases_down = False
        client.target = "mao_knowledge__dx_e9e0f4cda01f"
        with pytest.raises(hybrid_leg.PackageServingError):
            hybrid_leg.native_hybrid_search("amyloid", package, depth=100)


class TestTheRecheckIsRecorded:
    def test_each_resolution_is_an_re1_event(self, leg: Any, clock: _Clock,  # noqa: F811
                                             monkeypatch: pytest.MonkeyPatch) -> None:
        """The leg records its serving checks only. D-03 v1: the failure itself is recorded once, by
        the retrieval seam (`hybrid.package_failures`, `tests/rag/test_d03_v1_package_seam.py`), as
        `fallback {to: refusal}`; the leg's old `fallback {to: empty_result}` described a degradation
        that no longer happens."""
        package, _ = leg
        client = _FailingClient(package.collection)
        monkeypatch.setattr(hybrid_leg, "_read_client", lambda: client)
        recorder = rec.RunRecorder()
        with rec.bind(recorder):
            hybrid_leg.native_hybrid_search("amyloid", package, depth=100)
            client.fail_query = True
            with pytest.raises(hybrid_leg.PackageUnavailable):
                hybrid_leg.native_hybrid_search("amyloid", package, depth=100)
            client.target = "elsewhere__hx_000000000000"
            with pytest.raises(hybrid_leg.PackageServingError):
                hybrid_leg.native_hybrid_search("amyloid", package, depth=100)
        seen = [(e.type, e.attrs.get("passed"), e.attrs.get("to")) for e in recorder.events]
        assert seen == [
            ("verification.completed", True, None),
            ("verification.completed", True, None),
            ("verification.completed", False, None),
        ]
        assert recorder.refused == 0
