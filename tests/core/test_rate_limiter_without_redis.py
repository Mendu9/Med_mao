"""SR-02 / D-04: the public Space has no Redis, so the limiter must hold on its own.

Before this, `check_rate_limit` returned True whenever `get_redis()` was None: the public chat
was unthrottled, and every request reached the hosted provider. The limiter now keeps its own
in-process state when Redis is absent: a token bucket per user and per IP, plus a global daily
request cap that no key rotation can get around.
"""
from __future__ import annotations

import pytest

from mao.core import rate_limiter as rl


@pytest.fixture(autouse=True)
def no_redis(monkeypatch):
    """No Redis anywhere, and a clock the test drives."""
    monkeypatch.setattr(rl, "_redis_client", lambda: None)
    now = {"t": 1_000.0}
    monkeypatch.setattr(rl, "_clock", lambda: now["t"])
    monkeypatch.setattr(rl, "_wall_clock", lambda: 1_700_000_000.0 + (now["t"] - 1_000.0))
    rl.reset_rate_limits()
    yield now
    rl.reset_rate_limits()


def test_a_user_is_held_to_the_per_user_limit_without_redis():
    allowed = sum(rl.check_rate_limit("u1", client_ip="10.0.0.1") for _ in range(rl.MAX_PER_USER + 5))
    assert allowed == rl.MAX_PER_USER


def test_one_ip_is_held_to_the_per_ip_limit_across_many_users():
    """A single host rotating user ids is what an anonymous burst looks like."""
    allowed = sum(rl.check_rate_limit(f"user-{i}", client_ip="10.0.0.9") for i in range(rl.MAX_PER_IP + 10))
    assert allowed == rl.MAX_PER_IP


def test_the_buckets_refill_with_time(no_redis):
    for _ in range(rl.MAX_PER_USER):
        assert rl.check_rate_limit("u2", client_ip="10.0.0.2")
    assert not rl.check_rate_limit("u2", client_ip="10.0.0.2")
    no_redis["t"] += rl.WINDOW_SECONDS            # a full window later
    allowed = sum(rl.check_rate_limit("u2", client_ip="10.0.0.2") for _ in range(rl.MAX_PER_USER))
    assert allowed == rl.MAX_PER_USER


def test_a_refusal_on_the_ip_does_not_spend_the_user_allowance(no_redis):
    for i in range(rl.MAX_PER_IP):                 # exhaust the IP with other users
        assert rl.check_rate_limit(f"other-{i}", client_ip="10.0.0.3")
    assert not rl.check_rate_limit("fresh", client_ip="10.0.0.3")
    assert rl.check_rate_limit("fresh", client_ip="10.0.0.4")   # same user, a free IP: untouched


def test_the_global_daily_cap_holds_whatever_the_key_rotation(monkeypatch, no_redis):
    monkeypatch.setattr(rl, "_daily_cap", lambda: 25)
    monkeypatch.setattr(rl, "_wall_clock", lambda: 1_700_000_000.0)   # one UTC day, frozen
    rl.reset_rate_limits()
    allowed = 0
    for i in range(200):
        no_redis["t"] += 60                        # every bucket refilled: only the cap can bind
        allowed += rl.check_rate_limit(f"u{i}", client_ip=f"10.1.{i // 250}.{i % 250}")
    assert allowed == 25


def test_the_daily_cap_resets_on_the_next_day(monkeypatch, no_redis):
    monkeypatch.setattr(rl, "_daily_cap", lambda: 3)
    rl.reset_rate_limits()
    assert sum(rl.check_rate_limit("u", client_ip="10.0.0.5") for _ in range(10)) == 3
    no_redis["t"] += 86_400                        # next UTC day
    assert rl.check_rate_limit("u", client_ip="10.0.0.5")


def test_a_request_with_no_client_ip_is_still_limited():
    allowed = sum(rl.check_rate_limit("anon", client_ip=None) for _ in range(rl.MAX_PER_USER + 5))
    assert allowed == rl.MAX_PER_USER


def test_tracked_keys_are_bounded_so_rotation_cannot_exhaust_memory(no_redis):
    for i in range(rl.MAX_TRACKED_KEYS * 2):
        no_redis["t"] += 1
        rl.check_rate_limit(f"u{i}", client_ip=f"10.2.{i % 250}.{i // 250 % 250}")
    assert rl.tracked_keys() <= rl.MAX_TRACKED_KEYS


def test_the_absence_of_redis_is_not_an_error_that_fails_open(monkeypatch):
    """The old failure mode: any exception, including no Redis, allowed everything."""
    monkeypatch.setattr(rl, "_redis_client", lambda: None)
    rl.reset_rate_limits()
    assert sum(rl.check_rate_limit("u", client_ip="10.0.0.6") for _ in range(rl.MAX_PER_USER + 1)) == rl.MAX_PER_USER


def test_redis_still_serves_when_it_is_there(monkeypatch):
    """With Redis configured the shared counters are used, and the in-process state is untouched."""
    calls: list[str] = []

    class _Client:
        def eval(self, script, numkeys, key, window):
            calls.append(key)
            return 1

    monkeypatch.setattr(rl, "_redis_client", lambda: _Client())
    rl.reset_rate_limits()
    assert rl.check_rate_limit("u3", client_ip="10.0.0.7")
    assert calls[:2] == ["ratelimit:user:u3", "ratelimit:ip:10.0.0.7"]
    assert len(calls) == 3 and calls[2].startswith("ratelimit:day:"), (
        f"the daily cap must be counted on the Redis path too, not only in process: {calls}"
    )
    assert rl.tracked_keys() == 0


# ---------------------------------------------------------------------------
# MEDIUM-1: the global daily cap was enforced only on the Redis-ABSENT path, so
# attaching a Redis silently deleted D-04's cost backstop - the one limit that a
# caller rotating user ids and addresses cannot get around.
# ---------------------------------------------------------------------------


class _CountingRedis:
    """A Redis whose `eval` is the INCR-with-expire the limiter's Lua script performs."""

    def __init__(self) -> None:
        self.counts: dict[str, int] = {}
        self.order: list[str] = []

    def eval(self, script, numkeys, key, window):
        self.counts[key] = self.counts.get(key, 0) + 1
        self.order.append(key)
        return self.counts[key]


@pytest.fixture
def redis(monkeypatch):
    client = _CountingRedis()
    monkeypatch.setattr(rl, "_redis_client", lambda: client)
    rl.reset_rate_limits()
    return client


def test_the_global_daily_cap_binds_on_the_redis_path_too(monkeypatch, redis):
    """Rotate every per-key bucket away: only the cap can still bind."""
    monkeypatch.setattr(rl, "_daily_cap", lambda: 5)
    allowed = sum(rl.check_rate_limit(f"u{i}", client_ip=f"10.3.0.{i}") for i in range(40))
    assert allowed == 5
    assert any(key.startswith("ratelimit:day:") for key in redis.counts)


def test_the_daily_counter_is_keyed_by_the_utc_date_so_it_rolls_over(monkeypatch, redis):
    monkeypatch.setattr(rl, "_wall_clock", lambda: 1_700_000_000.0)   # 2023-11-14 UTC
    assert rl.check_rate_limit("u", client_ip="10.0.0.1")
    assert "ratelimit:day:2023-11-14" in redis.counts


def test_a_zero_cap_disables_the_daily_counter_on_the_redis_path(monkeypatch, redis):
    monkeypatch.setattr(rl, "_daily_cap", lambda: 0)
    assert all(rl.check_rate_limit("u", client_ip="10.0.0.1") for _ in range(5))
    assert not [key for key in redis.counts if key.startswith("ratelimit:day:")]


def test_a_request_refused_by_a_bucket_does_not_spend_the_daily_cap(monkeypatch, redis):
    """The cap is counted last, so it is charged only for a request the buckets allowed."""
    monkeypatch.setattr(rl, "_daily_cap", lambda: 100)
    for _ in range(rl.MAX_PER_USER + 10):
        rl.check_rate_limit("one-user", client_ip="10.0.0.2")
    day_key = next(k for k in redis.counts if k.startswith("ratelimit:day:"))
    assert redis.counts[day_key] == rl.MAX_PER_USER


def test_the_module_says_the_in_process_cap_is_per_process_lifetime():
    """It is lost on every container restart and every Space wake, so it is not a per-day cap."""
    import inspect

    doc = inspect.getdoc(rl) or ""
    lowered = doc.lower()
    assert "per-process-lifetime" in lowered or "process lifetime" in lowered, doc
    assert "restart" in lowered and "redis" in lowered


def test_the_module_says_the_in_process_limiter_needs_one_worker_or_a_redis():
    """The self-hosted image runs 2*CPU+1 gunicorn workers, which multiplies every limit."""
    import inspect

    source = inspect.getsource(rl)
    assert "MAO_WORKERS" in source, (
        "the module must say that the in-process limiter requires MAO_WORKERS=1 or a Redis"
    )


def test_the_dead_diagnostic_export_is_gone():
    """LOW-3: `rate_limit_state()` was exported and called by nothing."""
    assert not hasattr(rl, "rate_limit_state")
    assert "rate_limit_state" not in rl.__all__
