"""Request rate limiting for the API and the Streamlit chat path.

Two layers, in this order:

1. **Redis**, when one is configured: shared counters, so every worker and every replica of the
   app sees the same budget. Unchanged from before.
2. **In-process**, when Redis is absent (SR-02 / D-04): token buckets per user and per IP plus a
   global daily request cap. The public Space has no Redis, and this function used to return
   ``True`` whenever ``get_redis()`` returned ``None`` - the public chat was unthrottled, and every
   request reached the hosted provider at the owner's cost. A single process serves that Space
   (``app.py`` runs the API on a thread of the Streamlit process), so in-process state is shared by
   both paths and is the right scope there.

The daily cap is the backstop: per-key buckets can be rotated away by an attacker who changes user
id or address, the cap cannot. Key rotation also cannot grow memory without bound - the bucket
table is capped and evicts least-recently-used keys - and eviction grants nothing, because the cap
is counted separately from the buckets.

**The cap binds on both paths.** It used to be enforced only when Redis was absent, so attaching a
Redis silently deleted D-04's cost backstop: the per-key buckets stayed, and the one limit a
caller rotating user ids and addresses cannot get around disappeared. With Redis it is a dated
counter, ``ratelimit:day:<YYYY-MM-DD>`` (UTC), counted last so it is charged only for a request
the buckets allowed.

**Two limits of the in-process path, which the operator has to know about.**

* It is **per process**, so it needs ``MAO_WORKERS=1`` or a Redis. The self-hosted root
  ``Dockerfile`` runs ``2 * CPU + 1`` gunicorn workers, each with its own copy of this state, so
  there every limit - the per-user bucket, the per-IP bucket and the daily cap - is multiplied by
  the worker count. The Space is one process (``app.py`` runs the API on a thread of the Streamlit
  process), which is why in-process state is the right scope *there* and nowhere else.
* The in-process daily cap is a **per-process-lifetime cap, not a per-day cap**. It lives in
  memory and is lost on every container restart and on every Space wake from sleep, which on a
  free Space can be several times a day: each wake starts the day's count again from zero. It
  bounds the cost of one process's life, so the real daily ceiling is that cap times the number of
  restarts. Only a Redis makes it an actual per-day cap.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from collections import OrderedDict

logger = logging.getLogger(__name__)

WINDOW_SECONDS = 60
MAX_PER_USER = 20   # requests per minute per user_id
MAX_PER_IP = 60     # requests per minute per IP (prevents anonymous burst)

#: Global cap on requests served in one UTC day when Redis is absent (D-04). 0 disables it.
DAILY_CAP_ENV = "MAO_GLOBAL_DAILY_REQUESTS"
DEFAULT_DAILY_CAP = 2_000

#: How many (user, ip) buckets are kept at once. Bounded on purpose: see the module docstring.
MAX_TRACKED_KEYS = 4_096

#: TTL of the Redis daily counter. The key already carries its UTC date, so the TTL only has to
#: outlive the day it names; it is not what decides when the count rolls over.
_DAY_TTL_SECONDS = 86_400

# Backwards-compatible aliases (the previous private names).
_WINDOW_SECONDS = WINDOW_SECONDS
_MAX_PER_USER = MAX_PER_USER
_MAX_PER_IP = MAX_PER_IP

_LUA_INCR_WITH_EXPIRE = """
local current = redis.call('INCR', KEYS[1])
if current == 1 then
    redis.call('EXPIRE', KEYS[1], ARGV[1])
end
return current
"""

# Seams the tests drive; production uses the real clocks and client.
_clock = time.monotonic
_wall_clock = time.time


def _redis_client():
    """The configured Redis client, or None. Isolated so a missing Redis is not an exception."""
    try:
        from mao.core.redis_client import get_redis

        return get_redis()
    except Exception as exc:  # noqa: BLE001 - an unimportable or unreachable Redis is "no Redis"
        logger.debug("no Redis for rate limiting: %s", exc)
        return None


def _daily_cap() -> int:
    raw = (os.environ.get(DAILY_CAP_ENV) or "").strip()
    try:
        value = int(raw) if raw else DEFAULT_DAILY_CAP
    except ValueError:
        return DEFAULT_DAILY_CAP
    return value if value >= 0 else DEFAULT_DAILY_CAP


class _Bucket:
    """A token bucket: *capacity* tokens, refilled at capacity/window per second."""

    __slots__ = ("tokens", "at")

    def __init__(self, capacity: float, at: float) -> None:
        self.tokens = float(capacity)
        self.at = at

    def available(self, capacity: int, window: float, now: float) -> bool:
        self.tokens = min(float(capacity), self.tokens + (now - self.at) * capacity / window)
        self.at = now
        return self.tokens >= 1.0

    def take(self) -> None:
        self.tokens -= 1.0


_lock = threading.Lock()
_buckets: "OrderedDict[str, _Bucket]" = OrderedDict()
_day: str | None = None
_day_count = 0


def reset_rate_limits() -> None:
    """Forget all in-process state. For tests and for a deliberate operator reset."""
    global _day, _day_count
    with _lock:
        _buckets.clear()
        _day, _day_count = None, 0


def tracked_keys() -> int:
    with _lock:
        return len(_buckets)


def _bucket(key: str, capacity: int, now: float) -> _Bucket:
    bucket = _buckets.get(key)
    if bucket is None:
        bucket = _Bucket(capacity, now)
        _buckets[key] = bucket
        while len(_buckets) > MAX_TRACKED_KEYS:
            _buckets.popitem(last=False)          # least recently used
    else:
        _buckets.move_to_end(key)
    return bucket


def _check_in_process(user_id: str, client_ip: str | None) -> bool:
    """True if the request is allowed, charging every bucket only when all of them can pay."""
    global _day, _day_count
    now = _clock()
    today = _utc_day()
    with _lock:
        if _day != today:
            _day, _day_count = today, 0
        cap = _daily_cap()
        if cap and _day_count >= cap:
            logger.warning("global daily request cap reached (%d)", cap)
            return False
        wanted = [(_bucket(f"user:{user_id}", MAX_PER_USER, now), MAX_PER_USER)]
        if client_ip:
            wanted.append((_bucket(f"ip:{client_ip}", MAX_PER_IP, now), MAX_PER_IP))
        for bucket, capacity in wanted:
            if not bucket.available(capacity, WINDOW_SECONDS, now):
                logger.warning("rate limit exceeded (in-process bucket full)")
                return False
        for bucket, _ in wanted:
            bucket.take()
        _day_count += 1
        return True


def _check_key(client, key: str, limit: int, window: int) -> bool:
    """Atomically increment counter and set TTL on first creation; return True if under limit.

    Uses a Lua script so INCR+EXPIRE is atomic - prevents the TTL-never-set race
    where INCR succeeds but EXPIRE fails, creating a permanent key that bans the user.
    """
    try:
        current = client.eval(_LUA_INCR_WITH_EXPIRE, 1, key, window)
        return int(current) <= limit
    except Exception:
        # Fallback to pipeline if eval not available (Redis < 2.6 or ACL restriction)
        pipe = client.pipeline()
        pipe.incr(key)
        pipe.expire(key, window)
        results = pipe.execute()
        return int(results[0]) <= limit


def _utc_day() -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(_wall_clock()))


def _under_daily_cap(client) -> bool:
    """The global daily cap on the Redis path (D-04, MEDIUM-1). True when the request may serve.

    A dated key, so it rolls over at UTC midnight without anything having to reset it. The count
    is incremented and then compared, as every other counter here is, so a refused request has
    still advanced it; that costs nothing, because the key is already past its cap and expires
    with its date.
    """
    cap = _daily_cap()
    if not cap:
        return True
    if not _check_key(client, f"ratelimit:day:{_utc_day()}", cap, _DAY_TTL_SECONDS):
        logger.warning("global daily request cap reached (%d)", cap)
        return False
    return True


def daily_cap_reached() -> bool:
    """Whether today's global cap is used up (P11): read only, so a refusal can say which limit it met."""
    cap = _daily_cap()
    if not cap:
        return False
    client = _redis_client()
    if client is not None:
        try:
            raw = client.get(f"ratelimit:day:{_utc_day()}")
            return raw is not None and int(raw) >= cap
        except Exception as exc:  # noqa: BLE001 - fall back to the in-process count, as check_rate_limit does
            logger.debug("Redis daily count unreadable: %s", type(exc).__name__)
    with _lock:
        return _day == _utc_day() and _day_count >= cap


def check_rate_limit(user_id: str, client_ip: str | None = None) -> bool:
    """Return True if the request is allowed, False if a rate limit is exceeded.

    With Redis: two shared buckets, per user_id (20/min) and per IP (60/min).
    Without Redis: the same two limits in process, plus the global daily cap (D-04).

    The only path that still allows a request it could not account for is an unexpected internal
    error, which is logged. A missing Redis is not such an error: it selects the in-process limiter.
    """
    client = _redis_client()
    if client is None:
        try:
            return _check_in_process(user_id, client_ip)
        except Exception as exc:  # noqa: BLE001 - a limiter bug must not take the app down
            logger.error("in-process rate limiter failed (allowing this request): %s", exc)
            return True
    try:
        if not _check_key(client, f"ratelimit:user:{user_id}", MAX_PER_USER, WINDOW_SECONDS):
            logger.warning("Rate limit exceeded for user_id=%s", user_id)
            return False
        if client_ip:
            if not _check_key(client, f"ratelimit:ip:{client_ip}", MAX_PER_IP, WINDOW_SECONDS):
                logger.warning("Rate limit exceeded for ip=%s", client_ip)
                return False
        return _under_daily_cap(client)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Redis rate limiter error, falling back to the in-process limiter: %s", exc)
        try:
            return _check_in_process(user_id, client_ip)
        except Exception as inner:  # noqa: BLE001
            logger.error("in-process rate limiter failed (allowing this request): %s", inner)
            return True


__all__ = ["DAILY_CAP_ENV", "MAX_PER_IP", "MAX_PER_USER", "MAX_TRACKED_KEYS", "WINDOW_SECONDS",
           "check_rate_limit", "daily_cap_reached", "reset_rate_limits", "tracked_keys"]
