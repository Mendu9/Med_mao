"""The address a request is rate-limited by (SR-02 / D-04).

On the Space one process serves everything: Streamlit talks to the browser and then calls this
API over loopback (``app.py`` -> ``deploy/huggingface/space_entrypoint.py``). Every caller would
therefore arrive as ``127.0.0.1``, and a per-IP bucket on that address is one bucket for the whole
world. ``configure_environment`` in that entrypoint is what creates the hop, and it is the only
thing that sets ``MAO_TRUST_LOOPBACK_CLIENT_IP``.

So the UI forwards the browser-facing ``X-Forwarded-For`` chain **unchanged** - the raw header
value, unparsed - in ``X-MAO-Forwarded-For``, and this module decides whether to believe it and
which entry to take. The hop rule below is applied **once, here**, and nowhere else: the UI used to
apply it too and forward the one address it chose, so with ``MAO_TRUSTED_PROXY_HOPS=2`` the API saw
a one-entry chain, shorter than the hop count, and fell back to the loopback peer for every caller
(P04 round 3 HIGH-A). It believes the chain only when both hold:

* the peer is loopback - the only hop allowed to speak for someone else is the one inside the
  container (the live Space, `publish/medmao-space-evals`, is `sdk: docker` with `app_port: 8501`
  and its image EXPOSEs only 8501; the API's 8080 is in-process and reachable from nothing
  outside it, SR-13);
* ``MAO_TRUST_LOOPBACK_CLIENT_IP`` is set - so a deployment that does expose the API port keeps the
  peer address and nobody can choose their own bucket by naming an address.

**Which entry of a chain.** The forwarded chain is read from the *right*, ``MAO_TRUSTED_PROXY_HOPS``
entries in (default 1). Under standard append semantics - nginx ``proxy_add_x_forwarded_for``,
which HF's router uses - each proxy appends the address it observed, so the rightmost entries are
the ones a proxy vouches for and the **leftmost entry is whatever the caller chose to send**.
Reading the left, as this module did, was not a harmless choice of bucket: a caller that sends its
own ``X-Forwarded-For`` gets an unlimited supply of fresh buckets, can spend the whole
``DEFAULT_DAILY_CAP`` by itself - after which the Space answers 429 to every legitimate user for
the rest of the UTC day - and can aim a forged value at a real user's address to charge that
user's bucket instead. If the chain is shorter than the hop count, nothing in it was appended by a
hop we trust, so no address is taken from it and the peer address stands (fail closed).

A value that is not a single IP literal is not used. Unparsed text must never become a bucket key.

**Size bound.** A chain longer than ``MAX_FORWARDED_CHAIN_CHARS`` characters, with more than
``MAX_FORWARDED_CHAIN_ENTRIES`` entries, or carrying a control character is neither forwarded by the
UI nor read here (:func:`forwarded_chain_within_bounds`, the one rule both use). It is dropped, not
truncated: cutting either end changes which entry sits at position ``-hops``. The peer stands.

**Setting the hop count from a real observation.** How many proxies HuggingFace puts in front of
the Space is a fact about the deployment, and nothing here can know it: too high a hop count reads
a caller-supplied entry as the client address, too low discards the entry a proxy vouched for. So
:func:`observe_chain_length` records, once per process, **how many entries** the first forwarded
chain carried - and because the UI forwards the browser-facing ``X-Forwarded-For`` verbatim, that is
the number of entries in the chain HF's proxies delivered, not the one address the UI used to send,
which always counted 1 (P04 round 3 HIGH-B). It is observed here, in the API alone, and the owner
sets ``MAO_TRUSTED_PROXY_HOPS`` from that one number. A count of entries is not personal data; an
address is, and so is anything else a caller can put in that header - so the count is all that is
recorded, and
``tests/p3_privacy/test_hop_count_observation_records_only_a_count.py`` is the test that no value
from the header can reach the output. ``deploy/README.md`` says how the owner reads it.
"""
from __future__ import annotations

import ipaddress
import logging
import os
import threading
from typing import Any

logger = logging.getLogger(__name__)

FORWARDED_FOR_HEADER = "X-MAO-Forwarded-For"
TRUST_LOOPBACK_ENV = "MAO_TRUST_LOOPBACK_CLIENT_IP"
TRUSTED_HOPS_ENV = "MAO_TRUSTED_PROXY_HOPS"

#: One trusted appending proxy: HF's router in front of the Space.
DEFAULT_TRUSTED_HOPS = 1

#: Bounds on a forwarded chain, enforced by the UI (does not forward) and the API (does not read).
MAX_FORWARDED_CHAIN_CHARS = 1024
MAX_FORWARDED_CHAIN_ENTRIES = 32

_TRUE = {"1", "true", "yes", "on"}


def _is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def trusted_proxy_hops() -> int:
    """How many entries at the right of a forwarded chain were appended by trusted proxies."""
    raw = (os.environ.get(TRUSTED_HOPS_ENV) or "").strip()
    try:
        value = int(raw) if raw else DEFAULT_TRUSTED_HOPS
    except ValueError:
        return DEFAULT_TRUSTED_HOPS
    return value if value >= 1 else DEFAULT_TRUSTED_HOPS


def forwarded_chain_within_bounds(value: str) -> bool:
    """Whether a forwarded chain may be forwarded and read at all. Never truncate instead.

    False for an empty value, one over ``MAX_FORWARDED_CHAIN_CHARS`` characters or
    ``MAX_FORWARDED_CHAIN_ENTRIES`` comma-separated entries, or one carrying a control character
    (which no HTTP header value legitimately holds and `requests` would refuse to send).
    """
    text = str(value)
    if not text.strip() or len(text) > MAX_FORWARDED_CHAIN_CHARS:
        return False
    if text.count(",") + 1 > MAX_FORWARDED_CHAIN_ENTRIES:
        return False
    return not any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text)


def address_from_chain(value: str, hops: int | None = None) -> str | None:
    """The entry *hops* in from the right of a forwarded chain, if it is an IP literal.

    None when the chain is shorter than the hop count (nothing in it is vouched for) or when the
    entry at that position is not a single IP literal.
    """
    count = trusted_proxy_hops() if hops is None else hops
    if count < 1:
        count = DEFAULT_TRUSTED_HOPS
    entries = [entry.strip() for entry in str(value).split(",")]
    if len(entries) < count:
        return None
    candidate = entries[-count]
    if not candidate:
        return None
    try:
        return str(ipaddress.ip_address(candidate))
    except ValueError:
        return None


_observation_lock = threading.Lock()
_observed = False


def reset_hop_observation() -> None:
    """Forget that the observation was made. For tests and for a deliberate operator re-read."""
    global _observed
    with _observation_lock:
        _observed = False


def observe_chain_length(value: str) -> int | None:
    """How many entries a forwarded chain carried. A count, and nothing else.

    This is the post-deploy check that lets ``MAO_TRUSTED_PROXY_HOPS`` be set from one real
    observation instead of a guess (see the module docstring). It is deliberately the weakest
    observation that answers the question.

    What leaves this function is an integer. The chain is split on commas, the non-empty pieces
    are counted, and the pieces are dropped: no entry, no address, no hostname and no part of the
    header's text is returned, stored, formatted or logged, here or anywhere downstream of here.
    Every value interpolated into the log record is a number. The record is made at most once per
    process, so this is not a per-request log of the shapes of callers' chains either.

    Returns the count, or None when there is nothing to observe.
    """
    global _observed
    count = sum(1 for entry in str(value).split(",") if entry.strip())
    if count == 0:
        return None
    with _observation_lock:
        first = not _observed
        _observed = True
    if first:
        logger.info(
            "forwarded chain observed: %d entries; MAO_TRUSTED_PROXY_HOPS is currently %d. Set "
            "MAO_TRUSTED_PROXY_HOPS to the number of rightmost entries appended by proxies you "
            "trust, and restart. Only this count is recorded: no entry, address or header text.",
            count, trusted_proxy_hops(),
        )
    return count


def trusts_loopback_hop() -> bool:
    return (os.environ.get(TRUST_LOOPBACK_ENV) or "").strip().lower() in _TRUE


def effective_client_ip(request: Any) -> str | None:
    """The address to rate-limit this request by, or None when there is no peer."""
    peer = getattr(getattr(request, "client", None), "host", None)
    if not peer:
        return None
    if not trusts_loopback_hop() or not _is_loopback(str(peer)):
        return str(peer)
    headers = getattr(request, "headers", {}) or {}
    forwarded = str(headers.get(FORWARDED_FOR_HEADER) or headers.get(FORWARDED_FOR_HEADER.lower()) or "")
    if not forwarded_chain_within_bounds(forwarded):
        return str(peer)                            # absent or over the bound: dropped, never cut
    observe_chain_length(forwarded)                 # a count, never a value: see the docstring
    return address_from_chain(forwarded) or str(peer)   # the hop rule, applied once


__all__ = ["DEFAULT_TRUSTED_HOPS", "FORWARDED_FOR_HEADER", "MAX_FORWARDED_CHAIN_CHARS",
           "MAX_FORWARDED_CHAIN_ENTRIES", "TRUSTED_HOPS_ENV", "TRUST_LOOPBACK_ENV",
           "address_from_chain", "effective_client_ip", "forwarded_chain_within_bounds",
           "observe_chain_length",
           "reset_hop_observation", "trusted_proxy_hops", "trusts_loopback_hop"]
