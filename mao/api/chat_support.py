"""Helpers the chat routes in `mao.api.main` call by name.

Moved out of `main.py` unchanged so the route module stays under its size bound
(`tests/api/test_module_boundaries.py`). `main.py` re-imports each one under the
same name and calls it through that name, so a monkeypatch on
`mao.api.main.<name>` still reaches every call site.
"""

from __future__ import annotations

import logging
from typing import Any

from mao.db.repository import save_chat_session
from mao.trust.egress.gateway import RequestProtection, protected_request

logger = logging.getLogger("mao.api.main")


def _may_cache_response(result: dict[str, Any]) -> bool:
    """Whether a result may be stored and served to a later identical query.

    A withheld answer must not be. `_cache_session` stored `result["response"]`
    unconditionally, so a transient 429 refusal was written under the query key
    for 300 seconds — and the message tells the clinician to "try again in a
    moment", while the retry was served the same cached refusal with
    `served_from_cache=True`. The honesty fix that produced that message is
    correct; caching it undid its only actionable half. A council safety veto
    cached the same way.

    Fails closed. A result whose `output_blocked` flag is missing or not a bool
    has unknown provenance, and unknown provenance is not something to serve
    twice.

    An answer from the in-image evidence copy (D-03 HA) is not cached either: that copy may stop
    being trusted at its next re-verification, and a cached answer would outlive it.

    Nothing is cached on a public Space (P11): its privacy notice says answers are not stored.
    """
    from mao.safety.public_notice import on_public_space

    if on_public_space() or result.get("evidence_tier"):
        return False
    blocked = result.get("output_blocked")
    if blocked is not False:
        return False
    return bool((result.get("response") or "").strip())


def _protected_token_stream(protection: RequestProtection, **call: Any):
    """Re-bind this request's protection around the streamed provider call.

    The `StreamingResponse` body is iterated AFTER the route function returns,
    and `raw_token_stream` runs its producer on an executor thread — neither
    carries the ContextVar the route bound. Without this the one external call
    the streaming route makes would be the one call the run-scoped egress
    assertion does not cover, which is exactly the `/chat` versus `/chat/stream`
    asymmetry this phase has had to close twice already.
    """
    from mao.providers import gateway

    with protected_request(protection):
        yield from gateway.stream(**call)


def _persist_session(
    safe_query: str,
    user_id: str,
    result: dict[str, Any],
    request_id: str,
) -> None:
    """Write one turn's full clinical audit trail. Never raises.

    Used by BOTH /chat and /chat/stream. The streaming path previously wrote no
    ChatSession row at all, so streamed clinical answers — the majority of real
    traffic — left no audit record whatsoever (P1-9).

    Takes only the de-identified query. The raw one is deliberately not a
    parameter, so raw PHI is not carried into a background task, a thread pool,
    or an exception traceback on its way to a database that has no encryption or
    retention controls attached to it.
    """
    # P11: a public Space keeps no turn, whatever DATABASE_URL says; its privacy notice says so.
    from mao.safety.public_notice import on_public_space

    if on_public_space():
        return
    metadata = result.get("metadata") or {}
    try:
        save_chat_session(
            user_id=user_id,
            pii_scrubbed_query=safe_query,
            response=result.get("response", ""),
            agent_used=result.get("agent_used", "unknown"),
            domain=metadata.get("domain"),
            uncertainty_flag=bool(metadata.get("uncertainty_flag", False)),
            council_verdict=result.get("council_verdict"),
            nli_flags=result.get("nli_flags"),
            report_card=result.get("report_card"),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("ChatSession persist failed request_id=%s: %s", request_id, exc)
