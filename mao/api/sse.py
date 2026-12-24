"""Server-sent-event framing for the streaming chat endpoint.

Two generators, and the difference between them is a safety decision, not a
performance one:

`raw_token_stream` forwards provider tokens the moment they arrive. Those tokens
have passed through neither the council, the NLI gate, the judge, nor the output
guardrails, so it is only ever reachable when the safety policy exempts the
request from verification — `may_stream_raw_tokens` decides that, and it fails
closed.

`chunked_text_stream` is the default. It streams the text that came *out* of the
verification chain. Slower to first token, deliberately: streaming and
non-streaming must carry equivalent safety guarantees.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

logger = logging.getLogger(__name__)

DONE = "data: [DONE]\n\n"


def sse_encode(token: str) -> str:
    """Encode a token as a safe SSE data line.

    JSON-encoded so newlines, colons and other SSE-special characters cannot
    corrupt the frame or be misread by EventSource. The client must JSON.parse
    each data payload.
    """
    return f"data: {json.dumps(token)}\n\n"


def meta_payload(result: dict[str, Any], agent_used: str, latency_ms: float) -> str:
    """The single metadata frame sent after the last token."""
    metadata = result.get("metadata") or {}
    payload = {
        "intent": result.get("intent", ""),
        "agent_used": agent_used,
        "latency_ms": round(latency_ms, 1),
        "sources": metadata.get("sources", []),
        "web_sources": metadata.get("web_sources", []),
        "uncertainty_flag": metadata.get("uncertainty_flag", False),
        # A-2. The buffered route returns this as a ChatResponse field; the
        # streamed one has only this frame, and the two must not differ about
        # what the boundary removed.
        "redaction_notice": metadata.get("redaction_notice", []),
    }
    # D-03 v1 (SR-01): an evidence refusal is carried on the frame, so the UI can show it as a
    # refusal rather than as an answer. Only when present: every other frame is unchanged.
    if metadata.get("refusal"):
        payload["refusal"] = metadata["refusal"]
    # D-03 HA: likewise, the label of an answer served from the in-image evidence copy. P04J: the public demo's
    # search result, so the app can show an abstract with no labelled conclusion collapsed.
    for key in ("evidence_tier", "evidence_tier_notice", "evidence_search"):
        if metadata.get(key):
            payload[key] = metadata[key]
    return f"data: __meta__:{json.dumps(payload)}\n\n"


async def raw_token_stream(
    *,
    produce_tokens: Callable[[], Iterator[str]],
    submit: Callable[[Callable[[], None]], Any],
    trailer: Callable[[], str],
    request_id: str,
    on_outcome: Callable[[str], None] | None = None,
) -> AsyncIterator[str]:
    """Bridge a synchronous token generator onto the event loop.

    The queue is unbounded, but the producer blocks on each `put` via
    `run_coroutine_threadsafe(...).result()`, so a slow consumer back-pressures
    the producer thread rather than growing the queue without limit.

    `on_outcome` is told once, when the stream ends, what happened to it (F4-3).
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[str | None] = asyncio.Queue()
    failure: list[BaseException] = []

    def _produce() -> None:
        try:
            for token in produce_tokens():
                if token:
                    asyncio.run_coroutine_threadsafe(queue.put(token), loop).result()
        except BaseException as exc:  # noqa: BLE001 - review F4-4: anything that stops the producer is a failure
            failure.append(exc)
            # The type only: a provider error message can echo the prompt it was given.
            logger.error("Token stream failed request_id=%s: %s", request_id, type(exc).__name__)
        finally:
            asyncio.run_coroutine_threadsafe(queue.put(None), loop).result()

    outcome: list[str] = []
    try:
        submit(_produce)

        sent = 0
        while True:
            token = await queue.get()
            if token is None:
                break
            sent += 1
            yield sse_encode(token)
            await asyncio.sleep(0)

        if failure:
            # F4: ONE terminal error, never a success trailer. Headers are already sent, so the status cannot change;
            # the client must treat any tokens it showed as void when `discard_partial` is set.
            outcome.append("refused" if _is_identifier_refusal(failure[0]) else "failed")
            yield error_frame(failure[0], request_id, discard_partial=sent > 0)
            yield DONE
            return

        yield trailer()
        outcome.append("completed")
        yield DONE
    except (asyncio.CancelledError, GeneratorExit):
        outcome.append("cancelled")
        raise
    finally:
        _report(on_outcome, outcome[0] if outcome else "failed", request_id)


def _is_identifier_refusal(exc: BaseException) -> bool:
    from mao.trust.egress.gateway import IdentifierAtEgress

    return isinstance(exc, IdentifierAtEgress)


def _report(on_outcome: Callable[[str], None] | None, outcome: str, request_id: str) -> None:
    """Tell the audit how the stream ended. An audit failure never reaches the client, and logs its type only."""
    if on_outcome is None:
        return
    try:
        on_outcome(outcome)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Stream audit failed request_id=%s: %s", request_id, type(exc).__name__)


def error_frame(exc: BaseException, request_id: str, *, discard_partial: bool) -> str:
    """The terminal `event: error` frame (F4). Non-disclosing: a code, the closed categories, the request id."""
    if _is_identifier_refusal(exc):
        payload: dict[str, Any] = {"code": "IDENTIFIER_AT_EGRESS", "categories": sorted(set(exc.categories)),
                                   "request_id": request_id, "discard_partial": discard_partial}
    else:
        payload = {"code": "STREAM_FAILED", "request_id": request_id, "discard_partial": discard_partial}
    return f"event: error\ndata: {json.dumps(payload)}\n\n"


async def chunked_text_stream(
    *,
    text: str,
    trailer: Callable[[], str],
    on_outcome: Callable[[str], None] | None = None,
) -> AsyncIterator[str]:
    """Chunk already-verified text to the client, word by word. `on_outcome` as in `raw_token_stream`."""
    outcome: list[str] = []
    try:
        for word in text.split(" "):
            if word:
                yield sse_encode(word + " ")
                await asyncio.sleep(0)
        yield trailer()
        outcome.append("completed")
        yield DONE
    except (asyncio.CancelledError, GeneratorExit):
        outcome.append("cancelled")
        raise
    finally:
        _report(on_outcome, outcome[0] if outcome else "failed", "-")


async def whole_text_stream(*, text: str, trailer: Callable[[], str]) -> AsyncIterator[str]:
    """*text* as one frame, then the trailer: the public demo's verbatim sections keep every space (P04J)."""
    yield sse_encode(text)
    yield trailer()
    yield DONE


def elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000
