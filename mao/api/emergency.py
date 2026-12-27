"""The emergency check at the edge of both chat routes, and the public Space's refusal of attachments.

The check runs before anything that can refuse or run out: rate limit, daily cap, guardrails, graph. Request
validation runs before any route, so `answer_invalid_emergencies` covers a message that is, say, too long. Nothing
here logs, traces or stores the message.
"""
from __future__ import annotations

import asyncio
import contextlib
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exception_handlers import http_exception_handler, request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse

from mao.api import report_uploads, sse
from mao.safety.emergency import NOTICE, Outcome, check, without_stopped
from mao.safety.public_notice import ATTACHMENTS_REFUSED, on_public_space, refuses_attachments

AGENT = "emergency_check"
INTENT = "emergency"
#: How much of a stopped message the dosing rule reads (the route accepts 8,000 characters).
_DOSING_READ = 8000


def _stop_text(outcome: Outcome, query: str) -> str:
    """The emergency message; on the public demo a personal-dosing question also gets the dosing refusal line
    (owner ruling, third run, P12), and a personal question naming a medicine the personal refusal (owner rulings on
    the sixth run, point 2), as on the search path. The check itself is not changed.

    After a self-harm message the crisis text stands alone, unless the message names a medicine as typed (senior
    reviewer, 2026-12-24): a guess at a misspelt word, or a list of numbers, must not stand beside it."""
    from mao.public_search import medicines, spelling
    from mao.public_search.emergency_numbers import reply
    from mao.public_search.rules import refusal

    if not (query and on_public_space()):
        return outcome.message
    read = query[:_DOSING_READ]
    if outcome.kind == "self_harm" and not medicines.named(spelling.without_german_words(read)):
        return outcome.message
    # The number asked for, if one is asked for, then the refusal: the emergency message is always first.
    return "\n\n".join(part for part in (outcome.message, reply(read), refusal(read)) if part)


def stopped(outcome: Outcome, query: str = "") -> dict[str, Any]:
    """The `/chat` body for a message that stops here."""
    return {"response": _stop_text(outcome, query), "agent_used": AGENT, "intent": INTENT, "metadata": {"emergency": outcome.kind},
            "request_id": uuid.uuid4().hex, "latency_ms": 0.0}


def stopped_stream(outcome: Outcome, query: str = "") -> StreamingResponse:
    """The same answer on `/chat/stream`."""
    frames = sse.chunked_text_stream(text=_stop_text(outcome, query),
                                     trailer=lambda: sse.meta_payload({"intent": INTENT}, AGENT, 0.0))
    return StreamingResponse(frames, media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


def with_notice(outcome: Outcome, text: str) -> str:
    return f"{outcome.notice}\n\n{text}" if outcome.notice else text


def placed(outcome: Outcome, result: dict[str, Any]) -> str:
    """The reply with its notice: above it, or below the numbers when a number was asked for (S9, 2026-12-26)."""
    from mao.public_search.emergency_numbers import leads
    from mao.public_search.emergency_numbers import with_notice as below_the_numbers

    if outcome.notice and leads(result["response"]):
        return below_the_numbers(result["response"], outcome.notice)
    return with_notice(outcome, result["response"])


async def first(query: str) -> Outcome:
    """The check of the new message, in a worker thread so that a long one holds up no other visitor."""
    return await asyncio.to_thread(check, query)


async def off_the_loop(build: Callable[..., Any], outcome: Outcome, query: str) -> Any:
    """*build* (`stopped` or `stopped_stream`) in a worker thread: the refusal rules read the whole message."""
    return await asyncio.to_thread(build, outcome, query)


async def after_history(outcome: Outcome, turns: list[dict[str, str]]) -> tuple[Outcome, list[dict[str, str]]]:
    """A stopped message goes no further on a later turn either, and the notice stays up after one. Only the turns
    the graph would see are read, in a worker thread."""
    kept, stopped_before = await asyncio.to_thread(without_stopped, turns)
    return (NOTICE if stopped_before and not outcome.notice else outcome), kept  # type: ignore[return-value]


async def notice_first(outcome: Outcome, frames: AsyncIterator[str],
                       on_outcome: Callable[[str], None] | None = None) -> AsyncIterator[str]:
    """*frames*, after the notice when there is one. A client that leaves during the notice is still audited."""
    async with contextlib.aclosing(frames):  # type: ignore[type-var]
        if outcome.notice:
            try:
                yield sse.sse_encode(outcome.notice + "\n\n")
            except (GeneratorExit, asyncio.CancelledError):
                sse._report(on_outcome, "cancelled", "-")
                raise
        async for frame in frames:
            yield frame


def refuse_public_attachments(metadata: dict[str, Any]) -> None:
    if refuses_attachments(metadata):
        raise HTTPException(status_code=400, detail=ATTACHMENTS_REFUSED)


async def _invalid(request: Request, exc: RequestValidationError) -> Response:
    query = exc.body.get("query") if isinstance(exc.body, dict) else None
    notice = ""
    if request.url.path in ("/chat", "/chat/stream") and isinstance(query, str):
        outcome = await first(query)
        if outcome.message:
            if request.url.path == "/chat/stream":
                return await off_the_loop(stopped_stream, outcome, query)
            return JSONResponse({**await off_the_loop(stopped, outcome, query), "sources": [], "web_sources": [], "redaction_notice": []})
        notice = outcome.notice
    if report_uploads.refused(exc.errors()):
        # Owner, 2026-12-20: one fixed message, keeping the notice as `_refused` does.
        detail = f"{notice}\n\n{report_uploads.MESSAGE}" if notice else report_uploads.MESSAGE
        return JSONResponse({"detail": detail}, status_code=422)
    return await request_validation_exception_handler(request, exc)


async def _refused(request: Request, exc: HTTPException) -> Response:
    notice = getattr(request.state, "emergency_notice", "")
    if notice and isinstance(exc.detail, str):
        exc = HTTPException(exc.status_code, f"{notice}\n\n{exc.detail}", exc.headers)
    return await http_exception_handler(request, exc)


def install(app: FastAPI) -> None:
    """An emergency outranks request validation, and a refusal keeps the notice."""
    app.add_exception_handler(HTTPException, _refused)  # type: ignore[arg-type]
    app.add_exception_handler(RequestValidationError, _invalid)  # type: ignore[arg-type]
