"""P04J: what both chat routes do on the public demo once the emergency check and the input boundary have run.

The graph is not run and no model is called: `mao.public_search.respond` searches PubMed and the library and lays out
the result from code. Nothing is cached, stored, traced or written to memory, so the de-identified question goes to
NCBI (and to the library's own read-only index) and nowhere else. Only the local request metric is recorded.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import threading
import time
from collections.abc import AsyncIterator
from typing import Any

from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from mao.api import emergency, sse
from mao.core.context_pool import submit_in_context
from mao.monitoring.metrics import record_request
from mao.public_search import leaving, respond, spelling


logger = logging.getLogger(__name__)
#: The page asks for the steps of a search with this header (S9). Without it the reply is what it always was.
STEPS_HEADER = "x-mao-steps"


async def _result(query: str, request_id: str, start: float) -> tuple[dict[str, Any], float]:
    from mao.api.main import REQUEST_DEADLINE_SECONDS
    from mao.core.deadline import request_deadline

    # The same request bound the graph routes set; each NCBI request also has its own wall-clock bound.
    with request_deadline(REQUEST_DEADLINE_SECONDS):
        result = await respond.run(query, request_id)
    latency_ms = (time.perf_counter() - start) * 1000
    record_request(agent=result["agent_used"], intent=result["intent"], latency_seconds=latency_ms / 1000)
    return result, latency_ms


def flagged_after_correction(query: str, flagged: Any) -> Any:
    """The emergency check read again on the corrected question (ruling on C3, condition b). It adds a message or a
    notice and never takes one away; *flagged* is what it said of the text as typed."""
    corrected = spelling.correct(query)
    if corrected == query:
        return flagged
    again = emergency.check(corrected)
    return again if again.message or (again.notice and not flagged.notice) else flagged


async def _flagged(query: str, flagged: Any) -> Any:
    """`flagged_after_correction` in the executor, with this request's context (P3 privacy guard)."""
    from mao.api.executor import get_executor

    return await asyncio.wrap_future(submit_in_context(get_executor(), flagged_after_correction, query, flagged))


async def buffered(query: str, request_id: str, start: float, flagged: Any, redaction: list) -> dict[str, Any]:
    """The keyword arguments of the `/chat` route's `ChatResponse`."""
    flagged = await _flagged(query, flagged)
    if flagged.message:
        return {**emergency.stopped(flagged, query), "request_id": request_id, "sources": [], "web_sources": [],
                "redaction_notice": redaction}
    result, latency_ms = await _result(query, request_id, start)
    return {"response": emergency.placed(flagged, result), "agent_used": result["agent_used"],
            "intent": result["intent"], "metadata": result["metadata"], "request_id": request_id,
            "latency_ms": round(latency_ms, 1), "sources": [], "web_sources": [], "redaction_notice": redaction}


async def _with_steps(request_id: str, start: float, flagged: Any, redaction: list,
                      steps: asyncio.Queue[str], search: asyncio.Task, left: threading.Event) -> AsyncIterator[str]:
    """Each step's key as it starts, then the reply. A refusal after the first frame can no longer change the status, so
    it is a frame of its own, with the status and the detail the route would have answered."""
    waiting: asyncio.Future[str] | None = None
    try:
        while not search.done() or not steps.empty():
            waiting = asyncio.ensure_future(steps.get())
            await asyncio.wait({waiting, search}, return_when=asyncio.FIRST_COMPLETED)
            if waiting.done():
                yield f"data: __step__:{waiting.result()}\n\n"
            else:
                waiting.cancel()
        try:
            result, _ = search.result()
        except HTTPException as exc:
            yield f"data: __refused__:{json.dumps({'status': exc.status_code, 'detail': exc.detail})}\n\n"
        except Exception as exc:  # noqa: BLE001 - the type only: a message could echo the question
            logger.error("public search failed request_id=%s: %s", request_id, type(exc).__name__)
            yield sse.error_frame(exc, request_id, discard_partial=False)
        else:
            result["metadata"]["redaction_notice"] = redaction
            yield sse.sse_encode(emergency.placed(flagged, result))
            yield sse.meta_payload(result, result["agent_used"], sse.elapsed_ms(start))
        yield sse.DONE
    finally:
        left.set()  # the search's thread cannot be cancelled: it stops at its next step, and keeps its ticket until then
        if waiting is not None:
            waiting.cancel()
        search.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await search


async def streamed(query: str, request_id: str, start: float, flagged: Any, redaction: list, *,
                   steps: bool = False) -> StreamingResponse:
    """The `/chat/stream` response: the notice and the whole text in one frame, then the metadata frame. With *steps*,
    the steps of the search come first, as they start."""
    flagged = await _flagged(query, flagged)
    if flagged.message:
        return emergency.stopped_stream(flagged, query)
    headers = {"Cache-Control": "no-cache", "X-Request-ID": request_id}
    if steps:
        queue: asyncio.Queue[str] = asyncio.Queue()
        loop = asyncio.get_running_loop()
        left = threading.Event()
        sign = leaving.left.set(left)
        token = respond.on_step.set(lambda name: loop.call_soon_threadsafe(queue.put_nowait, name))
        try:  # created here, inside this request's context, which the task keeps
            search = asyncio.create_task(_result(query, request_id, start))
        finally:
            respond.on_step.reset(token)
            leaving.left.reset(sign)
        return StreamingResponse(_with_steps(request_id, start, flagged, redaction, queue, search, left),
                                 media_type="text/event-stream", headers=headers)
    result, _ = await _result(query, request_id, start)
    result["metadata"]["redaction_notice"] = redaction

    def trailer() -> str:
        return sse.meta_payload(result, result["agent_used"], sse.elapsed_ms(start))

    return StreamingResponse(
        sse.whole_text_stream(text=emergency.placed(flagged, result), trailer=trailer),
        media_type="text/event-stream", headers=headers)
