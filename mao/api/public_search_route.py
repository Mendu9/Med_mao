"""P04J: what both chat routes do on the public demo once the emergency check and the input boundary have run.

The graph is not run and no model is called: `mao.public_search.respond` searches PubMed and the library and lays out
the result from code. Nothing is cached, stored, traced or written to memory, so the de-identified question goes to
NCBI (and to the library's own read-only index) and nowhere else. Only the local request metric is recorded.
"""
from __future__ import annotations

import time
from typing import Any

from fastapi.responses import StreamingResponse

from mao.api import emergency, sse
from mao.monitoring.metrics import record_request
from mao.public_search import respond


async def _result(query: str, request_id: str, start: float) -> tuple[dict[str, Any], float]:
    from mao.api.main import REQUEST_DEADLINE_SECONDS
    from mao.core.deadline import request_deadline

    # The same request bound the graph routes set; each NCBI request also has its own wall-clock bound.
    with request_deadline(REQUEST_DEADLINE_SECONDS):
        result = await respond.run(query, request_id)
    latency_ms = (time.perf_counter() - start) * 1000
    record_request(agent=result["agent_used"], intent=result["intent"], latency_seconds=latency_ms / 1000)
    return result, latency_ms


async def buffered(query: str, request_id: str, start: float, flagged: Any, redaction: list) -> dict[str, Any]:
    """The keyword arguments of the `/chat` route's `ChatResponse`."""
    result, latency_ms = await _result(query, request_id, start)
    return {"response": emergency.with_notice(flagged, result["response"]), "agent_used": result["agent_used"],
            "intent": result["intent"], "metadata": result["metadata"], "request_id": request_id,
            "latency_ms": round(latency_ms, 1), "sources": [], "web_sources": [], "redaction_notice": redaction}


async def streamed(query: str, request_id: str, start: float, flagged: Any, redaction: list) -> StreamingResponse:
    """The `/chat/stream` response: the notice, the whole text in one frame, then the metadata frame."""
    result, _ = await _result(query, request_id, start)
    result["metadata"]["redaction_notice"] = redaction

    def trailer() -> str:
        return sse.meta_payload(result, result["agent_used"], sse.elapsed_ms(start))

    return StreamingResponse(
        emergency.notice_first(flagged, sse.whole_text_stream(text=result["response"], trailer=trailer)),
        media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Request-ID": request_id})
