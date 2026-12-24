"""The canonical Run / Stage / Event record (RE-1, ``mao.observability.run_event/1.0.0``).

``run_event``          the frozen types, vocabulary and content rule
``validate``           header / event / run validation (W7-R5 thread counts included)
``writer`` / ``reader``  canonical JSONL, append-only, validated in both directions
``environment``        code identity and thread counts for a header
``recorder``           the per-request, context-bound event recorder (never fails a request)
``adapters``           TraceSchema, StagedRunRecord + checkpoint and StageObservation -> RE-1
``sink``               the bounded, non-blocking request-path file sink
``retrieval_observer`` retrieval-stage events through the existing stage-observer seam
``explorer``           Run Explorer query functions
``importers``          W4-W7S1 run records -> RE-1, for inspection
``sse``                the offline SSE projection Phase 3 consumes

Nothing here imports ``mao.control``: this package is on the request path.
"""
from mao.observability.run_event import (
    EVENT_TYPES,
    SCHEMA_ID,
    Event,
    Run,
    RunEventError,
    RunHeader,
    is_ident1,
    is_token,
)

__all__ = [
    "EVENT_TYPES",
    "SCHEMA_ID",
    "Event",
    "Run",
    "RunEventError",
    "RunHeader",
    "is_ident1",
    "is_token",
]
