"""Operator-only access for read-only inspection routes (Group-D Join; W10 review NR-4).

The Run Explorer API (`mao/api/routes/runs.py`) returns only RE-1 values - ids,
tokens, IDENT-1 strings, counts, ranks, scores, timings - but the doc_ids and
ranks of request runs are still enumerable, and which documents a clinical
question retrieved is not something an anonymous caller should be able to page
through. So the routes are operator-only, and OFF unless an operator key is
configured:

* no `MAO_OPERATOR_API_KEY` -> 404, as if the route did not exist;
* a missing or wrong `X-MAO-Operator-Key` -> 401;
* the right key -> the read-only route.

Same constant-time comparison as the corpus-ingestion key, and deliberately a
different secret: reading runs and writing evidence are different authorities.
"""
from __future__ import annotations

import hmac
import logging
import os
from typing import Any

from fastapi import Depends, Header, HTTPException

logger = logging.getLogger(__name__)

OPERATOR_API_KEY_ENV = "MAO_OPERATOR_API_KEY"
OPERATOR_KEY_HEADER = "X-MAO-Operator-Key"


def operator_api_key() -> str:
    """The configured operator secret; empty (operator routes disabled) when unconfigured."""
    return os.getenv(OPERATOR_API_KEY_ENV, "").strip()


def require_operator_key(presented: str | None = Header(default=None, alias=OPERATOR_KEY_HEADER)) -> None:
    """Admit an operator, or refuse - with 404 while operator routes are disabled."""
    configured = operator_api_key()
    if not configured:
        raise HTTPException(status_code=404, detail="Not Found")
    if presented is None or not hmac.compare_digest(presented.encode("utf-8"), configured.encode("utf-8")):
        logger.warning("Rejected an unauthorized operator request")
        raise HTTPException(status_code=401, detail="Missing or invalid operator key.")


def include_operator_routes(app: Any) -> None:
    """Register the operator-only routers on *app*: every route behind :func:`require_operator_key`, unlisted."""
    from mao.api.routes.runs import router as runs_router

    app.include_router(runs_router, dependencies=[Depends(require_operator_key)], include_in_schema=False)


__all__ = ["OPERATOR_API_KEY_ENV", "OPERATOR_KEY_HEADER", "include_operator_routes", "operator_api_key",
           "require_operator_key"]
