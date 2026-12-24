"""PDF report uploads are switched off for release 1 (owner, 2026-12-20; A26).

The locked pypdf 7.3.0 joins neighbouring table cells with no separator, and the scrubber leaks
identifiers across some of those joins. Until Phase 3 extracts in layout mode and checks every
privacy property on the locked pypdf, the API takes no report at all: a request that carries
`report_b64` or `report_path`, whatever its value, is refused on the request model, so `/chat`
and `/chat/stream` cannot drift apart and no byte of the report is decoded or read. The refusal
is raised as its own exception class, and `mao.api.emergency` answers it with the fixed message after
the emergency check, so a message that must stop is still answered first. Typed text is not
affected.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

REPORT_KEYS: frozenset[str] = frozenset({"report_b64", "report_path"})
MESSAGE = "PDF uploads are switched off in this release."


class ReportUploadsOff(ValueError):
    """The request carried a report; pydantic keeps the instance in the error's ``ctx``."""


def refuse(metadata: Mapping[str, Any]) -> None:
    """Raise the switched-off error if the request carries a report under either key."""
    if REPORT_KEYS.intersection(metadata):
        raise ReportUploadsOff(MESSAGE)


def refused(errors: Iterable[Mapping[str, Any]]) -> bool:
    """Whether a request's validation errors include the switched-off refusal."""
    return any(isinstance((error.get("ctx") or {}).get("error"), ReportUploadsOff) for error in errors)
