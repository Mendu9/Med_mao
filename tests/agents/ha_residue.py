"""The residue corpus and the sinks, shared by T-41 and T-42: what must reach nothing, and where it is looked for."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from tests.api.ha_app import report_pdf_b64
from tests.trust.test_residue_crosses_no_real_boundary import (
    CARRIED_LINE,
    NEEDLES,
    REPORT_LINES,
    _find_everywhere,
)

#: Nothing of the patient or of the unparsed residue may leave. Synthetic.
PATIENT = "Harold Nkemdirim"
SECRETS = (*NEEDLES, PATIENT, "Nkemdirim", "A1234567")
CARRIED = "Donepezil"
assert PATIENT in "\n".join(REPORT_LINES) and CARRIED in CARRIED_LINE


def body() -> dict[str, Any]:
    return {"query": "Is donepezil safe for this patient?", "user_id": "u-ha",
            "metadata": {"report_b64": report_pdf_b64(REPORT_LINES), "patient_fields": {"patient_name": PATIENT}}}


def log_text(records: list[logging.LogRecord]) -> str:
    """Every record as a handler would write it: the message AND the traceback."""
    formatter = logging.Formatter("%(message)s")
    return "\n".join(formatter.format(record) for record in records)


def sinks(app: Any, response: Any, caplog: Any, run_dir: Path) -> dict[str, Any]:
    """Everything that left the request, by seam."""
    return {"provider": app.provider.sent, "memory": app.memory.calls, "response": response.text,
            "redis": app.redis, "audit": app.audit, "live-evidence": app.evidence_calls,
            "replica-queries": [repr(q) for q in app.replica.queried],
            "logs": log_text(caplog.records),
            "runs": [p.read_text(encoding="utf-8", errors="replace") for p in run_dir.rglob("*") if p.is_file()]}


def leaks(found: dict[str, Any]) -> dict[str, list[str]]:
    return {seam: hits for seam, value in found.items() if (hits := _find_everywhere(value, SECRETS))}
