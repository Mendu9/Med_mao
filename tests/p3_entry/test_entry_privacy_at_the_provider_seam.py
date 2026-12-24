"""Phase-3 entry E5: the E1/E2 privacy repairs hold over the real HTTP surface, asserted at the provider seam and the
memory sink (the boundaries that matter), not at the boundary function's return value.

Re-uses the real-PDF harness of tests/api/test_phi_never_reaches_the_provider.py. Synthetic data only."""
from __future__ import annotations

import base64
import io

import pytest

from tests.api.test_phi_never_reaches_the_provider import (  # noqa: F401  (fixtures)
    DOB,
    MRN,
    NEXT_OF_KIN,
    NHS_NUMBER,
    PATIENT_NAME,
    POSTCODE,
    REPORT_LINES,
    client,
    recording_provider,
)

PHONE = "0113 496 0231"


def _pdf(lines: list[str]) -> str:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    pdf.setFont("Helvetica", 11)
    y = 800
    for line in lines:
        pdf.drawString(50, y, line)
        y -= 16
    pdf.save()
    return base64.b64encode(buffer.getvalue()).decode()


def _sent(provider) -> str:
    return "\n".join(provider.sent) + "\n" + "\n".join(provider.memory.written)


def _assert_no_identifier(provider, *identifiers: str) -> None:
    blob = _sent(provider).casefold()
    blob_ws = " ".join(blob.split())
    for identifier in identifiers:
        assert " ".join(identifier.casefold().split()) not in blob_ws, identifier


def test_identifiers_supplied_under_common_keys_never_reach_the_provider(client, recording_provider) -> None:
    """E2 at the route: `full_name` / `patient_id` / `phone_number` are honoured as identifier keys."""
    body = {
        "query": "Summarise this discharge summary.",
        "user_id": "p3-entry-e5",
        "metadata": {
            "report_b64": _pdf(REPORT_LINES + [f"Contact: {PHONE}"]),
            "patient_fields": {
                "full_name": PATIENT_NAME, "patient_id": MRN, "next_of_kin": NEXT_OF_KIN,
                "date_of_birth": DOB, "nhs_number": NHS_NUMBER, "postcode": POSTCODE, "phone_number": PHONE,
            },
        },
    }
    response = client.post("/chat", json=body)
    assert response.status_code == 200, response.text
    _assert_no_identifier(recording_provider, PATIENT_NAME, MRN, NEXT_OF_KIN, NHS_NUMBER, POSTCODE, PHONE)


def test_a_case_variant_of_the_named_patient_never_reaches_the_provider(client, recording_provider) -> None:
    """E1 at the route: an upper-case variant in the report body and in a structured clinical value."""
    lines = REPORT_LINES + [f"Collateral history from {PATIENT_NAME.upper()} was unavailable."]
    body = {
        "query": "Summarise this discharge summary.",
        "user_id": "p3-entry-e5",
        "metadata": {
            "report_b64": _pdf(lines),
            "patient_fields": {
                "patient_name": PATIENT_NAME, "mrn": MRN, "next_of_kin": NEXT_OF_KIN, "date_of_birth": DOB,
                "nhs_number": NHS_NUMBER, "postcode": POSTCODE,
                "uncertainties": f"carer reports {PATIENT_NAME.upper()} misses doses",
            },
        },
    }
    response = client.post("/chat", json=body)
    assert response.status_code == 200, response.text
    _assert_no_identifier(recording_provider, PATIENT_NAME, PATIENT_NAME.upper())


def test_a_fenced_safety_judge_override_fails_before_any_provider_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """E3 at construction: the registry refuses, so no request can run on a fenced judge."""
    import importlib

    registry = importlib.import_module("mao.providers.registry")
    monkeypatch.setenv(registry.ModelRole.SAFETY_JUDGE.env_var, "openai/gpt-oss-20b")
    with pytest.raises(registry.FencedBindingError):
        registry.ModelRegistry.default()
