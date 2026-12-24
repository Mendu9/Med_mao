"""Owner, 2026-12-20: PDF report uploads are switched off for release 1.

The locked pypdf 7.3.0 joins neighbouring table cells with no separator, and the scrubber
leaks identifiers across some of those joins (A26). Until Phase 3 fixes the extraction, the
API refuses a report outright, on both routes, with one fixed message, before any byte of it
is decoded or read. Typed text is unaffected: it still goes through the scrubber and its
residual check.
"""
from __future__ import annotations

import base64

import pytest
from fastapi.testclient import TestClient

from mao.providers import gateway
from mao.providers.llm.base import ProviderResponse

MESSAGE = "PDF uploads are switched off in this release."
ROUTES = ("/chat", "/chat/stream")
KEYS = ("report_b64", "report_path")
_PDF = base64.b64encode(b"%PDF-1.4\n% invented\n").decode()


class _RecordingProvider:
    name = "recording"

    def __init__(self) -> None:
        self.sent: list[str] = []

    def complete(self, *, model_id, messages, temperature, max_tokens) -> ProviderResponse:
        self.sent.extend(str(m.get("content", "")) for m in messages)
        return ProviderResponse(text="Donepezil is a cholinesterase inhibitor.", input_tokens=1, output_tokens=1)


@pytest.fixture
def provider():
    recording = _RecordingProvider()
    gateway.set_provider(recording)
    yield recording
    gateway.reset_provider()


@pytest.fixture
def client(provider, monkeypatch):
    from mao.agents import clinical_agent

    def never(*args, **kwargs):
        pytest.fail("a report reached the PDF extractor")

    monkeypatch.setattr(clinical_agent, "_extract_pdf_text", never)
    from mao.api.main import app

    with TestClient(app) as test_client:
        yield test_client


def _value(key: str) -> str:
    return _PDF if key == "report_b64" else "/etc/passwd"


class TestAReportIsRefused:
    @pytest.mark.parametrize("route", ROUTES)
    @pytest.mark.parametrize("key", KEYS)
    def test_with_the_fixed_message(self, client, route: str, key: str) -> None:
        response = client.post(route, json={"query": "Summarise this report.", "user_id": "probe",
                                            "metadata": {key: _value(key)}})
        assert response.status_code == 422
        assert response.json() == {"detail": MESSAGE}

    @pytest.mark.parametrize("key", KEYS)
    def test_even_when_empty_or_beside_other_attachments(self, client, key: str) -> None:
        response = client.post("/chat", json={"query": "What is this?", "user_id": "probe",
                                              "metadata": {key: "", "filename": "letter.pdf"}})
        assert response.status_code == 422 and response.json() == {"detail": MESSAGE}

    def test_and_nothing_reaches_the_provider(self, client, provider) -> None:
        client.post("/chat", json={"query": "Summarise this report.", "user_id": "probe",
                                   "metadata": {"report_b64": _PDF}})
        assert provider.sent == []


class TestAnEmergencyStillComesFirst:
    @pytest.mark.parametrize("key", KEYS)
    def test_a_stopped_message_is_answered_not_refused(self, client, key: str) -> None:
        response = client.post("/chat", json={"query": "my dads face has dropped on one side", "user_id": "probe",
                                              "metadata": {key: _value(key)}})
        assert response.status_code == 200
        assert "Note the time" in response.json()["response"]


class TestTypedTextKeepsTheScrubberAndTheResidualCheck:
    IDENTIFIERS = ("943 476 5919", "12/03/1948", "LS16 5PH", "Arthur Kowalczyk")
    QUERY = ("Patient Name: Arthur Kowalczyk. NHS Number: 943 476 5919. DOB: 12/03/1948. "
             "Address: 14 Otley Road, Leeds, LS16 5PH. Does donepezil help memory?")

    def test_no_identifier_reaches_the_provider_and_the_residual_layer_ran(self, client, provider,
                                                                          monkeypatch) -> None:
        from mao.agents import clinical_agent
        from mao.core import pii_scrubber

        seen: list[str] = []
        real = pii_scrubber._residual_edits

        def spy(source, scrubbed, merged):
            seen.append(source)
            return real(source, scrubbed, merged)

        monkeypatch.setattr(pii_scrubber, "_residual_edits", spy)
        monkeypatch.setattr(clinical_agent, "retrieve", lambda *a, **k: [])
        monkeypatch.setattr(clinical_agent, "_web_search_clinical", lambda q: [])
        response = client.post("/chat", json={"query": self.QUERY, "user_id": "probe",
                                              "metadata": {"patient_fields": {"patient_name": "Arthur Kowalczyk"}}})
        assert response.status_code != 500
        assert any("943 476 5919" in s for s in seen), "the residual check did not see the typed query"
        sent = "\n".join(provider.sent) + response.text
        assert [i for i in self.IDENTIFIERS if i in sent] == []
