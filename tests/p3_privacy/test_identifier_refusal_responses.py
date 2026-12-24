"""F4 (owner directive "Close critical Phase-3 boundaries" s.5): an identifier refused at egress fails the whole request
with a structured, non-disclosing response - a 422 before streaming, one terminal error event after streaming headers -
never a silent "no evidence", never a success, and never a value, offset or caller key text in any response or log.

Owner decision: a genuine identifier refusal at ANY optional sink fails the whole request. Synthetic and hermetic."""
# ruff: noqa: F811  (pytest fixtures imported from the shared provider-seam harness)
from __future__ import annotations

import asyncio
import json
import logging

import pytest
from fastapi import HTTPException

from mao.trust.egress.gateway import (
    CATEGORIES,
    EgressRefused,
    IdentifierAtEgress,
    RequestProtection,
    current_protection,
    identifier_category,
)
from tests.api.test_phi_never_reaches_the_provider import client, recording_provider  # noqa: F401  (fixtures)
from tests.p3_entry.test_entry_privacy_at_the_provider_seam import _pdf, _sent

NAME = "Harold Nkemdirim"
SECRET = "Nkemdirim"
FIELDS = {"patient_name": NAME, "nhs_number": "943 476 5919"}
ROUTES = ["/chat", "/chat/stream"]


def _obfuscated_query() -> dict:
    """A query that names the patient split by a zero-width space: removal misses it, the egress assertion refuses."""
    return {"query": "Is Harold Nkem​dirim safe on donepezil?", "user_id": "f4",
            "metadata": {"patient_fields": dict(FIELDS)}}


def _assert_no_disclosure(text: str) -> None:
    for needle in (SECRET, "Nkem​dirim", "943 476 5919", "PATIENT_NAME", "FIELD_", "OBFUSCATED_ONLY"):
        assert needle not in text, needle


# --- closed vocabulary -------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("kind", "category"), [
    ("NAME:report", "NAME"), ("FIELD_PATIENT_NAME:structured_fields", "NAME"),
    ("OBFUSCATED_ONLY_SURNAME:structured_fields", "NAME"), ("PATIENT_NAME:structured_fields", "NAME"),
    ("FIELD_DOB:structured_fields", "DATE_OF_BIRTH"), ("DOB:query", "DATE_OF_BIRTH"),
    ("FIELD_NHS_NUMBER:structured_fields", "RECORD_ID"), ("MRN:report", "RECORD_ID"),
    ("FIELD_TELEPHONE:structured_fields", "CONTACT"), ("EMAIL:query", "CONTACT"),
    ("POSTCODE:report", "ADDRESS"), ("FIELD_STREET_ADDRESS:structured_fields", "ADDRESS"),
    ("SOMETHING_NEW:query", "OTHER_IDENTIFIER"), ("FIELD_NKEMDIRIM:structured_fields", "OTHER_IDENTIFIER"),
])
def test_every_kind_maps_into_the_closed_vocabulary_and_never_echoes_a_key(kind: str, category: str) -> None:
    assert identifier_category(kind) == category and category in CATEGORIES


def test_an_identifier_refusal_is_typed_and_recorded_on_the_request() -> None:
    from mao.trust.classes import InputChannel, TrustClass
    from mao.trust.egress.gateway import PrivateIdentifier, authorise, protected_request
    from mao.trust.egress.policy import Destination, EgressPurpose

    protection = RequestProtection(trace_id="t")
    protection.identifiers.append(PrivateIdentifier("FIELD_PATIENT_NAME", NAME, InputChannel.STRUCTURED_FIELDS))
    with protected_request(protection), pytest.raises(IdentifierAtEgress) as refused:
        authorise(destination=Destination.WEB_SEARCH, purpose=EgressPurpose.EVIDENCE_SEARCH,
                  trust_class=TrustClass.SAFE_DERIVED_TEXT, texts=[f"{NAME} bradycardia"])
    assert refused.value.categories == ("NAME",)
    assert protection.refusals == ["NAME"]
    _assert_no_disclosure(str(refused.value))


def test_a_policy_fault_is_not_an_identifier_refusal_and_records_nothing() -> None:
    from mao.trust.classes import TrustClass
    from mao.trust.egress.gateway import authorise, protected_request
    from mao.trust.egress.policy import Destination, EgressPurpose

    protection = RequestProtection(trace_id="t")
    with protected_request(protection), pytest.raises(EgressRefused) as refused:
        authorise(destination=Destination.WEB_SEARCH, purpose=EgressPurpose.EVIDENCE_SEARCH,
                  trust_class=TrustClass.RAW_SENSITIVE_INPUT, texts=["x"])
    assert not isinstance(refused.value, IdentifierAtEgress)
    assert protection.refusals == []


# --- phase A: before streaming, both routes -----------------------------------------------------------------------


@pytest.mark.parametrize("route", ROUTES)
def test_a_genuine_identifier_refusal_is_a_structured_422_on_both_routes(client, recording_provider, caplog,
                                                                         route: str) -> None:
    caplog.set_level(logging.DEBUG)
    response = client.post(route, json=_obfuscated_query())
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "IDENTIFIER_AT_EGRESS"
    assert detail["categories"] == ["NAME"]
    assert detail["request_id"] and detail["remedy"]
    assert "dirim" not in _sent(recording_provider)
    _assert_no_disclosure(response.text)
    _assert_no_disclosure(caplog.text)


@pytest.mark.parametrize("route", ROUTES)
def test_a_refusal_swallowed_by_an_agent_at_an_optional_sink_still_fails_the_request(
        client, recording_provider, monkeypatch, route: str) -> None:
    """Owner decision: an identifier refusal at ANY optional sink fails the whole request, even if the agent recovered."""
    from mao.agents import clinical_agent
    from mao.trust.egress import sinks

    def retrieve_with_a_swallowed_refusal(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        try:
            sinks.authorise_web_search(f"{NAME} literature")
        except Exception:  # noqa: BLE001 - the swallow under test
            pass
        return []

    monkeypatch.setattr(clinical_agent, "retrieve", retrieve_with_a_swallowed_refusal)
    lines = ["LEEDS MEMORY SERVICE - CLINIC LETTER", "", "MMSE was 21/30. Donepezil 5 mg once daily."]
    body = {"query": "Summarise this clinic letter.", "user_id": "f4",
            "metadata": {"report_b64": _pdf(lines), "patient_fields": dict(FIELDS)}}
    response = client.post(route, json=body)
    assert response.status_code == 422, response.text
    assert response.json()["detail"]["code"] == "IDENTIFIER_AT_EGRESS"


def _route_with_graph(monkeypatch, behaviour):  # noqa: ANN001, ANN202
    import mao.api.main as main

    calls: list[str] = []
    monkeypatch.setattr(main, "_persist_session", lambda *a, **k: calls.append("persist"))
    monkeypatch.setattr(main, "safe_set", lambda *a, **k: calls.append("cache"))

    import mao.api.invocation as invocation

    # Below the real run_graph, which is where the F4 refusal check lives.
    monkeypatch.setattr(invocation, "invoke_with_usage", lambda graph, state: behaviour(current_protection()))
    return calls


@pytest.mark.parametrize("route", ROUTES)
def test_a_recorded_refusal_wins_over_a_successful_graph_and_nothing_is_persisted_or_cached(
        client, recording_provider, monkeypatch, route: str) -> None:
    def succeed_after_a_refusal(protection):  # noqa: ANN001, ANN202
        protection.refusals.append("NAME")
        return {"answer": "an answer the agent produced anyway", "agent_used": "rag", "intent": "rag"}

    calls = _route_with_graph(monkeypatch, succeed_after_a_refusal)
    response = client.post(route, json={"query": "donepezil dose", "user_id": "f4"})
    assert response.status_code == 422
    assert "an answer the agent produced anyway" not in response.text
    assert calls == []


@pytest.mark.parametrize("route", ROUTES)
def test_a_graph_failure_after_a_refusal_is_the_refusal_not_a_500(client, recording_provider, monkeypatch,
                                                                  route: str) -> None:
    def fail_after_a_refusal(protection):  # noqa: ANN001, ANN202
        protection.refusals.append("RECORD_ID")
        raise HTTPException(status_code=500, detail="graph failed")

    _route_with_graph(monkeypatch, fail_after_a_refusal)
    response = client.post(route, json={"query": "donepezil dose", "user_id": "f4"})
    assert response.status_code == 422 and response.json()["detail"]["categories"] == ["RECORD_ID"]


@pytest.mark.parametrize("route", ROUTES)
def test_a_graph_failure_without_a_refusal_stays_a_500(client, recording_provider, monkeypatch, route: str) -> None:
    def fail(protection):  # noqa: ANN001, ANN202
        raise HTTPException(status_code=500, detail="graph failed")

    _route_with_graph(monkeypatch, fail)
    assert client.post(route, json={"query": "donepezil dose", "user_id": "f4"}).status_code == 500


def test_a_refusal_does_not_carry_over_to_the_next_request(client, recording_provider) -> None:
    assert client.post("/chat", json=_obfuscated_query()).status_code == 422
    clean = {"query": "Is donepezil safe with bradycardia?", "user_id": "f4",
             "metadata": {"patient_fields": dict(FIELDS)}}
    assert client.post("/chat", json=clean).status_code == 200


# --- phase B: after streaming headers -----------------------------------------------------------------------------


def _collect(produce) -> list[str]:  # noqa: ANN001
    from mao.api import sse

    async def run() -> list[str]:
        frames = []
        async for frame in sse.raw_token_stream(produce_tokens=produce, submit=lambda fn: asyncio.get_running_loop()
                                                .run_in_executor(None, fn), trailer=lambda: "data: __meta__:{}\n\n",
                                                request_id="rid-1"):
            frames.append(frame)
        return frames

    return asyncio.run(run())


def _error_frame(frames: list[str]) -> dict:
    errors = [f for f in frames if f.startswith("event: error")]
    assert len(errors) == 1, frames
    return json.loads(errors[0].split("data: ", 1)[1])


def test_an_identifier_refusal_after_headers_is_one_terminal_error_and_no_success_trailer() -> None:
    def refuse():  # noqa: ANN202
        raise IdentifierAtEgress(("NAME",), "model_provider", "general_synthesis")
        yield ""  # pragma: no cover

    frames = _collect(refuse)
    assert _error_frame(frames) == {"code": "IDENTIFIER_AT_EGRESS", "categories": ["NAME"], "request_id": "rid-1",
                                    "discard_partial": False}
    assert not any(f.startswith("data: ") and "__meta__" in f for f in frames)
    assert not [f for f in frames if f.startswith("data: ") and not f.startswith("data: [DONE]")]
    assert frames[-1].startswith("data: [DONE]")


def test_a_failure_after_tokens_were_sent_tells_the_client_to_discard_them() -> None:
    def tokens_then_fail():  # noqa: ANN202
        yield "partial "
        yield "answer"
        raise RuntimeError(f"provider failed for {NAME}")

    frames = _collect(tokens_then_fail)
    assert _error_frame(frames) == {"code": "STREAM_FAILED", "request_id": "rid-1", "discard_partial": True}
    assert not any("__meta__" in f for f in frames)
    _assert_no_disclosure("".join(frames))


def test_a_clean_stream_still_ends_with_its_trailer() -> None:
    frames = _collect(lambda: iter(["fine"]))
    assert not any(f.startswith("event: error") for f in frames)
    assert any("__meta__" in f for f in frames) and frames[-1].startswith("data: [DONE]")


# --- review F4-1: a refusal at the memory write (after run_graph, inside finalize_response) -------------------------


@pytest.mark.parametrize("route", ROUTES)
def test_a_refusal_at_the_memory_write_fails_the_request_before_persistence_or_caching(
        client, recording_provider, monkeypatch, route: str) -> None:
    """The memory write is an EXTERNAL_MEMORY egress made after run_graph; `remember_node` swallows its refusal."""
    import mao.api.main as main
    from mao.memory.interface import set_memory_store
    from mao.trust.egress import sinks

    class AuthorisingMemory:
        def recall(self, query, user_id):  # noqa: ANN001, ANN201
            return ""

        def remember(self, query, response, user_id):  # noqa: ANN001, ANN201
            sinks.authorise_memory_write([query, f"{response} for {NAME}"])

    set_memory_store(AuthorisingMemory())
    calls: list[str] = []
    monkeypatch.setattr(main, "_persist_session", lambda *a, **k: calls.append("persist"))
    monkeypatch.setattr(main, "safe_set", lambda *a, **k: calls.append("cache"))
    body = {"query": "Is donepezil safe with bradycardia?", "user_id": "f4",
            "metadata": {"patient_fields": dict(FIELDS)}}
    response = client.post(route, json=body)
    assert response.status_code == 422, response.text
    assert response.json()["detail"]["code"] == "IDENTIFIER_AT_EGRESS"
    assert calls == []
    _assert_no_disclosure(response.text)
