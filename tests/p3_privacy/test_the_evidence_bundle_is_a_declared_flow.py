"""P04C: one evidence bundle goes to the writer and to every checker, through the same egress assertion.

The bundle is public evidence; the answer and the question beside it are not. A surname the evidence
happens to contain must not refuse the answer, and the same surname anywhere else still must.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from mao.agents.clinical_agent import _public_evidence
from mao.agents.domain_supervisor import domain_supervisor_node
from mao.agents.llm_council import council_node
from mao.providers import gateway
from mao.rag.evidence_bundle import build_bundle
from mao.safety.verification import _run_judge, _premise_from
from mao.trust.classes import InputChannel
from mao.trust.egress.gateway import RequestProtection, protected_request

SURNAME = "Longmire"
TEXT = f"The {SURNAME} cohort reported that donepezil slowed cognitive decline over two years."
TITLE = f"Cognitive decline in the {SURNAME} cohort: a two year follow up study"


class _Provider:
    name = "recorder"

    def __init__(self) -> None:
        self.sent: list[str] = []

    def complete(self, *, model_id, messages, **kwargs):
        self.sent.append("\n".join(str(m["content"]) for m in messages))
        return SimpleNamespace(text='VERDICT: PASS {"safety": 9}', input_tokens=1, output_tokens=1, truncated=False)


@pytest.fixture()
def provider():
    active = _Provider()
    gateway.set_provider(active)
    yield active
    gateway.reset_provider()


def _bundle():
    return build_bundle("does donepezil slow cognitive decline", [SimpleNamespace(
        text=TEXT, score=1.0, metadata={"source": "PMC1", "chunk_id": "c", "title": TITLE})])


def _request() -> RequestProtection:
    protection = RequestProtection()
    protection.record_identifier("name", SURNAME, InputChannel.QUERY)
    return protection


def _check(answer: str) -> None:
    bundle = _bundle()
    _public_evidence(bundle)
    _run_judge(answer, _premise_from(bundle))
    state = {"response": answer, "retrieved_docs": bundle, "risk_level": "high"}
    council_node(domain_supervisor_node(state))


def test_a_surname_the_evidence_contains_refuses_no_checker(provider) -> None:
    protection = _request()
    with protected_request(protection):
        _check("Donepezil slowed cognitive decline over two years.")
    assert protection.refusals == [] and len(provider.sent) == 5
    assert all(TEXT in sent for sent in provider.sent)


def test_the_same_surname_in_the_answer_still_refuses_every_checker(provider) -> None:
    protection = _request()
    with protected_request(protection):
        _check(f"Donepezil slowed cognitive decline in {SURNAME}.")
    assert provider.sent == [] and len(protection.refusals) == 5


def test_only_what_is_sent_is_registered() -> None:
    """The whole paper used to be registered, so text nobody was sent could mask an identifier."""
    far = f"Nothing else here concerns the matter but {SURNAME} of Ward Nine appears once."
    chunk = SimpleNamespace(text=f"{TEXT} {'Padding sits in this place. ' * 400}{far}", score=1.0,
                            metadata={"source": "PMC1", "chunk_id": "c", "title": TITLE})
    protection = _request()
    with protected_request(protection):
        _public_evidence(build_bundle("does donepezil slow cognitive decline", [chunk]))
    assert TEXT in protection.evidence_texts and not any("Ward Nine" in t for t in protection.evidence_texts)
