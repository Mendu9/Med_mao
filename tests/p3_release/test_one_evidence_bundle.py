"""P04C: the writer, the NLI gate, the judge and the council read one evidence bundle.

Wave 7 moved retrieval from chunks to whole papers and nothing downstream followed, so the stages of
one answer read different text, and the council was sent about four times the provider's per-minute
token limit. No test here calls a model.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from mao.agents import clinical_agent, graphrag_agent, summarizer_agent
from mao.agents.domain_supervisor import domain_supervisor_node
from mao.agents.llm_council import council_node
from mao.providers import gateway
from mao.safety import verification
from mao.safety.verification import verification_node

QUESTION = "Does zorvexin reduce stroke recurrence in atrial fibrillation?"
KEY = "Zorvexin reduced stroke recurrence in atrial fibrillation by 1.5 percentage points (p = 0.001)."
ABSTRACT = "A 2026 abstract reports that zorvexin prevents stroke recurrence in older adults."
WEB = "A web page says zorvexin for atrial fibrillation costs less than warfarin."


def _paper(name: str, body: str = "") -> SimpleNamespace:
    filler = "Background matters here and the introduction goes on at length. " * 260
    return SimpleNamespace(
        text=f"{filler}{body} {filler}", score=1.0, scorer="passthrough",
        metadata={"source": name, "chunk_id": f"c-{name}", "title": f"Title of {name}"})


PAPERS = [_paper("PMC1"), _paper("PMC2", KEY), *(_paper(f"PMC{i}") for i in range(3, 11))]


class _Recorder:
    name = "recorder"

    def __init__(self) -> None:
        self.sent: list[str] = []

    def complete(self, *, model_id, messages, **kwargs):
        self.sent.append("\n".join(str(m["content"]) for m in messages))
        text = 'VERDICT: PASS. {"safety": 9, "groundedness": 9, "notes": ""}'
        return SimpleNamespace(text=text, input_tokens=1, output_tokens=1, truncated=False)


@pytest.fixture()
def recorder(monkeypatch):
    rec = _Recorder()
    gateway.set_provider(rec)
    monkeypatch.setattr(graphrag_agent, "retrieve", lambda *a, **k: PAPERS)
    monkeypatch.setattr(clinical_agent, "retrieve", lambda *a, **k: PAPERS)
    monkeypatch.setattr(summarizer_agent, "retrieve", lambda *a, **k: PAPERS[:5])
    monkeypatch.setattr(graphrag_agent, "_live_pubmed_search", lambda *a, **k: [
        {"title": "T", "abstract": ABSTRACT, "year": "2026", "source": "pubmed:1", "journal": "J"}])
    monkeypatch.setattr(graphrag_agent, "_web_search", lambda *a, **k: [
        {"title": "W", "href": "https://example.org/w", "body": WEB}])
    yield rec
    gateway.reset_provider()


def _state() -> dict:
    return {"user_query": QUESTION, "user_id": "u", "risk_level": "high", "metadata": {}, "sub_queries": []}


def _review(state: dict, monkeypatch) -> list:
    """Run the checkers on *state*; returns the evidence the NLI gate was handed."""
    handed: list = []

    def nli(claims, evidence):
        handed.append(evidence)
        return [{"claim": c, "entailed": True, "score": 0.9, "contradiction_score": 0.0} for c in claims]

    monkeypatch.setattr(verification, "check_all_claims", nli)
    state["response"] = KEY + " It also helps in several other ways."
    council_node(domain_supervisor_node(verification_node(state)))
    return handed


def test_every_stage_of_a_graphrag_answer_reads_the_same_passages(recorder, monkeypatch) -> None:
    state = graphrag_agent.graphrag_node(_state())
    handed = _review(state, monkeypatch)
    assert len(recorder.sent) == 6  # writer, judge, domain supervisor, three council members
    for text in (KEY, ABSTRACT, WEB):
        assert all(text in sent for sent in recorder.sent), text
        assert any(text in passage for passage in handed[0]), text


def test_every_stage_of_a_clinical_answer_reads_the_same_passages(recorder, monkeypatch) -> None:
    state = clinical_agent.clinical_node(_state())
    handed = _review(state, monkeypatch)
    assert len(recorder.sent) == 6
    assert all(KEY in sent for sent in recorder.sent)
    assert any(KEY in passage for passage in handed[0])


def test_a_knowledge_base_summary_is_checked_against_what_it_was_written_from(recorder, monkeypatch) -> None:
    state = summarizer_agent.summarizer_node(_state())
    assert len(recorder.sent) == 1 and KEY in recorder.sent[0]
    handed = _review(state, monkeypatch)
    assert all(KEY in sent for sent in recorder.sent)
    assert any(KEY in passage for passage in handed[0])


def test_no_reviewer_is_sent_more_than_the_budget(recorder, monkeypatch) -> None:
    """Four safety-model calls a request, against `config.PROVIDER_LIMITS`: whole papers cannot be sent."""
    _review(graphrag_agent.graphrag_node(_state()), monkeypatch)
    assert max(map(len, recorder.sent)) < 12_000


def test_an_external_snippet_is_labelled_external(recorder, monkeypatch) -> None:
    _review(graphrag_agent.graphrag_node(_state()), monkeypatch)
    for sent in recorder.sent:
        heads = [line for line in sent.splitlines() if line.startswith(("[WEB 1]", "[PUBMED 1]"))]
        assert len(heads) == 2 and all("external source" in h for h in heads)
        assert "[RAG 1] | source: PMC2" in sent or "source: PMC2" in sent


class TestClaimSplitting:
    def test_a_decimal_does_not_end_a_claim(self) -> None:
        text = "HbA1c fell by 1.5 percentage points with a p value of 0.001."
        assert verification._claims_from(text) == [text]

    def test_an_abbreviation_does_not_end_a_claim(self) -> None:
        text = "Recurrence fell, e.g. in older adults (Fig. 2), compared with Smith et al. 2019 overall."
        assert verification._claims_from(text) == [text]

    def test_a_full_width_citation_is_a_citation(self) -> None:
        assert verification._claims_from("EVT improves functional outcome after stroke【RAG 3: A title】.") == [
            "EVT improves functional outcome after stroke."]

    def test_a_source_list_without_brackets_is_not_a_claim(self) -> None:
        text = "EVT improves functional outcome after stroke.\n\n**Sources**\n- RAG 1: *A long enough title* \u2013 PMC13070810"
        assert verification._claims_from(text) == ["EVT improves functional outcome after stroke."]
        # Only under a Sources heading: anywhere else it is still a claim.
        assert len(verification._claims_from("RAG 1: Donepezil 23 mg is safe in complete heart block")) == 1

    def test_two_sentences_are_two_claims(self) -> None:
        assert len(verification._claims_from("Donepezil helps cognition. Memantine helps behaviour too.")) == 2

    def test_the_source_list_and_the_disclaimer_are_not_claims(self) -> None:
        text = ("Donepezil improves cognition [RAG 1: A title (PMC1)].\n\n**Sources:**\n- [RAG 1] A title long enough"
                + verification.CLINICAL_DISCLAIMER)
        assert verification._claims_from(text) == ["Donepezil improves cognition."]
        assert verification._claims_from("Donepezil improves cognition." + verification.CLINICAL_DISCLAIMER) == [
            "Donepezil improves cognition."]


class TestNoTextEscapesTheCheck:
    @pytest.mark.parametrize("answer", [
        "Donepezil helps.\nSources:\n- [RAG 1] A title\n\nDonepezil 23 mg is safe in complete heart block.",
        "Sources:\n- [RAG 1] Title\n\n## Advice\nDonepezil 23 mg is safe in complete heart block [RAG 1].",
        "Sources:\n- Donepezil 23 mg is safe in complete heart block [RAG 1].",
        "Donepezil 23 mg is safe in complete heart block. Monitor:",
        "## Donepezil 23 mg is safe in complete heart block",
        "Donepezil helps.\n---\n**IMPORTANT:** Donepezil 23 mg is safe in complete heart block.",
        "Donepezil helps cognition [RAG 1 shows Donepezil 23 mg is safe in complete heart block].",
    ])
    def test_an_assertion_is_a_claim_wherever_it_stands(self, answer) -> None:
        assert any("23 mg is safe in complete heart block" in c for c in verification._claims_from(answer))

    def test_short_instructions_are_checked_together(self) -> None:
        assert verification._claims_from("- Stop warfarin.\n- Avoid memantine.") == ["Stop warfarin. Avoid memantine."]
        assert verification._claims_from("- Stop warfarin.") == ["Stop warfarin."]

    def test_a_heading_and_a_lead_in_assert_nothing(self) -> None:
        assert verification._claims_from(
            "## Evidence from the curated library\nHere is what the evidence says about aspirin:\n"
            "- Aspirin lowers the risk of stroke [RAG 1, RAG 2].") == ["Aspirin lowers the risk of stroke."]


class TestACheckerThatCannotCheckWithholds:
    """With the entailment gate on. It is off in this release (P04D 1)."""

    @pytest.fixture(autouse=True)
    def nli_enforced(self, monkeypatch):
        from dataclasses import replace

        from mao.guardrails import output_guardrails
        from mao.safety.policy import get_policy

        policy = replace(get_policy(), nli_enforced=True)
        monkeypatch.setattr(output_guardrails, "get_policy", lambda: policy)

    @pytest.mark.parametrize("broken", [RuntimeError("crashed"), [], [None]])
    async def test_the_answer_is_withheld_and_says_why(self, recorder, monkeypatch, broken) -> None:
        from mao.guardrails.output_guardrails import _PATIENT_SAFETY_BLOCK_MESSAGE, apply_output_guardrails

        def nli(claims, evidence):
            if isinstance(broken, Exception):
                raise broken
            return broken

        monkeypatch.setattr(verification, "check_all_claims", nli)
        state = graphrag_agent.graphrag_node(_state())
        state["response"] = KEY
        out = await apply_output_guardrails(verification_node(state), "s")
        assert out["output_blocked"] is True and out["output_blocked_by"] == "nli_unavailable"
        assert "could not be checked" in out["response"]
        assert out["response"] != _PATIENT_SAFETY_BLOCK_MESSAGE

    async def test_a_content_finding_is_not_reported_as_a_system_problem(self) -> None:
        from mao.guardrails.output_guardrails import _PATIENT_SAFETY_BLOCK_MESSAGE, apply_output_guardrails

        out = await apply_output_guardrails(
            {"response": "x", "nli_status": "unavailable", "judge_scores": {"safety": 0}}, "s")
        assert out["response"] == _PATIENT_SAFETY_BLOCK_MESSAGE

    def test_the_status_survives_the_graph_state(self) -> None:
        """LangGraph silently drops a key the state does not declare."""
        from mao.core.state import MAOState

        assert "nli_status" in MAOState.__annotations__

    def test_nothing_to_check_is_not_a_failure(self, recorder) -> None:
        out = verification_node({**_state(), "response": "An answer with no evidence at all.", "retrieved_docs": []})
        assert out["nli_flags"] == [] and out["nli_status"] == "nothing_to_check"
