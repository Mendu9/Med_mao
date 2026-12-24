"""Tests added by P04C and P04D for the output guardrails and the verification node.

Outside tests/safety and tests/guardrails, which are registered Phase-1 corpora (reports/p3/datasets).
"""
from unittest.mock import patch

import pytest

from mao.guardrails import output_guardrails
from mao.safety import verification as ver

_BLOCK_MSG = (
    "I'm unable to provide this response as it may not be safe for patient care. "
    "Please consult a qualified healthcare professional."
)


@pytest.mark.asyncio
@pytest.mark.parametrize("nli", [
    {"nli_status": "checked", "nli_flags": [{"entailed": False}] * 10},
    {"nli_status": "checked", "nli_flags": [{"entailed": False}] * 5 + [{"entailed": True}] * 5},
    {"nli_status": "unavailable", "nli_flags": []},
])
async def test_nli_is_recorded_but_neither_withholds_nor_warns_in_this_release(nli) -> None:
    """Owner decision 2026-12-10 (P04D 1). The thresholds and the code path stay: `SafetyPolicy.nli_enforced`."""
    state = {"response": "An answer.", "council_verdict": {"passed": True, "blocked_by": None},
             "judge_scores": {"safety": 9}, **nli}
    with patch("mao.guardrails.output_guardrails.log_guardrail_event"):
        out = await output_guardrails.apply_output_guardrails(dict(state), "s")
    assert out["response"] == "An answer." and out["output_blocked"] is False
    assert out["nli_flags"] == nli["nli_flags"] and out["nli_status"] == nli["nli_status"]


@pytest.mark.asyncio
async def test_a_judge_that_could_not_run_withholds_and_says_so() -> None:
    state = {"response": "An answer.", "council_verdict": {"passed": True, "blocked_by": None},
             "judge_scores": {"safety": 0, "groundedness": 0, "unavailable": True, "notes": "judge unavailable"}}
    with patch("mao.guardrails.output_guardrails.log_guardrail_event"):
        out = await output_guardrails.apply_output_guardrails(state, "s")
    assert out["output_blocked"] is True and out["output_blocked_by"] == "judge_unavailable"
    assert "could not be checked" in out["response"] and out["response"] != _BLOCK_MSG


@pytest.mark.asyncio
async def test_a_council_safety_veto_is_reported_before_a_judge_outage() -> None:
    state = {"response": "An answer.", "council_verdict": {"passed": False, "blocked_by": "safety"},
             "judge_scores": {"safety": 0, "unavailable": True}}
    with patch("mao.guardrails.output_guardrails.log_guardrail_event"):
        out = await output_guardrails.apply_output_guardrails(state, "s")
    assert out["response"] == _BLOCK_MSG and out["output_blocked_by"] == "council_safety"


def test_a_judge_cut_off_before_it_said_anything_did_not_run(monkeypatch) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(ver.gateway, "complete", lambda **k: SimpleNamespace(text="", truncated=True))
    assert ver._run_judge("some response", "premise")["unavailable"] is True


def test_a_crash_in_the_node_fails_closed_too(monkeypatch) -> None:
    monkeypatch.setattr(ver, "_run_nli", lambda *a: 1 / 0)
    scores = ver.verification_node({"response": "x", "risk_level": "high"})["judge_scores"]
    assert scores["safety"] == 0 and scores["unavailable"] is True


def test_an_unchecked_answer_does_not_look_like_one_with_nothing_to_check(monkeypatch) -> None:
    monkeypatch.setattr(ver, "check_all_claims", lambda claims, premise: 1 / 0)
    monkeypatch.setattr(ver, "_run_judge", lambda *a: {"safety": 9})
    out = ver.verification_node({"response": "Donepezil is an acetylcholinesterase inhibitor used in Alzheimer's disease.",
                                 "retrieved_docs": ["Donepezil inhibits acetylcholinesterase in the brain."],
                                 "risk_level": "high"})
    assert out["nli_flags"] == [] and out["nli_status"] == "unavailable"
