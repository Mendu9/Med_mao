"""The domain classifier: what it accepts, and what it does with anything else.

R5 — the labels here are imported from `mao.domains`, not spelled. Spelling them
is the defect: this file used to assert `classify_domain(...) == "alzheimer"`,
which agreed with the module and with nothing else in the system, so it stayed
green through the whole period in which the label it asserted could not boost a
single chunk of Corpus V1.
"""
from unittest.mock import patch

from tests.agents.gateway_stub import _completion

from mao.agents import domain_classifier as dc
from mao.agents.domain_classifier import classify_domain, classifier_node
from mao.domains import ALZHEIMERS, GENERAL_HEALTH, STROKE, UNSCOPED
from mao.prompts import get_prompt


def test_alzheimer_query():
    with patch("mao.agents.domain_classifier._llm_classify") as mock:
        mock.return_value = ALZHEIMERS
        assert classify_domain("What are early signs of Alzheimer's?") == ALZHEIMERS

def test_stroke_query():
    with patch("mao.agents.domain_classifier._llm_classify") as mock:
        mock.return_value = STROKE
        assert classify_domain("What is ischemic stroke treatment?") == STROKE

def test_general_query():
    with patch("mao.agents.domain_classifier._llm_classify") as mock:
        mock.return_value = GENERAL_HEALTH
        assert classify_domain("What is a healthy diet?") == GENERAL_HEALTH

def test_invalid_label_falls_back_to_unscoped():
    """Not to a domain. The fallback used to be `"general"`, which made "the
    model said nothing usable" indistinguishable from "this is a general-health
    question" — and since `general` matched no corpus tag, neither could boost.
    `UNSCOPED` scopes nothing by declaration; `general_health` boosts."""
    with patch("mao.agents.domain_classifier._llm_classify") as mock:
        mock.return_value = "cardiology"
        assert classify_domain("Something unclear") == UNSCOPED


def test_a_retired_spelling_is_not_accepted():
    """The model may still emit the old label — a cached prompt, a fine-tune, a
    provider that ignores instructions. It must not be honoured."""
    with patch("mao.agents.domain_classifier._llm_classify") as mock:
        mock.return_value = "alzheimer"
        assert classify_domain("What are early signs of Alzheimer's?") == UNSCOPED

def test_classifier_node_updates_state():
    state = {"pii_scrubbed_query": "amyloid plaques", "sub_queries": ["amyloid plaques"]}
    with patch("mao.agents.domain_classifier._llm_classify") as mock:
        mock.return_value = ALZHEIMERS
        new_state = classifier_node(state)
    assert new_state["domain"] == ALZHEIMERS


# ---------------------------------------------------------------------------
# Registry-owned prompt and role-resolved model
# ---------------------------------------------------------------------------

def test_prompt_comes_from_the_registry() -> None:
    with patch("mao.providers.gateway.complete", return_value=_completion(STROKE)) as chat:
        assert dc._llm_classify("what is ischemic stroke?") == STROKE
    system = chat.call_args.kwargs["messages"][0]["content"]
    assert system == get_prompt("domain.classify").template


def test_classifier_asks_the_gateway_for_a_capability_role() -> None:
    """The agent names a role; only the registry turns that into a model id.

    Asserting the role rather than the resolved id is the stronger check — it
    holds even when the registry rebinds the role to a different model.
    """
    from mao.providers.registry import ModelRole

    with patch("mao.providers.gateway.complete", return_value=_completion(STROKE)) as chat:
        dc._llm_classify("what is ischemic stroke?")
    assert chat.call_args.kwargs["role"] is ModelRole.EXTRACTION_FAST
    assert "model" not in chat.call_args.kwargs


def test_module_holds_no_inline_prompt_constant() -> None:
    assert not hasattr(dc, "_SYSTEM")


def test_the_module_still_makes_a_model_call_per_query() -> None:
    """R-26, pinned where someone removing the call would trip over it.

    The audit proposed retiring this per-query LLM call because it "produces a
    label that cannot boost". Unifying the vocabulary discharged that premise —
    the label boosts now — and whether a model call is worth its latency against
    a deterministic classifier is P2-13's measurement, in the wave where there is
    a second SDK to measure against. Until then the call stays, and replacing it
    with a keyword matcher fails here rather than silently changing the request
    path.
    """
    with patch("mao.providers.gateway.complete", return_value=_completion(STROKE)) as chat:
        classify_domain("what is ischemic stroke?")
    assert chat.call_count == 1, (
        "classify_domain no longer reaches the gateway. Retiring the per-query "
        "model call is P2-13, not a code edit — see the decision recorded in "
        "mao/agents/domain_classifier.py."
    )
