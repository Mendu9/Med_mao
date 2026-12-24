"""The D-03 v1 rule (d) guard (`tests/refusal_guard.py`) is installed and counts what it must.

The end-to-end proof that it fails a test is the run that caught the four trust/privacy modules which
were passing on the evidence refusal; here the parts it relies on are pinned so it cannot quietly
stop counting (a wrapper that is not installed, or that an agent module does not see, catches nothing).
"""
from __future__ import annotations

import pytest

from tests import refusal_guard


@pytest.mark.parametrize(
    "module_name",
    ["mao.agents.evidence_refusal", "mao.agents.graphrag_agent", "mao.agents.clinical_agent",
     "mao.agents.summarizer_agent"],
)
def test_every_module_that_can_refuse_sees_the_counting_wrapper(module_name: str) -> None:
    import importlib

    module = importlib.import_module(module_name)
    assert getattr(module.refusal_state, "_d03_refusal_guard", False), (
        f"{module_name}.refusal_state is not the guard's wrapper: refusals there are not counted"
    )


def test_a_refusal_is_counted_for_the_running_test() -> None:
    from mao.agents import graphrag_agent

    before = refusal_guard.hits()
    graphrag_agent.refusal_state({"user_query": "q"}, agent="graphrag", mode="graphrag",
                                 classification="serving")
    assert refusal_guard.hits() == before + 1


def test_a_module_outside_the_allowlist_fails_with_a_remedy() -> None:
    message = refusal_guard.verdict("tests/trust/test_some_privacy_probe.py", 2)
    assert message is not None
    assert "REACHABLE_PACKAGE_MODULES" in message
    assert "tests/trust/test_some_privacy_probe.py" in message


def test_no_refusal_or_an_allowlisted_module_passes() -> None:
    assert refusal_guard.verdict("tests/trust/test_some_privacy_probe.py", 0) is None
    assert refusal_guard.verdict("tests/agents/test_d03_v1_refusal.py", 5) is None


def test_no_trust_or_privacy_module_is_allowlisted() -> None:
    """Allowlisting one would silence the guard exactly where it matters."""
    assert not [rel for rel in refusal_guard.D03_REFUSAL_MODULES
                if rel.startswith(("tests/trust/", "tests/p3_privacy/", "tests/safety/", "tests/guardrails/"))]
