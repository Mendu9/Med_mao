"""Usage bounds and ceilings (protocol 1.2.8: Usage capture, Cap; test (a))."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.w8_repro.accounting import (
    CEILINGS,
    Accountant,
    Caps,
    NoDefensibleBound,
    UnknownAttempt,
    cpu_hours_for_interrupted,
    request_caps,
)
from scripts.w8_repro.failures import CeilingRefused

REPO = Path(__file__).resolve().parents[2]
MODEL = "openai/gpt-oss-20b"


def _acct(**kw: object) -> Accountant:
    a = Accountant(**kw)  # type: ignore[arg-type]
    a.prices[MODEL] = (0.10, 0.50)
    a.caps[("EXTRACT", MODEL)] = Caps(1792, 3328)
    a.historical_input[(MODEL, "EXTRACT", "i1")] = 400.0
    return a


def test_request_caps_match_the_committed_gate0_facts() -> None:
    facts = json.loads((REPO / "reports" / "groupd" / "W8_REPRO_GATE0_FACTS.json").read_text(encoding="utf-8"))
    for cell in facts["hosted_cells"]:
        caps = request_caps(cell["role"], cell["model"])
        assert (caps.first_call, caps.truncation_retry) == (cell["first_call_request_max_tokens"],
                                                            cell["truncation_retry_request_max_tokens"])


def test_output_is_the_captured_request_cap_else_the_truncation_retry_ceiling() -> None:
    a = _acct()
    assert a.output_bound(MODEL, "EXTRACT", 1792) == 1792
    assert a.output_bound(MODEL, "EXTRACT", 3328) == 3328
    assert a.output_bound(MODEL, "EXTRACT", None) == 3328


def test_unknown_usage_is_never_zero_and_is_rebounded_when_drift_rises() -> None:
    a = _acct()
    a.record_unknown(UnknownAttempt(MODEL, "EXTRACT", "i1", None))
    tokens_before, _ = a.bounded_unknown()
    assert tokens_before == pytest.approx(400 * 1.10 + 3328)
    a.historical_input[(MODEL, "EXTRACT", "i2")] = 100.0
    a.record_success(MODEL, "EXTRACT", "i2", prompt_tokens=150, completion_tokens=10)  # drift 1.5
    tokens_after, _ = a.bounded_unknown()
    assert a.drift_factor(MODEL) == pytest.approx(1.5)
    assert tokens_after == pytest.approx(400 * 1.5 + 3328)                             # re-charged
    assert a.totals()["observed_tokens"] == 160


def test_no_input_evidence_means_no_defensible_bound() -> None:
    a = _acct()
    with pytest.raises(NoDefensibleBound):
        a.record_unknown(UnknownAttempt(MODEL, "EXTRACT", "unknown-item", 1792))


def test_unverified_bound_is_reported_until_a_fresh_success() -> None:
    a = _acct()
    a.record_unknown(UnknownAttempt(MODEL, "EXTRACT", "i1", 1792))
    assert a.unverified_models() == [MODEL]
    a.record_success(MODEL, "EXTRACT", "i1", 380, 20)
    assert a.unverified_models() == []


def test_forward_looking_check_refuses_an_attempt_that_would_exceed() -> None:
    a = _acct(ceilings={"hosted_tokens": 2500.0, "usd": 1.0, "local_cpu_wall_hours": 1.0})
    a.check_before_attempt(MODEL, "EXTRACT", "i1", 1792)          # 440 + 1792 = 2232 <= 2500
    a.observed_tokens = 300
    with pytest.raises(CeilingRefused):
        a.check_before_attempt(MODEL, "EXTRACT", "i1", 1792)      # 300 + 2232 > 2500


def test_declared_ceilings_are_unchanged() -> None:
    assert CEILINGS == {"local_cpu_wall_hours": 15.42, "hosted_tokens": 1_484_398, "usd": 0.3462}


def test_interrupted_cpu_time_is_bounded_by_the_last_heartbeat() -> None:
    assert cpu_hours_for_interrupted(1000.0, 1000.0 + 8 * 3600, [1100.0, 1160.0]) == pytest.approx(220 / 3600)
    assert cpu_hours_for_interrupted(1000.0, 1000.0 + 3600, [900.0]) == pytest.approx(1.0)  # pre-START ignored
    assert cpu_hours_for_interrupted(1000.0, 1000.0 + 3600, []) == pytest.approx(1.0)
