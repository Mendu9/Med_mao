"""G7-2 (W7-S1): the sufficiency signals and policy are pure, deterministic and fail toward fallback."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from mao.agents import sufficiency as suf

TAIL = [0.1, 0.1, 0.1, 0.1]


def _ranked(scores, texts, **extra):
    return [SimpleNamespace(score=s, text=t, **extra) for s, t in zip(scores, texts, strict=True)]


def _served(top1, text, **extra):
    """A full served list (SERVED_K results), as every calibration list was."""
    return _ranked([top1, *TAIL], [text, "", "", "", ""], **extra)


def test_signals_are_computed_from_the_served_top5_only() -> None:
    values = suf.signals("donepezil bradycardia risk", [0.9, 0.5, 0.4, 0.3, 0.2, 0.99],
                         ["donepezil slows heart rate", "bradycardia", "x", "y", "z", "ignored risk"])
    assert values["s_top1"] == 0.9
    assert values["s_gap"] == pytest.approx(0.4)
    assert values["s_rel"] == pytest.approx(0.9 / ((0.5 + 0.4 + 0.3 + 0.2) / 4))
    assert values["s_corr"] == 1.0
    assert values["s_cov"] == pytest.approx(2 / 3)  # 'risk' only appears in the 6th, unserved, document


def test_an_undefined_relative_score_fails_toward_fallback() -> None:
    assert suf.signals("q", [0.9], ["q"])["s_rel"] == 0.0


def test_no_policy_no_results_or_a_short_list_is_insufficient() -> None:
    policy = suf.SufficiencyPolicy("p", (suf.Threshold("s_top1", 0.5),), "test")
    assert suf.sufficient_for_package("q", _served(0.9, "q"), policy=policy) is True
    assert suf.sufficient_for_package("q", [], policy=policy) is False
    assert suf.sufficient_for_package("q", _ranked([0.9], ["q"]), policy=policy) is False  # outside calibration


def test_a_policy_is_a_conjunction_of_declared_thresholds() -> None:
    policy = suf.SufficiencyPolicy("p", (suf.Threshold("s_top1", 0.5), suf.Threshold("s_cov", 0.5)), "test")
    assert suf.sufficient_for_package("amyloid plaques", _served(0.8, "amyloid plaques"), policy=policy)
    assert not suf.sufficient_for_package("amyloid plaques", _served(0.8, "unrelated"), policy=policy)
    assert not suf.sufficient_for_package("amyloid plaques", _served(0.4, "amyloid plaques"), policy=policy)


def _uncalibrated(top1, text):
    from mao.rag.reranker import UNCALIBRATED

    return _served(top1, text, scorer=UNCALIBRATED)


BOUND = suf.SufficiencyPolicy("p", (suf.Threshold("s_top1", 0.5),), "test", package_digest="d" * 64, served_k=5)


def test_a_bound_policy_refuses_another_package_or_list_size() -> None:
    served = _served(0.9, "q")
    assert suf.sufficient_for_package("q", served, BOUND, package_digest="d" * 64, served_k=5) is True
    assert suf.sufficient_for_package("q", served, BOUND, package_digest="e" * 64, served_k=5) is False
    assert suf.sufficient_for_package("q", served, BOUND, package_digest=None, served_k=5) is False
    assert suf.sufficient_for_package("q", served, BOUND, package_digest="d" * 64, served_k=10) is False


FROZEN_PACKAGE = "b00a8ef71ab0de664b2aab0c49f6d9e6d0ee3e8fdb7986207d55429f62f5af25"


def test_no_sufficiency_policy_is_promoted() -> None:
    """Owner decision S1-E1: the calibrated threshold is not promoted; the fallback stays fail-safe."""
    assert suf.PROMOTED_POLICY is None


def test_as_shipped_a_list_the_calibrated_policy_would_accept_still_falls_back(monkeypatch) -> None:
    from mao.agents import graphrag_agent

    monkeypatch.setattr(graphrag_agent, "_served_identity", lambda: {"package_digest": FROZEN_PACKAGE, "served_k": 5})
    ranked = _uncalibrated(0.9, "amyloid plaques")  # s_rel 9.0, well above the calibrated 1.9076
    assert suf.W7S1_CALIBRATED_POLICY.sufficient(suf.signals("amyloid plaques", [r.score for r in ranked],
                                                             [r.text for r in ranked]))
    assert graphrag_agent.rag_is_sufficient(ranked, query="amyloid plaques") is False


def test_the_calibrated_policy_is_bound_to_the_frozen_package() -> None:
    assert suf.W7S1_CALIBRATED_POLICY.package_digest == FROZEN_PACKAGE
    assert suf.W7S1_CALIBRATED_POLICY.served_k == 5


@pytest.fixture
def served_identity(monkeypatch):
    from mao.agents import graphrag_agent

    monkeypatch.setattr(graphrag_agent, "_served_identity", lambda: {"package_digest": "d" * 64, "served_k": 5})


def test_the_agent_keeps_falling_back_when_no_policy_is_promoted(monkeypatch, served_identity) -> None:
    from mao.agents.graphrag_agent import rag_is_sufficient

    monkeypatch.setattr(suf, "PROMOTED_POLICY", None)
    assert rag_is_sufficient(_uncalibrated(0.9, "amyloid plaques"), query="amyloid plaques") is False


def test_an_unverifiable_package_is_never_sufficient(monkeypatch) -> None:
    from mao.agents import graphrag_agent

    monkeypatch.setattr(suf, "PROMOTED_POLICY", BOUND)
    monkeypatch.setattr(graphrag_agent, "_served_identity", lambda: {"package_digest": None, "served_k": -1})
    assert graphrag_agent.rag_is_sufficient(_uncalibrated(0.9, "amyloid"), query="amyloid") is False


def test_the_agent_applies_the_promoted_policy_to_a_single_query_list_only(monkeypatch, served_identity) -> None:
    from mao.agents.graphrag_agent import rag_is_sufficient

    monkeypatch.setattr(suf, "PROMOTED_POLICY", BOUND)
    assert rag_is_sufficient(_uncalibrated(0.9, "amyloid plaques"), query="amyloid plaques") is True
    assert rag_is_sufficient(_uncalibrated(0.9, "amyloid plaques")) is False  # merged sub-query lists: not calibrated
    assert rag_is_sufficient(_uncalibrated(0.4, "amyloid"), query="amyloid") is False


def test_the_recorded_calibrated_policy_is_the_one_calibration_selected() -> None:
    calibration = json.loads((Path(__file__).resolve().parents[2] / "reports" / "w7s1" / "sufficiency"
                              / "calibration.json").read_text(encoding="utf-8"))
    assert [{"signal": t.signal, "at_least": t.at_least} for t in suf.W7S1_CALIBRATED_POLICY.thresholds] == \
        calibration["selected"]["thresholds"]


def test_the_calibrated_policy_reproduces_its_recorded_decisions() -> None:
    """The policy function, fed each question's recorded served signals, gives the calibrated decisions."""
    served = json.loads((Path(__file__).resolve().parents[2] / "reports" / "w7s1" / "sufficiency"
                         / "served.json").read_text(encoding="utf-8"))["questions"]
    held = [r for r in served.values() if r["split"] == "held_out"]
    predicted = [suf.W7S1_CALIBRATED_POLICY.sufficient(r["signals"]) for r in held]
    false_sufficient = sum(1 for r, p in zip(held, predicted, strict=True) if p and not r["sufficient"])
    assert false_sufficient == 1 and sum(not p for p in predicted) == 33
