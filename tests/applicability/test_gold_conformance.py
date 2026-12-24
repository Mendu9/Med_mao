"""Conformance to the frozen ev3-applicability@0.2.0 gold (contract s.14; eval 0.2.1 s.3): 100%, exact, per pair.

Every compared field of eval s.3 is checked, by comparing the WHOLE serialized assessment with the gold `expected`
record: the six enumerations, `reason_codes` and `uncertainty` as exact sets (sorted lists in the gold), `labels` as
the ordered L1-L4 tuple, `rule_version`, and `evidence_ref`. Equality of the key sets is the eval s.3 absence check
(no `intervention_directness`, `outcome_directness` or `contradiction_refs`).

The winning rank is not an output field (contract s.3 lists the output exactly), so the engine exposes it beside the
assessment through `assess_ranked`, and it is compared with the gold's `winning_rank` on every pair: overall rank
1-7 and patient rank P1-P6, with '+cap' when the incomplete-case cap applies at the rating rank.
"""
from __future__ import annotations

from collections import Counter

import pytest

from tests.applicability import harness as H

REMOVED_FIELDS = ("intervention_directness", "outcome_directness", "contradiction_refs")
CNA = "RC_CONTRADICTION_NOT_ASSESSED"


def _ranked(record):
    from mao.applicability.engine import assess_ranked

    raw_case, raw_profile, raw_intent, ref = H.inputs_of(record)
    return assess_ranked(
        H.build_case(raw_case), H.build_profile(raw_profile), H.build_intent(raw_intent), evidence_ref=ref
    )


@pytest.mark.parametrize("pair", H.counted_pairs(), ids=lambda p: p["id"])
def test_counted_pair_matches_the_gold_exactly(pair) -> None:
    assessment, rank = _ranked(pair)
    assert assessment.as_dict() == pair["expected"]
    assert {k: v for k, v in rank.items() if k in pair["winning_rank"]} == pair["winning_rank"]


@pytest.mark.parametrize("pair", H.adversarial_pairs(), ids=lambda p: p["id"])
def test_adversarial_pair_matches_the_gold_exactly(pair) -> None:
    assessment, rank = _ranked(pair)
    assert assessment.as_dict() == pair["expected"]
    assert {k: v for k, v in rank.items() if k in pair["winning_rank"]} == pair["winning_rank"]


def test_every_stratum_passes_at_100_percent() -> None:
    """The per-stratum tally the eval floor is stated over (eval s.1: 100%, no tolerance)."""
    passed: Counter[str] = Counter()
    total: Counter[str] = Counter()
    for pair in H.all_pairs():
        stratum = pair["stratum"]
        total[stratum] += 1
        assessment, rank = _ranked(pair)
        same_rank = {k: v for k, v in rank.items() if k in pair["winning_rank"]} == pair["winning_rank"]
        passed[stratum] += int(assessment.as_dict() == pair["expected"] and same_rank)
    failing = {s: f"{passed[s]}/{total[s]}" for s in total if passed[s] != total[s]}
    assert failing == {}
    assert sum(total.values()) == 427


def test_no_removed_field_is_ever_emitted() -> None:
    for pair in H.all_pairs():
        produced = _ranked(pair)[0].as_dict()
        assert not set(REMOVED_FIELDS) & set(produced)
        assert set(produced) == set(pair["expected"])


def test_non_vacuous_coding_holds_on_every_pair() -> None:
    """Contract s.11: every assessment not rated `high` carries a code other than CNA."""
    for pair in H.all_pairs():
        produced = _ranked(pair)[0].as_dict()
        assert CNA in produced["reason_codes"]
        if produced["overall_applicability"] != "high":
            assert set(produced["reason_codes"]) - {CNA}, pair["id"]


def test_the_assessment_is_deterministic() -> None:
    for pair in H.all_pairs()[::17]:
        assert _ranked(pair) == _ranked(pair)
