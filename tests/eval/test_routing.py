"""Routing: a clinical query reaches a clinical domain, and nothing else does.

R5 — the expected labels are derived from `mao.domains`, not spelled. This file
used to compare against the literals `("alzheimer", "stroke")`, which is the
same hand-written enumeration that made the domain boost inert: the golden
fixture, the classifier and the corpus each carried their own copy and only one
of them was checked against the data.
"""
import pytest
from tests.eval.conftest import load_golden

from mao.domains import ALZHEIMERS, STROKE, UNSCOPED, is_domain

#: The two domains a clinical query must land in. Named here, derived there.
CLINICAL_DOMAINS = frozenset({ALZHEIMERS, STROKE})

ROUTING_ENTRIES = [e for e in load_golden() if e.get("expected_agent") and e.get("query")][:10]


@pytest.mark.parametrize("entry", ROUTING_ENTRIES, ids=[e["id"] for e in ROUTING_ENTRIES])
def test_routing_correct(entry, mock_retrieve, mock_llm):
    """Domain classifier routes clinical queries to a clinical domain."""
    from mao.agents.domain_classifier import classify_domain
    domain = classify_domain(entry["query"])
    assert is_domain(domain) or domain == UNSCOPED, (
        f"{entry['id']} classified as {domain!r}, which is neither a declared "
        "domain nor the declared 'could not tell' sentinel"
    )
    if entry["domain"] in CLINICAL_DOMAINS:
        assert domain in CLINICAL_DOMAINS, (
            f"Expected a clinical domain for {entry['id']}, got {domain!r}"
        )
    else:
        assert domain not in CLINICAL_DOMAINS, (
            f"Expected a non-clinical domain for {entry['id']}, got {domain!r}"
        )


def test_the_fixture_speaks_the_declared_vocabulary() -> None:
    """Non-vacuity. If the fixture carried a spelling the classifier can never
    return, every branch above would test the wrong half and still pass."""
    labelled = [e for e in load_golden() if e.get("domain")]
    assert labelled, "no golden entry carries a domain — this file measures nothing"
    undeclared = sorted({e["domain"] for e in labelled if not is_domain(e["domain"])})
    assert undeclared == [], (
        f"golden fixture carries {undeclared}, which mao/domains.py does not declare"
    )
