"""Unit tests for pure retriever helper functions.

Imported from the `mao.rag.retriever` FACADE on purpose, not from
`mao.rag.retrieval.fusion` where `_apply_domain_boost` now lives. The
indirection is the property under test as much as the arithmetic is: W3.5 moved
the helper and the facade is what keeps every existing caller working.
"""
from __future__ import annotations

import pytest

from mao.domains import ABSENT, ALZHEIMERS, RETIRED_TAGS, STROKE, UNSCOPED
from mao.rag.retriever import _apply_domain_boost


def test_domain_boost_raises_matching_domain_score():
    """Chunks whose stored domain matches the query domain get a score boost."""
    chunks = [
        {"chunk_id": "a", "domain": STROKE, "score": 0.50},
        {"chunk_id": "b", "domain": ALZHEIMERS, "score": 0.50},
    ]
    boosted = _apply_domain_boost(chunks, domain=STROKE, factor=1.2)
    by_id = {c["chunk_id"]: c for c in boosted}
    assert by_id["a"]["score"] == 0.60   # 0.50 * 1.2 — matching domain
    assert by_id["b"]["score"] == 0.50   # unchanged — different domain


def test_domain_boost_never_excludes_chunks():
    """No chunk is dropped, even one whose domain is missing or is a tag older
    than the vocabulary — a hard filter would drop it instead of demoting it,
    and recall matters more here than precision."""
    # The retired tag is DERIVED from the declaration rather than spelled. It
    # is here on purpose — a chunk written before the vocabulary was unified —
    # and deriving it means this test follows the declaration if the retired
    # set ever changes, instead of becoming a chunk tagged with a string that
    # no longer means anything.
    retired = sorted(RETIRED_TAGS)[0]
    chunks = [
        {"chunk_id": "a", "domain": retired, "score": 0.50},
        {"chunk_id": "b", "score": 0.50},  # no domain field at all
        {"chunk_id": "c", "domain": STROKE, "score": 0.50},
    ]
    boosted = _apply_domain_boost(chunks, domain=STROKE, factor=1.2)
    assert len(boosted) == 3, "domain boost must not remove any chunk"
    assert {c["chunk_id"] for c in boosted} == {"a", "b", "c"}


@pytest.mark.parametrize("label", [UNSCOPED, ABSENT])
def test_domain_boost_is_a_noop_for_a_label_that_scopes_nothing(label: str):
    """R5: a label that scopes nothing must not alter scores (or wipe results).

    The guard used to read `domain == "general"`, a literal that was the only
    statement anywhere that some labels are inert. It now asks
    `mao.domains.scopes_retrieval`, so which labels scope is a property of the
    declaration rather than of this one comparison.

    One of the chunks is tagged with the non-scoping label ITSELF, and that is
    what makes this a test of the guard rather than of a coincidence: without
    the guard, `unscoped` matches `unscoped` by exact equality and gets boosted,
    and a version of this test using only ordinary chunks passes either way.
    """
    chunks = [
        {"chunk_id": "a", "domain": ALZHEIMERS, "score": 0.50},
        {"chunk_id": "b", "domain": label, "score": 0.50},
    ]
    boosted = _apply_domain_boost(chunks, domain=label, factor=1.2)
    assert all(c["score"] == 0.50 for c in boosted)
    assert len(boosted) == 2
