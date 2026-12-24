"""W3.5 — the x1.15 "appeared in both legs" boost, extracted out of `retrieve()`.

This is the ONE piece of logic the decomposition moved out of a function body
rather than moving a whole function, so it is the one place where a behaviour
change could hide. These tests pin the four properties the extraction had to
preserve: the key derivation, the 0.5 default, the 1.15 factor, and that the
caller's list is mutated in place.

Nothing here is new behaviour. In particular the logged count is the size of the
INTERSECTION, not the number of chunks actually boosted — those differ whenever
`merged` does not contain every shared id. That is how the inline version
behaved and it is deliberately preserved; it is not this task's to fix.
"""
from __future__ import annotations

from mao.rag.retrieval.fusion import _apply_both_legs_boost


def test_a_chunk_returned_by_both_legs_is_boosted() -> None:
    vector = [{"chunk_id": "a", "score": 0.9}, {"chunk_id": "b", "score": 0.8}]
    bm25 = [{"chunk_id": "a", "score": 12.0}]
    merged = [{"chunk_id": "a", "score": 0.4}, {"chunk_id": "b", "score": 0.4}]

    _apply_both_legs_boost(merged, vector, bm25)

    assert merged[0]["score"] == 0.4 * 1.15
    assert merged[1]["score"] == 0.4, "a chunk only one leg returned must be untouched"


def test_the_key_falls_back_to_the_first_fifty_characters_of_text() -> None:
    """No chunk_id anywhere: identity is `text[:50]`, so chunks sharing a 50-char
    prefix are treated as the same document — by design, and load-bearing."""
    long_text = "x" * 60 + "TAIL"
    vector = [{"text": long_text}]
    bm25 = [{"text": "x" * 50 + "DIFFERENT-TAIL"}]
    merged = [{"text": long_text, "score": 0.2}]

    _apply_both_legs_boost(merged, vector, bm25)

    assert merged[0]["score"] == 0.2 * 1.15


def test_a_chunk_with_no_score_defaults_to_half() -> None:
    vector = [{"chunk_id": "a"}]
    bm25 = [{"chunk_id": "a"}]
    merged = [{"chunk_id": "a"}]

    _apply_both_legs_boost(merged, vector, bm25)

    assert merged[0]["score"] == 0.5 * 1.15


def test_it_mutates_in_place_and_returns_the_same_list() -> None:
    merged = [{"chunk_id": "a", "score": 1.0}]
    returned = _apply_both_legs_boost(merged, [{"chunk_id": "a"}], [{"chunk_id": "a"}])

    assert returned is merged, "callers rely on in-place mutation; do not copy"
    assert merged[0]["score"] == 1.15


def test_an_empty_sparse_leg_boosts_nothing() -> None:
    merged = [{"chunk_id": "a", "score": 0.7}]
    _apply_both_legs_boost(merged, [{"chunk_id": "a"}], [])
    assert merged[0]["score"] == 0.7


def test_the_boost_is_applied_at_most_once_per_call() -> None:
    """The inline version iterated `merged` exactly once. A chunk listed twice in
    a leg must not compound the factor."""
    merged = [{"chunk_id": "a", "score": 1.0}]
    _apply_both_legs_boost(
        merged,
        [{"chunk_id": "a"}, {"chunk_id": "a"}],
        [{"chunk_id": "a"}, {"chunk_id": "a"}],
    )
    assert merged[0]["score"] == 1.15
