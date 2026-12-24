"""F0 normalisation and the NAME grammar of MAO-P3-APPLICABILITY@0.2.0 (contract s.4).

    N(x) = " ".join(NFC(casefold(NFC(x))).split())

There is no stemming, punctuation removal, synonym expansion, substring test or prefix test. Each step is
load-bearing and pinned by tests/applicability/test_f0_grammar.py:

  * `casefold`, not `lower`: `ß`, final `ς` and the `ﬁ` ligature fold only under casefold;
  * the inner NFC: a non-canonically ordered sequence composes differently if casefold runs first;
  * the outer NFC: casefold can decompose (U+01F0 -> U+006A U+030C), and only NFC recomposes it;
  * `str.split()` with no argument: tab, NBSP, em space, ideographic space and NEL all separate words.

NAME := WORD ( " " WORD )*, WORD := letter ( letter | digit | "_" | "-" | "'" )*, applied to N(x). A letter is a
character of Unicode general category L*; a digit is ASCII 0-9 only (U+0661 satisfies `str.isdigit()` and is not
one). Reserved, dose and frequency words are refused as whole WORDs; there is no substring test.
"""
from __future__ import annotations

import unicodedata
from collections.abc import Iterable
from itertools import pairwise

#: Separator words: a value containing one is a list or a narrative, not a NAME.
RESERVED_WORDS = frozenset({"and", "with", "plus", "or"})

#: Dose and frequency words: a value containing one is a dose, not a NAME (known limitation: `penicillin g`).
DOSE_WORDS = frozenset({
    "mg", "mcg", "microgram", "g", "ml", "unit", "units", "iu",
    "od", "bd", "tds", "qds", "prn", "nocte", "mane", "daily", "weekly",
})

#: Phrases a NAME may not contain, as consecutive WORDs.
FORBIDDEN_PHRASES = (("once", "daily"), ("twice", "daily"))

_ASCII_DIGITS = frozenset("0123456789")
_WORD_PUNCTUATION = frozenset("_-'")


def N(value: str) -> str:
    """F0: NFC, casefold, NFC; then whitespace split as `str.split()` does, rejoined with single spaces."""
    folded = unicodedata.normalize("NFC", unicodedata.normalize("NFC", value).casefold())
    return " ".join(folded.split())


def normalised_set(values: Iterable[str]) -> frozenset[str]:
    """`{N(x)}` over the non-empty elements (an element that is empty after F0 is not an element)."""
    return frozenset(item for item in (N(value) for value in values) if item)


def _is_letter(character: str) -> bool:
    return unicodedata.category(character).startswith("L")


def _is_word(word: str) -> bool:
    if not word or not _is_letter(word[0]):
        return False
    return all(_is_letter(c) or c in _ASCII_DIGITS or c in _WORD_PUNCTUATION for c in word[1:])


def words_of(name: str) -> tuple[str, ...]:
    """The WORDs of an already-normalised value."""
    return tuple(name.split(" "))


def is_name(value: str) -> bool:
    """Whether an ALREADY-NORMALISED value is a single NAME (contract s.4)."""
    if not value:
        return False
    words = words_of(value)
    if not all(_is_word(word) for word in words):
        return False
    if any(word in RESERVED_WORDS or word in DOSE_WORDS for word in words):
        return False
    pairs = tuple(pairwise(words))
    return not any(phrase in pairs for phrase in FORBIDDEN_PHRASES)


__all__ = ["DOSE_WORDS", "FORBIDDEN_PHRASES", "N", "RESERVED_WORDS", "is_name", "normalised_set", "words_of"]
