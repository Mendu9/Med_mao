"""
mao/rag/retrieval/tokenize.py
-----------------------------
Versioned tokenizers for the BM25 leg (P2-6).

A tokenizer decides which strings BM25 can match, so it is part of a sparse
index's identity exactly as ``k1`` and ``b`` are: the shipped sparse manifest
names one in ``build_parameters.tokenizer_id``, and an index built with one
tokenizer and queried with another silently answers a different question. So a
tokenizer here is a **named, versioned rule**, looked up by the id a manifest
declares, and an id this registry does not hold is refused with a typed error —
never mapped to the nearest one. Changing what a registered tokenizer emits for
any input is a new version, not an edit.

Ids have the form ``name@MAJOR.MINOR.PATCH`` (lowercase name).

Registered:

``lowercase-whitespace@1.0.0`` (the incumbent; production default)
    Exactly ``text.lower().split()`` — what the leg did before this module
    existed. Punctuation stays attached (``"(IL-6),"`` is one token).

``biomedical@1.0.0``
    See :data:`BIOMEDICAL_RULE`. NFKC, casefold, then runs of letters/digits with
    single internal ``-``, ``.`` or ``/`` kept, so ``IL-6``, ``COVID-19``,
    ``Aβ42``, ``t-PA`` and ``3.5`` survive as single tokens while edge punctuation
    is stripped.

``biomedical-stop@1.0.0``
    ``biomedical@1.0.0`` minus :data:`STOPWORDS`, a small declared English list
    pinned by :data:`STOPWORDS_DIGEST`.

Standard library only: W4 admits no new dependency, which is also why there is
no stemming tokenizer here (no stemmer ships with the stdlib).
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType


class TokenizerError(ValueError):
    """A tokenizer id cannot be honoured."""


class MalformedTokenizerIdError(TokenizerError):
    """The value is not a ``name@MAJOR.MINOR.PATCH`` tokenizer id at all."""


class UnknownTokenizerError(TokenizerError):
    """A well-formed id this registry does not hold. Never substituted."""


_TOKENIZER_ID_RE = re.compile(r"\A[a-z0-9][a-z0-9_.-]*@[0-9]+\.[0-9]+\.[0-9]+\Z")

INCUMBENT_TOKENIZER_ID = "lowercase-whitespace@1.0.0"
BIOMEDICAL_TOKENIZER_ID = "biomedical@1.0.0"
BIOMEDICAL_STOP_TOKENIZER_ID = "biomedical-stop@1.0.0"


@dataclass(frozen=True)
class Tokenizer:
    """One registered tokenizer: its id, its rule in words, and the function."""

    tokenizer_id: str
    rule: str
    function: Callable[[str], list[str]]

    def __call__(self, text: str) -> list[str]:
        return self.function(text)


# ---------------------------------------------------------------------------
# lowercase-whitespace@1.0.0
# ---------------------------------------------------------------------------


def _lowercase_whitespace(text: str) -> list[str]:
    return text.lower().split()


# ---------------------------------------------------------------------------
# biomedical@1.0.0
# ---------------------------------------------------------------------------

#: U+2010 HYPHEN and U+2011 NON-BREAKING HYPHEN are hyphens in PMC text and NFKC
#: does not fold them to ASCII (it maps U+2011 to U+2010), so they are mapped to
#: ``-`` explicitly. Dashes (U+2012..U+2015) are NOT: ``10–20`` is a range, and a
#: range is two numbers.
_HYPHEN_EQUIVALENTS = str.maketrans({"‐": "-", "‑": "-"})

#: ``[^\W_]`` is a Unicode letter or digit (``\w`` minus the underscore), so Greek
#: letters are word characters. A token is one or more such runs joined by a
#: SINGLE ``-``, ``.`` or ``/``; anything else — including a doubled connector,
#: an apostrophe, an underscore and a connector at either edge — separates.
_BIOMEDICAL_TOKEN_RE = re.compile(r"[^\W_]+(?:[-./][^\W_]+)*")

BIOMEDICAL_RULE = (
    "1. map U+2010/U+2011 to '-'; 2. unicodedata.normalize('NFKC'); 3. str.casefold(); "
    "4. tokens = re.findall(r'[^\\W_]+(?:[-./][^\\W_]+)*') — runs of Unicode letters/digits "
    "(Greek included, underscore excluded) joined by a single internal '-', '.' or '/'. "
    "Edge punctuation is stripped, numbers are kept, all other characters separate."
)


def _biomedical(text: str) -> list[str]:
    folded = unicodedata.normalize("NFKC", text.translate(_HYPHEN_EQUIVALENTS)).casefold()
    return _BIOMEDICAL_TOKEN_RE.findall(folded)


# ---------------------------------------------------------------------------
# biomedical-stop@1.0.0
# ---------------------------------------------------------------------------

#: Lucene's classic English stop set (``EnglishAnalyzer.ENGLISH_STOP_WORDS_SET``)
#: minus ``no`` and ``not``: negation carries meaning in clinical text ("no
#: evidence of", "not associated with"), so dropping it would conflate a finding
#: with its absence. Small and declared on purpose; pinned by its digest.
STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in",
    "into", "is", "it", "of", "on", "or", "such", "that", "the", "their", "then",
    "there", "these", "they", "this", "to", "was", "will", "with",
})

#: ``sha256("\n".join(sorted(STOPWORDS)))``. A test recomputes it and pins it, so
#: editing the list without bumping the tokenizer version fails.
STOPWORDS_DIGEST = hashlib.sha256("\n".join(sorted(STOPWORDS)).encode("utf-8")).hexdigest()

BIOMEDICAL_STOP_RULE = (
    f"{BIOMEDICAL_TOKENIZER_ID}, then drop every token in the declared stopword list "
    f"({len(STOPWORDS)} words: Lucene's English stop set minus 'no' and 'not'; "
    f"sha256 {STOPWORDS_DIGEST})."
)


def _biomedical_stop(text: str) -> list[str]:
    return [token for token in _biomedical(text) if token not in STOPWORDS]


# ---------------------------------------------------------------------------
# the registry
# ---------------------------------------------------------------------------

_REGISTRY: Mapping[str, Tokenizer] = MappingProxyType({
    INCUMBENT_TOKENIZER_ID: Tokenizer(
        INCUMBENT_TOKENIZER_ID,
        "text.lower().split() — lowercase, split on str.split() whitespace; punctuation kept.",
        _lowercase_whitespace,
    ),
    BIOMEDICAL_TOKENIZER_ID: Tokenizer(BIOMEDICAL_TOKENIZER_ID, BIOMEDICAL_RULE, _biomedical),
    BIOMEDICAL_STOP_TOKENIZER_ID: Tokenizer(
        BIOMEDICAL_STOP_TOKENIZER_ID, BIOMEDICAL_STOP_RULE, _biomedical_stop
    ),
})

#: Every registered id, incumbent first, in declaration order.
TOKENIZER_IDS: tuple[str, ...] = tuple(_REGISTRY)


def get_tokenizer(tokenizer_id: str) -> Tokenizer:
    """The tokenizer registered under *tokenizer_id*, or a typed refusal.

    :class:`MalformedTokenizerIdError` for a value that is not an id at all;
    :class:`UnknownTokenizerError` for a well-formed id that is not registered.
    Neither falls back to another tokenizer.
    """
    if not isinstance(tokenizer_id, str) or not _TOKENIZER_ID_RE.match(tokenizer_id):
        raise MalformedTokenizerIdError(
            f"tokenizer id {tokenizer_id!r} is not of the form name@MAJOR.MINOR.PATCH"
        )
    try:
        return _REGISTRY[tokenizer_id]
    except KeyError:
        raise UnknownTokenizerError(
            f"tokenizer {tokenizer_id!r} is not registered; known: {list(TOKENIZER_IDS)}. "
            "An index is never built or queried with a substitute tokenizer."
        ) from None


__all__ = [
    "BIOMEDICAL_RULE",
    "BIOMEDICAL_STOP_RULE",
    "BIOMEDICAL_STOP_TOKENIZER_ID",
    "BIOMEDICAL_TOKENIZER_ID",
    "INCUMBENT_TOKENIZER_ID",
    "STOPWORDS",
    "STOPWORDS_DIGEST",
    "TOKENIZER_IDS",
    "MalformedTokenizerIdError",
    "Tokenizer",
    "TokenizerError",
    "UnknownTokenizerError",
    "get_tokenizer",
]
