"""P2-6: the versioned tokenizer registry the BM25 leg and its benchmark share.

A tokenizer changes what BM25 can match, so it is part of the index's identity:
it is named, versioned, pinned in the sparse manifest, and an id the registry does
not know is refused rather than mapped to something close. These tests pin the
exact rule of each registered tokenizer with examples, so a later edit that
changes an output has to change a test — and therefore a version — too.
"""
from __future__ import annotations

import hashlib
import random

import pytest

from mao.rag.retrieval import tokenize as tk
from mao.rag.retrieval.tokenize import (
    BIOMEDICAL_STOP_TOKENIZER_ID,
    BIOMEDICAL_TOKENIZER_ID,
    INCUMBENT_TOKENIZER_ID,
    STOPWORDS,
    STOPWORDS_DIGEST,
    TOKENIZER_IDS,
    MalformedTokenizerIdError,
    TokenizerError,
    UnknownTokenizerError,
    get_tokenizer,
)


class TestTheRegistry:
    def test_it_holds_exactly_the_declared_tokenizers(self) -> None:
        assert TOKENIZER_IDS == (
            "lowercase-whitespace@1.0.0",
            "biomedical@1.0.0",
            "biomedical-stop@1.0.0",
        )

    def test_the_incumbent_is_the_shipped_default(self) -> None:
        """The shipped sparse manifest names this id; the registry must hold it."""
        from mao.artifacts.index_manifest import shipped_index_manifest

        assert INCUMBENT_TOKENIZER_ID == "lowercase-whitespace@1.0.0"
        declared = shipped_index_manifest("sparse").build_parameters["tokenizer_id"]
        assert declared == INCUMBENT_TOKENIZER_ID

    @pytest.mark.parametrize("tokenizer_id", TOKENIZER_IDS)
    def test_every_id_resolves_to_a_tokenizer_carrying_that_id(self, tokenizer_id: str) -> None:
        tokenizer = get_tokenizer(tokenizer_id)
        assert tokenizer.tokenizer_id == tokenizer_id
        assert callable(tokenizer)
        assert tokenizer.rule  # the rule is declared, not only implemented

    @pytest.mark.parametrize(
        "tokenizer_id",
        ["biomedical@2.0.0", "lowercase-whitespace@1.0.1", "porter-stem@1.0.0", "wordpiece@1.0.0"],
    )
    def test_a_well_formed_but_unknown_id_is_refused(self, tokenizer_id: str) -> None:
        """A near-miss version is the dangerous case: it must not resolve to the
        nearest registered tokenizer."""
        with pytest.raises(UnknownTokenizerError):
            get_tokenizer(tokenizer_id)

    @pytest.mark.parametrize(
        "tokenizer_id",
        ["", "biomedical", "biomedical@1.0", "Biomedical@1.0.0", "biomedical@v1.0.0",
         " biomedical@1.0.0", "biomedical@1.0.0 ", "bio medical@1.0.0", None, 7, b"biomedical@1.0.0"],
    )
    def test_a_malformed_id_is_refused(self, tokenizer_id: object) -> None:
        with pytest.raises(MalformedTokenizerIdError):
            get_tokenizer(tokenizer_id)  # type: ignore[arg-type]

    def test_refusals_are_one_typed_family(self) -> None:
        assert issubclass(UnknownTokenizerError, TokenizerError)
        assert issubclass(MalformedTokenizerIdError, TokenizerError)
        assert issubclass(TokenizerError, ValueError)


#: A varied alphabet: ASCII, Latin-1, Greek, CJK, combining marks, every kind of
#: whitespace str.split() knows about, and punctuation.
_ALPHABET = (
    "abcXYZ019 -._/,;:()[]'\"\t\n\r\x0b\x0c\x1c\x1d\x1e\x1f\x85\xa0"
    "     　"
    "ÄÖÜßéÉİıΣσςΑβγΏﬁ²中文​‐"
)


class TestTheIncumbentIsExactlyLowerSplit:
    """`lowercase-whitespace@1.0.0` must be byte-for-byte what the leg did before."""

    def test_on_seeded_random_strings(self) -> None:
        tokenizer = get_tokenizer(INCUMBENT_TOKENIZER_ID)
        rng = random.Random(20260923)
        for _ in range(3000):
            text = "".join(rng.choice(_ALPHABET) for _ in range(rng.randint(0, 40)))
            assert tokenizer(text) == text.lower().split(), repr(text)

    @pytest.mark.parametrize(
        "text",
        ["", "   ", "APOE4 carriers", "İstanbul ΣΟΦΙΑ", "a b　c", "IL-6, TNF-α.", "ß ﬁ"],
    )
    def test_on_pinned_strings(self, text: str) -> None:
        assert get_tokenizer(INCUMBENT_TOKENIZER_ID)(text) == text.lower().split()

    def test_it_returns_a_new_list(self) -> None:
        tokenizer = get_tokenizer(INCUMBENT_TOKENIZER_ID)
        assert isinstance(tokenizer("a b"), list)


class TestTheBiomedicalRule:
    """The rule, pinned by example. See ``tokenize.BIOMEDICAL_RULE``."""

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("APOE4", ["apoe4"]),
            ("IL-6", ["il-6"]),
            ("Aβ42", ["aβ42"]),
            ("COVID-19", ["covid-19"]),
            ("t-PA", ["t-pa"]),
            ("TNF-α", ["tnf-α"]),
            ("(IL-6),", ["il-6"]),
            ("levels of IL-6.", ["levels", "of", "il-6"]),
            ("p<0.05", ["p", "0.05"]),
            ("3.5 mg/kg", ["3.5", "mg/kg"]),
            ("and/or", ["and/or"]),
            ("e.g.", ["e.g"]),
            ("-IL-6-", ["il-6"]),
            ("a--b", ["a", "b"]),
            ("a..b", ["a", "b"]),
            ("under_score", ["under", "score"]),
            ("Alzheimer's", ["alzheimer", "s"]),
            ("10–20", ["10", "20"]),          # en dash separates a range
            ("IL‐6", ["il-6"]),          # U+2010 HYPHEN is a hyphen
            ("IL‑6", ["il-6"]),          # U+2011 NON-BREAKING HYPHEN too
            ("ﬁbrosis", ["fibrosis"]),        # NFKC ligature
            ("CD4²", ["cd42"]),               # NFKC superscript
            ("ＩＬ－６", ["il-6"]),              # NFKC full-width
            ("Straße", ["strasse"]),          # casefold, not lower
            ("ΣΟΦΙΑ", ["σοφια"]),
            ("", []),
            ("  ,;:  ", []),
            ("1984", ["1984"]),
        ],
    )
    def test_pinned_examples(self, text: str, expected: list[str]) -> None:
        assert get_tokenizer(BIOMEDICAL_TOKENIZER_ID)(text) == expected

    def test_it_keeps_stopwords(self) -> None:
        assert get_tokenizer(BIOMEDICAL_TOKENIZER_ID)("the role of IL-6") == [
            "the", "role", "of", "il-6",
        ]

    def test_it_never_emits_an_empty_or_edge_punctuated_token(self) -> None:
        tokenizer = get_tokenizer(BIOMEDICAL_TOKENIZER_ID)
        rng = random.Random(7)
        for _ in range(2000):
            text = "".join(rng.choice(_ALPHABET) for _ in range(rng.randint(0, 40)))
            for token in tokenizer(text):
                assert token
                assert token[0] not in "-./" and token[-1] not in "-./", (text, token)
                assert token == token.casefold()

    def test_it_is_idempotent_over_its_own_output(self) -> None:
        tokenizer = get_tokenizer(BIOMEDICAL_TOKENIZER_ID)
        text = "Serum IL-6 and TNF-α in COVID-19 (n=3.5/kg); Aβ42 vs t-PA."
        tokens = tokenizer(text)
        assert tokenizer(" ".join(tokens)) == tokens


class TestTheStopwordVariant:
    def test_it_is_biomedical_minus_the_declared_stopwords(self) -> None:
        text = "The role of IL-6 in the brain is not known, and it is not clear."
        base = get_tokenizer(BIOMEDICAL_TOKENIZER_ID)(text)
        stopped = get_tokenizer(BIOMEDICAL_STOP_TOKENIZER_ID)(text)
        assert stopped == [token for token in base if token not in STOPWORDS]
        assert stopped == ["role", "il-6", "brain", "not", "known", "not", "clear"]

    def test_negations_are_not_stopwords(self) -> None:
        """Medicine turns on negation; dropping 'no' and 'not' loses meaning."""
        assert "no" not in STOPWORDS
        assert "not" not in STOPWORDS

    def test_the_list_is_small_lowercase_and_frozen(self) -> None:
        assert isinstance(STOPWORDS, frozenset)
        assert 0 < len(STOPWORDS) <= 40
        assert all(word == word.casefold() and word.isalpha() for word in STOPWORDS)

    def test_the_list_is_pinned_by_its_digest(self) -> None:
        """Editing the list changes the tokenizer; this makes it a versioned change."""
        recomputed = hashlib.sha256("\n".join(sorted(STOPWORDS)).encode("utf-8")).hexdigest()
        assert recomputed == STOPWORDS_DIGEST
        assert STOPWORDS_DIGEST == "031f9a0136889d8fa3cabb97e1231cb26541d998a3e5c8987f4ffefcca5d0256"

    def test_the_digest_is_stated_in_the_rule(self) -> None:
        assert STOPWORDS_DIGEST in get_tokenizer(BIOMEDICAL_STOP_TOKENIZER_ID).rule


def test_the_module_is_stdlib_only() -> None:
    """No new dependency (W4 non-goal): the module imports nothing outside the stdlib."""
    import ast
    import sys
    from pathlib import Path

    tree = ast.parse(Path(tk.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            imported.add(node.module.split(".")[0])
    assert imported <= set(sys.stdlib_module_names), imported - set(sys.stdlib_module_names)
