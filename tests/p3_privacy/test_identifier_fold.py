r"""The shared identifier fold (`mao.trust.identifier_text.fold_identifier_text`) and the EM-1 constants.

Owner ruling 2026-12-07, binding addition 2, and `plans/MAO_P3_SLICE_ARCHITECTURE.v0.1.0.md` s.1.3b: ONE
normalisation function is defined once and used by every identifier comparison that must be case-, accent- and
invisible-insensitive. P05 creates it for SR-06; the Phase-3 slice (S2) imports it and never writes a second fold.

The six steps, in order, are the specification:

    1. NFKD;
    2. drop every character of general category Mn or Me;
    3. drop every Cf character and every other character the gateway's `_ignorable` accepts;
    4. casefold;
    5. drop Mn/Me once more (casefold can emit one: U+0130 -> "i" + U+0307);
    6. collapse whitespace runs to one space and strip.

`test_the_fold_is_exactly_the_six_steps_in_order` is a DIFFERENTIAL test: the staged implementation below is
written from the architecture text alone, so a shared bug in the production implementation shows up as a
difference rather than as a shared blind spot.

Synthetic values only.
"""
from __future__ import annotations

import ast
import unicodedata
from pathlib import Path

import pytest

from mao.trust.egress.gateway import _ignorable
from mao.trust.identifier_text import (
    MIN_MASKED_EVIDENCE_CHARS,
    MIN_MASKED_EVIDENCE_WORDS,
    fold_identifier_text,
    fold_with_source_index,
)

ROOT = Path(__file__).resolve().parents[2]

ZWSP, SOFT, ZWNJ, ZWJ, WJ, BOM = "\u200b", "\u00ad", "\u200c", "\u200d", "\u2060", "\ufeff"
SAMPLES = [
    "", " ", "Quiñtaro", "Quin\u0303taro", "QUINTARO", "quintaro", "Straße", f"zor{SOFT}vanek",
    f"zor{ZWSP}vanek", "  Harold   Nkemdirim\t\n", "RGT/44219/B", "İstanbul", "ﬁbrosis", "Ⅳ",
    f"Nkem{BOM}dirim", "943 476 5919", "ЗОРВАНЕК", "x" * 40,
]


def staged(text: str) -> str:
    """The six steps, written from the architecture text and nothing else."""
    one = unicodedata.normalize("NFKD", text)
    two = "".join(c for c in one if unicodedata.category(c) not in ("Mn", "Me"))
    three = "".join(c for c in two if not (unicodedata.category(c) == "Cf" or _ignorable(c)))
    four = three.casefold()
    five = "".join(c for c in four if unicodedata.category(c) not in ("Mn", "Me"))
    return " ".join(five.split())


@pytest.mark.parametrize("text", SAMPLES)
def test_the_fold_is_exactly_the_six_steps_in_order(text: str) -> None:
    assert fold_identifier_text(text) == staged(text)


@pytest.mark.parametrize("text", SAMPLES)
def test_the_fold_is_idempotent(text: str) -> None:
    once = fold_identifier_text(text)
    assert fold_identifier_text(once) == once


@pytest.mark.parametrize("spelling", ["Quiñtaro", "Quin\u0303taro", "QUINTARO", "quintaro", "QUIN\u0303TARO"])
def test_every_spelling_of_an_accented_surname_folds_to_one_form(spelling: str) -> None:
    assert fold_identifier_text(spelling) == "quintaro"


@pytest.mark.parametrize("hidden", [SOFT, ZWSP, ZWNJ, ZWJ, WJ, BOM, "\u034f", "\u0301"])
def test_an_invisible_character_inside_a_name_folds_away(hidden: str) -> None:
    assert fold_identifier_text(f"zor{hidden}vanek") == "zorvanek"


def test_the_sharp_s_folds_to_two_letters() -> None:
    assert fold_identifier_text("Straße") == "strasse"


def test_a_dotted_capital_i_does_not_leave_its_combining_dot_behind() -> None:
    """Step 5 exists for this: casefold emits U+0307 after the second mark pass would otherwise have run."""
    assert fold_identifier_text("\u0130stanbul") == "istanbul"


def test_whitespace_runs_collapse_and_the_result_is_stripped() -> None:
    assert fold_identifier_text("  Harold \t Nkemdirim \n ") == "harold nkemdirim"


def test_tabs_and_newlines_are_whitespace_and_not_dropped_as_ignorable() -> None:
    assert fold_identifier_text("a\tb") == "a b"


# --- the index mapping the gateway's obfuscation scan needs --------------------------------------------------------


@pytest.mark.parametrize("text", SAMPLES)
def test_the_indexed_fold_returns_the_same_string_as_the_plain_one(text: str) -> None:
    result = fold_with_source_index(text)
    assert result.folded == fold_identifier_text(text)
    assert len(result.where) == len(result.folded)


@pytest.mark.parametrize("text", SAMPLES)
def test_every_folded_character_points_at_the_source_character_that_produced_it(text: str) -> None:
    result = fold_with_source_index(text)
    assert all(0 <= index < len(result.decomposed) for index in result.where)
    assert list(result.where) == sorted(result.where), "non-decreasing, so a span lookup is one slice"


def test_the_mapping_locates_an_obfuscated_occurrence_in_the_source() -> None:
    result = fold_with_source_index(f"The patient NKEM{ZWSP}DIRIM attended.")
    start = result.folded.index("nkemdirim")
    assert result.span(start, start + len("nkemdirim")) == f"NKEM{ZWSP}DIRIM"


def test_a_span_outside_the_folded_text_is_refused_rather_than_answered_emptily() -> None:
    """Fail-closed (review R-8): an empty answer reads as "nothing hidden here", i.e. "not obfuscated", i.e. admit."""
    result = fold_with_source_index("zorvanek")
    for start, end in ((0, 99), (3, 3), (-1, 4)):
        with pytest.raises(ValueError):
            result.span(start, end)
        with pytest.raises(ValueError):
            result.hidden_by_position(start, end)


@pytest.mark.parametrize("text", SAMPLES)
def test_the_fold_of_a_whole_text_contains_the_fold_of_each_span_it_maps(text: str) -> None:
    result = fold_with_source_index(text)
    for start in range(len(result.folded)):
        piece = result.span(start, start + 1)
        assert fold_identifier_text(piece).endswith(result.folded[start]) or piece.isspace()


# --- EM-1 (SR-07): the constants live here with the fold ----------------------------------------------------------


def test_the_em1_minimums_are_the_owner_ruling() -> None:
    assert (MIN_MASKED_EVIDENCE_CHARS, MIN_MASKED_EVIDENCE_WORDS) == (12, 2)


# --- s.1.3b: no second fold under mao/ -----------------------------------------------------------------------------


def test_only_one_module_under_mao_defines_the_identifier_fold() -> None:
    defining = []
    for path in sorted((ROOT / "mao").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "fold_identifier_text":
                defining.append(path.relative_to(ROOT).as_posix())
    assert defining == ["mao/trust/identifier_text.py"]


def test_no_identifier_comparison_casefolds_on_its_own() -> None:
    """Every case-insensitive identifier comparison goes through the one fold, so the two cannot drift (SR-06)."""
    stray = []
    for folder in ("mao/trust", "mao/api"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            if path.name == "identifier_text.py":
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Attribute) and node.attr == "casefold":
                    stray.append(f"{path.relative_to(ROOT).as_posix()}:{node.lineno}")
    assert stray == []
