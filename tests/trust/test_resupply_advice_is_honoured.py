r"""ADV20-5 — the refusal asks for seven fields and honours FOUR.

`HandoffRefused._WANTED` (compiler.py) names the structured fields that resolve
a refusal. Three of the seven are inert, not two — corrected in the P2-1 review
as finding N4 and reaffirmed by the control plane:

    vitals                    `EffectiveProjection.resolve` hardcodes
                              `stated=()` (effective.py) and `case_from_facts`
                              builds the field from `facts` directly
                              (compiler.py), so a caller-supplied value is never
                              even considered.

    labs                      the same, on the line below each.

    medications (with dose)   a different mechanism, and the reason the count
                              was wrong for a whole phase. The advertised name is
                              the literal string `"medications (with dose)"`;
                              the code reads the key `"medications"`. The
                              MECHANISM works perfectly — resupplying
                              `medications` displaces the extracted drug list —
                              so every test that exercised it passed, while a
                              caller who copies the advertised name verbatim has
                              the key silently dropped. A parenthetical in a
                              field name is not a field name.

So the four that DO work are `clinical_question`, `age`, `conditions` and
`findings`. A caller who is refused, reads the advice, and resupplies any of the
other three is refused again, identically, with no indication that those names
were never going to work.

## Why this is pinned now, and pinned this way

ADV20-1 made the refusal -> structured-resupply loop REACHABLE. Before that fix
the advice reached nobody, because the refusal was an opaque HTTP 500, so inert
fields in it cost nothing. Making the loop work is exactly what turns this from
latent into user-facing: the product now reliably instructs a clinician to send
three fields it discards.

The remedy is the structured-field schema (AR18-2 + ADV20-5 are one piece of
work from two sides) — the place that constrains which keys may be SENT is the
place to state which are HONOURED. That is **D1 / P2-12** registry work, and it
is not a thing to patch by special-casing three keys. In particular the
`medications (with dose)` mismatch must NOT be "fixed" by editing either side:
renaming the advertised string, or teaching the compiler to also read the
parenthesised spelling, would each close one name and leave the class of defect
— an advertised vocabulary with no schema behind it — exactly where it was.

`strict=True` for the same reason the R5 pin used it: when the schema lands and
these fields are honoured, these XPASS, which pytest reports as a FAILURE.
Whoever closes ADV20-5 is forced back here to delete the marker, so the finding
cannot be closed silently or left behind — and the 422's advice cannot quietly
stay wrong.

W3.8 corrected this file's COUNT and added the third name. It changed nothing
under `mao/trust/`: the product behaviour is a recorded, deliberate deferral.

## Closed: phase1-privacy-corpus@1.1.0 (owner ruling, Phase-3 entry §5)

The schema landed and the strict xfails fired, as designed. `_WANTED` is now
derived from `mao/trust/handoff/schema.py` `ADVICE`, so every advertised name is
a key the schema accepts verbatim; "with dose" is a hint beside the name, not
part of it. `vitals` and `labs` are read as named readings and displace the
extracted ones through the same accounted override as `medications` and
`findings`. The parenthesised spelling is NOT an alias: it is simply no longer
advertised. This revision removes the markers and states the closed behaviour;
1.0.0 is preserved byte-identically at e653825.
"""
from __future__ import annotations

from collections.abc import Callable

import pytest

from mao.trust.classes import ProtectedCaseContext
from mao.trust.handoff.compiler import _WANTED, case_from_facts
from mao.trust.handoff.extract import extract

_REPORT = (
    "Donepezil 10 mg once daily.\n"
    "Blood pressure 128/76.\n"
    "Atrial fibrillation, rate controlled.\n"
)


def _case(structured: dict[str, str]) -> ProtectedCaseContext:
    """Compile a case from one structured resupply.

    Takes a dict rather than `**kwargs` because one of the names under test —
    `"medications (with dose)"` — is not a Python identifier. That is not an
    inconvenience to work around; it is the finding. A field name a caller
    cannot spell as a keyword is a field name nothing was ever going to read.
    """
    return case_from_facts(extract(_REPORT), structured=structured)


def _rendered(mapping: dict[str, str]) -> str:
    return " ".join(f"{key} {value}" for key, value in mapping.items())


#: The three advertised names that WERE inert, spelled exactly as the advice now
#: advertises them: what a caller would send, the marker that value must leave
#: behind, and where in the compiled case the marker has to appear for the
#: advice to be honest.
_INERT: dict[str, tuple[str, str, Callable[[ProtectedCaseContext], str]]] = {
    "vitals": ("heart rate 44", "44", lambda case: _rendered(dict(case.vitals))),
    "labs": ("potassium 2.8", "2.8", lambda case: _rendered(dict(case.labs))),
    "medications": (
        "bisoprolol 2.5 mg",
        "bisoprolol",
        lambda case: " ".join(case.medications),
    ),
}


def test_the_advice_names_the_fields_this_finding_is_about() -> None:
    """Non-vacuity. If `_WANTED` stops naming one of these the finding is closed
    by removal instead, and this fails first rather than the xfails going
    stale."""
    assert len(_WANTED) == 7, f"the advice now names {len(_WANTED)} fields: {_WANTED}"
    for name in _INERT:
        assert name in _WANTED, f"the refusal advice no longer asks for {name!r}"


def test_the_honoured_fields_really_are_honoured() -> None:
    """The control. Four of seven DO work, so an xfail below cannot be passing
    because structured resupply is broken outright.

    These are the four advertised names a caller can copy verbatim and have
    honoured: `clinical_question`, `age`, `conditions`, `findings`.
    """
    case = _case(
        {
            "clinical_question": "Is donepezil safe here?",
            "age": "78",
            "conditions": "bradycardia",
            "findings": "dizziness on standing",
        }
    )

    assert case.clinical_question == "Is donepezil safe here?"
    assert case.demographics.get("age_group") == "older_adult_75_89"
    assert "bradycardia" in case.conditions
    assert any("dizziness" in finding for finding in case.findings)


def test_the_medications_mismatch_is_in_the_NAME_and_not_the_mechanism() -> None:
    """Why `medications (with dose)` was miscounted as working for a whole phase.

    The override machinery is fine: resupplying the key the code actually reads
    displaces the extracted drug list exactly as designed. Every test that
    exercised this field used that key, so the mechanism was proven and the
    advertised name was never tried. This asserts both halves in one place, so a
    future reader cannot repeat the inference.
    """
    honoured = _case({"medications": "bisoprolol 2.5 mg"})
    assert any("bisoprolol" in medication for medication in honoured.medications), (
        "the structured override itself is broken — the xfail below would then "
        "be passing for the wrong reason"
    )
    assert not any("Donepezil" in medication for medication in honoured.medications), (
        "the caller's value did not displace the extracted one"
    )

    # 1.1.0: closed by the schema. The advice names the key the code reads
    # because the advice IS the schema's list, and the parenthesised spelling
    # is gone rather than aliased.
    assert "medications" in _WANTED and "medications (with dose)" not in _WANTED
    from mao.trust.handoff.schema import ADVICE, HONOURED_KEYS

    assert _WANTED == tuple(name for name, _ in ADVICE)
    assert set(_WANTED) <= HONOURED_KEYS


@pytest.mark.parametrize("field", sorted(_INERT))
def test_a_resupplied_field_named_in_the_advice_is_honoured(field: str) -> None:
    stated, marker, read = _INERT[field]

    carried = read(_case({field: stated}))

    assert marker in carried, (
        f"the refusal advice asks for {field!r} and the value was dropped: {carried!r}"
    )
