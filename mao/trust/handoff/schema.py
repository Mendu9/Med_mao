"""The structured-field schema: which caller keys are honoured, and in what form.

Phase 2 U-3 A, the LEAK direction (AR18-2). `metadata["patient_fields"]` is a
caller-supplied dict with unvalidated keys. The boundary CLASSIFIES each key
rather than scrubbing it (`boundary.protect`): an identifier key is recorded and
never reaches a payload, and until this module a clinical key was carried
intact. So an identifier the caller typed INTO a clinical field —
`conditions: "...; contact harold.nkemdirim@example.org"` — reached the external
synthesis payload verbatim, and the run-scoped egress backstop had nothing to
compare it against.

## The contract

Every key the caller sends falls into exactly one class:

  identifier   a key the boundary treats as a direct identifier
               (`boundary._IDENTIFYING_FIELDS`). Used for exact-match removal
               from the clinical values below and NEVER forwarded. It is still
               accepted, because it is the remedy a refusal names: removing it
               here would make ambiguity refusals unresolvable.
  honoured     a key the compiler reads (`HONOURED_KEYS`). Its value is
               de-identified by the SAME boundary that protects the document —
               caller-named identifiers removed by exact match first, then the
               scrubber — and every identifier found is recorded against the
               current request, so the egress assertion now covers this channel.
  not honoured anything else. Not forwarded.

## The advice is this schema (ADV20-5, the inert direction)

The refusal used to ask for seven fields and honour four: `vitals` and `labs`
were never read from the caller, and `medications (with dose)` was advertised
under a name nothing reads. `ADVICE` is now the one list the refusal names, and
every name in it is a key in `HONOURED_KEYS`, verbatim: how to write a value
("each with its dose") is a hint beside the name, never part of it. A name the
advice lists that the schema does not accept is a test failure, not a drift.

A value that is not a string is read as its string form; `None` and blank values
establish nothing. A value is never refused here: refusing a clinical field
because it contained an identifier would punish the caller for the pathway the
refusal policy sends them to.

## What this does not claim

The scrubber finds labelled and shaped identifiers (e-mail, telephone, MRN and
NHS-number shapes, labelled names). A bare name in prose with no label is the
known G-12 limit of the free-text scrubber; supplying it under an identifier key
(`patient_name`) removes it by exact match, which is the documented remedy.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

#: The keys `case_from_facts` and `EffectiveProjection.resolve` read. A key the
#: compiler starts reading must be added here, or its value is never forwarded:
#: the omission fails closed.
HONOURED_KEYS: frozenset[str] = frozenset(
    {
        "clinical_question", "age", "conditions", "medications", "findings",
        "vitals", "labs", "allergies", "uncertainties", "jurisdiction",
    }
)

#: The structured fields a refusal asks for, in order, each with how to write
#: its value. The name is the accepted key exactly as a caller must send it; the
#: hint is fixed text and carries no document content.
ADVICE: tuple[tuple[str, str], ...] = (
    ("clinical_question", "the question to answer"),
    ("age", "in whole years"),
    ("conditions", "separated by ';'"),
    ("medications", "each with its dose, separated by ';'"),
    ("findings", "separated by ';'"),
    ("vitals", "'name value' readings separated by ';'"),
    ("labs", "'name value' readings separated by ';'"),
)


@dataclass(frozen=True)
class AdmittedFields:
    """The caller's structured fields after the schema: what may be forwarded."""

    #: honoured key -> de-identified value; the only map the compiler sees
    honoured: dict[str, str]
    #: identifier keys supplied (names only, never values)
    identifier_keys: tuple[str, ...]
    #: keys accepted but not forwarded because the compiler does not read them
    not_honoured: tuple[str, ...]


def admit(structured: Mapping[str, object] | None) -> AdmittedFields:
    """Classify every key and de-identify every honoured value. Never raises on content."""
    from mao.trust.classes import InputChannel
    from mao.trust.inputs.boundary import _is_identifying, protect_channel

    fields = {str(k): str(v) for k, v in (structured or {}).items() if v is not None}
    identifiers = {k: v for k, v in fields.items() if _is_identifying(k)}
    honoured: dict[str, str] = {}
    not_honoured: list[str] = []
    for key, value in fields.items():
        if key in identifiers:
            continue
        if key not in HONOURED_KEYS:
            not_honoured.append(key)
            continue
        if not value.strip():
            honoured[key] = value
            continue
        honoured[key] = protect_channel(
            value,
            InputChannel.STRUCTURED_FIELDS,
            refuse_ambiguity=False,
            structured=identifiers,
        ).text
    return AdmittedFields(
        honoured=honoured,
        identifier_keys=tuple(sorted(identifiers)),
        not_honoured=tuple(sorted(not_honoured)),
    )


__all__ = ["ADVICE", "HONOURED_KEYS", "AdmittedFields", "admit"]
