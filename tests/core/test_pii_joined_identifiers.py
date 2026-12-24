"""No identifier fragment survives a join: each is redacted, or the document is refused.

Owner rulings, 2026-12-19. Under the locked pypdf (7.3.0) two table rows came back
as one line, `943 476 5919   AB654321D   LS9 7TFNHS Number`, and the postcode stayed
in the scrubbed text. A first fix dropped the word boundaries from the shape rules
and was reverted after its privacy review found new leaks (H1-H3 below). The
ruled design is narrower:

  * a known label glued to the text BEFORE it gets its boundary back in the match
    view (`glue.py`), including after a full stop;
  * the digit guards at the edges of numbers stay;
  * a fail-closed residual check runs after scrubbing (`residual.py`): a clean
    identifier shape left over is redacted, and a fragment that cannot be redacted
    whole is refused on the upload path and redacted as a whole run on the chat
    path (ambiguity.py's policy).

The pass rule is the reviewer's: FRAGMENTS, not whole values. A value leaks if any
four-character window of its letters and digits, or any piece of three or more
characters, is still in the output, unless the upload path refuses the document.
Every identifier is joined with a space, a tab, a comma and CRLF; identifiers are
paired; rows mix label-first and value-first fields; and the reviewer's H1-H3 cases
and both container cases are asserted by name.
"""
from __future__ import annotations

import itertools
import re

import pytest

from mao.core.deident.ambiguity import unresolved_from
from mao.core.pii_scrubber import scrub_with_report

from .pdf_layout_generator import FIELD_SETS, VOCABULARY

#: Shapes beyond the layout vocabulary: the DOB, phone and case forms the review
#: found leaking, and the other HIPAA shapes the scrubber handles.
EXTRA: dict[str, tuple[tuple[str, str], ...]] = {
    "DOB": (("Date of Birth", "12 03 1948"), ("DOB", "19480312"), ("DOB", "12Mar1948"),
            ("Born", "12.03.1948"), ("DOB", "1948/03/12"), ("DOB", "12-Mar-1948")),
    "PHONE": (("Telephone", "(01234) 567890"), ("Telephone", "020 7946 0958"), ("Phone", "0044 7700 900123"),
              ("Phone", "001 212 555 0147"), ("Phone", "(212) 555-0147"), ("Mobile", "+447700900123")),
    "POSTCODE": (("Postcode", "ls9 7tf"),),
    "NI_NUMBER": (("NI Number", "ab654321d"), ("NI Number", "ab 65 43 21 d")),
}
VALUES: dict[str, tuple[tuple[str, str], ...]] = {
    kind: VOCABULARY.get(kind, ()) + EXTRA.get(kind, ()) for kind in {*VOCABULARY, *EXTRA}
}
#: A bare name or record code in prose has no shape any rule can see; those two are
#: held only where their label is present.
SHAPED = ("NHS", "DOB", "PHONE", "EMAIL", "POSTCODE", "NI_NUMBER", "ADDRESS")
SEPARATORS = (" ", "\t", ",", "\r\n")
WORDS = ("Seen", "and", "REVIEW", "Number")

#: The privacy review of the reverted fix (H1-H3), and the container L4's two cases.
NAMED_CASES: dict[str, tuple[str, ...]] = {
    "H1": ("+44 7700 900123 020 7946 0958", "+447700900123 020 7946 0958", "(01234) 567890 020 7946 0958",
           "(212) 555-0147 07700 900123"),
    "H2": ("+44 7700 9001231/3/48", "078 05 11201/3/48", "NHS No485777345622 Kingsway Avenue", "LS9 7TF123456789",
           "ACC-123-456789020 7946 0958"),
    "H3": ("TelephoneRGT/44219/B MRN", "MRN\nRGT/44219/BName", "Patient Name\nHarold NkemdirimMRN",
           "Telephone: 07700 900123 RGT/44219/B MRN", "Telephone: 07700 900123 Harold Nkemdirim Patient Name",
           "Patient Name\nHarold Nkemdirim MRN", "RGT/44219/B MRN"),
    "container": ("Patient Name: Harold Nkemdirim. Please review at the next appointment.Hospital Number: LDS9931C. "
                  "Please review at the next appointment.",
                  "NHS Number   National Insurance   Postcode   MRN943 476 5919   AB654321D   LS9 7TF",
                  "943 476 5919   AB654321D   LS9 7TFNHS Number"),
}
#: Every identifier the named cases carry, for the fragment check.
NAMED_IDENTIFIERS = ("+44 7700 900123", "020 7946 0958", "+447700900123", "(01234) 567890", "(212) 555-0147",
                     "07700 900123", "9001231", "1/3/48", "078 05 1120", "4857773456", "22 Kingsway Avenue",
                     "LS9 7TF", "123456789", "ACC-123-456789", "RGT/44219/B", "Harold Nkemdirim", "LDS9931C",
                     "943 476 5919", "AB654321D")


def _compact(text: str) -> str:
    """Letters and digits of any script; everything else dropped."""
    return re.sub(r"[\W_]", "", text)


def _fragments(value: str) -> set[str]:
    """Every four-character window of the value's letters and digits, and every
    piece of three or more characters that carries a digit, an `@` or a capital."""
    compact = _compact(value)
    windows = {compact[i : i + 4] for i in range(len(compact) - 3)} if len(compact) >= 4 else {compact}
    pieces = {piece for piece in re.split(r"[\s,]+", value) if len(piece) >= 3 and re.search(r"[\dA-Z@]", piece)}
    return windows | pieces


def _survivors(values: list[str], text: str, kept: tuple[str, ...] = ()) -> list[tuple[str, str]]:
    """(value, fragment) still readable, or [] if the upload path refuses `text`.

    `kept` are neighbours that are NOT under test (a bare name in prose has no
    shape any rule can see) and are expected to survive verbatim. They are taken
    out of the output before the check, so a value whose letters happen to recur
    in one (`h.nkemdirim@...` beside `Harold Nkemdirim`) is not reported as a
    fragment of itself. Only a verbatim survivor is taken out, so a kept
    neighbour that was partly redacted still exposes anything glued to it.
    """
    result = scrub_with_report(text)
    if unresolved_from(result.events):
        return []
    out = result.text
    for neighbour in kept:
        out = out.replace(neighbour, " ", 1)
    compact_out = _compact(out)
    return [(value, fragment) for value in values for fragment in sorted(_fragments(value))
            if (fragment in compact_out if len(fragment) == 4 and fragment.isalnum() else fragment in out)]


def _labelled_cases() -> list[tuple[list[str], str, tuple[str, ...]]]:
    cases: list[tuple[list[str], str, tuple[str, ...]]] = []
    others = {kind: [pairs[0][1] for other, pairs in VALUES.items() if other != kind] for kind in VALUES}
    for kind, pairs in VALUES.items():
        for label, value in pairs:
            forms = [f"{label}: {value}", f"{label} {value}", f"{label}\t{value}", f"{value} {label}"]
            if kind in SHAPED:
                forms.append(value)
            for form, separator, neighbour in itertools.product(forms, SEPARATORS, (*WORDS, *others[kind])):
                held = neighbour not in WORDS and _shaped(neighbour)
                carried = [value] + ([neighbour] if held else [])
                kept = () if held or neighbour in WORDS else (neighbour,)
                cases.append((carried, f"{form}{separator}{neighbour}", kept))
                cases.append((carried, f"{neighbour}{separator}{form}", kept))
    return cases


def _shaped(value: str) -> bool:
    return any(value == v for kind in SHAPED for _, v in VALUES[kind])


def _pairs() -> list[tuple[list[str], str]]:
    shaped = [value for kind in SHAPED for _, value in VALUES[kind]]
    return [([left, right], f"{left}{separator}{right}")
            for left, right in itertools.permutations(shaped, 2) for separator in SEPARATORS]


def _rows() -> list[tuple[list[str], str]]:
    """Header rows mixing label-first and value-first fields, two values per kind."""
    rows: list[tuple[list[str], str]] = []
    for kinds in FIELD_SETS.values():
        for choice in itertools.product(*(range(min(2, len(VALUES[kind]))) for kind in kinds)):
            fields = [VALUES[kind][index] for kind, index in zip(kinds, choice, strict=True)]
            for orders in itertools.product((False, True), repeat=len(fields)):
                for inside, between in itertools.product((": ", " ", "\t"), (*SEPARATORS, "   ")):
                    text = between.join(f"{value}{inside}{label}" if value_first else f"{label}{inside}{value}"
                                        for (label, value), value_first in zip(fields, orders, strict=True))
                    rows.append(([value for _, value in fields], text))
    return rows


LABELLED = _labelled_cases()
PAIRS = _pairs()
ROWS = _rows()


class TestTheJoinsAreReallyGenerated:
    """A fuzzer that generates nothing proves nothing."""

    def test_a_broad_population(self) -> None:
        assert len(LABELLED) > 10_000 and len(PAIRS) > 3_000 and len(ROWS) > 2_500, (
            len(LABELLED), len(PAIRS), len(ROWS))

    def test_every_separator_and_order_is_used(self) -> None:
        for separator in SEPARATORS:
            assert any(separator in text for _, text in PAIRS)
            assert any(separator in text for _, text in ROWS)
        for kinds in FIELD_SETS.values():
            label, value = VALUES[kinds[0]][0]
            assert any(f"{value}: {label}" in text for _, text in ROWS)
            assert any(f"{label}: {value}" in text for _, text in ROWS)

    def test_the_fragment_check_sees_a_partial_leak(self) -> None:
        assert ("LS9 7TF", "LS9") in _survivors(["LS9 7TF"], "seen at LS9 x")
        assert _fragments("4857773456") >= {"4857", "3456"}
        assert _fragments("張偉玲") == {"張偉玲"}


@pytest.mark.parametrize("name", sorted(NAMED_CASES))
def test_the_named_cases_leave_no_fragment(name: str) -> None:
    failures = []
    for text in NAMED_CASES[name]:
        carried = [value for value in NAMED_IDENTIFIERS if value in text]
        if survivors := _survivors(carried, text):
            failures.append((text, survivors))
    assert not failures, failures


def test_no_labelled_or_bare_identifier_leaves_a_fragment() -> None:
    failures = [(text, s) for values, text, kept in LABELLED if (s := _survivors(values, text, kept))]
    assert not failures, f"{len(failures)} of {len(LABELLED)} leaked, e.g. {failures[:6]}"


def test_no_identifier_pair_leaves_a_fragment() -> None:
    failures = [(text, s) for values, text in PAIRS if (s := _survivors(values, text))]
    assert not failures, f"{len(failures)} of {len(PAIRS)} leaked, e.g. {failures[:6]}"


def test_no_mixed_order_row_leaves_a_fragment() -> None:
    failures = [(text, s) for values, text in ROWS if (s := _survivors(values, text))]
    assert not failures, f"{len(failures)} of {len(ROWS)} leaked, e.g. {failures[:6]}"
