"""Owner ruling, 2026-12-20: the residual check and the matchers narrowed, so evidence text is never altered.

The frozen W8 gold set (tests/benchmarks/test_w8_gold.py) showed the 2026-12-19 rules reading statistics as
dates of birth, grouped thousands, rs ids and DOIs as identifier numbers, and an isotope-prefixed tracer as a
name. Dates count only as valid day/month/year shapes; a digit run counts at 8 or more contiguous digits or in an
identifier grouping (NHS 3-3-4, a phone shape, a letter-prefixed record code, digits glued to a placeholder); a
number- or isotope-prefixed drug name is not a name.
"""
from __future__ import annotations

import pytest

from mao.core.pii_scrubber import scrub_pii, scrub_with_report

KEPT = [
    "The hazard ratio was 0.89 (95% CI 0.84-0.95).",
    "RR 0.84 (95% 0.76-0.93) and RR 1.48 (1.27-1.72).",
    "Incidence in patients with DLB (17.2/100 person years) and AD (3.2/100 person years).",
    "They attended an average of 10.3/16 weekly sessions.",
    "aOR 2.778, 95% CI 1.056-7.356, p = 0.04.",
    "The ratio was 1.2/1.5/2.0 across arms.",
    "Rates of 4.7/100 PY vs. 6.4/100 PY were seen.",
    "Events of 2066 per 100 000 patient-years.",
    "The cost would be around 846 000 Euro in Sweden.",
    "About 1 000 000 people are affected.",
    "The rs738409 (I148M) variant of PNPLA3.",
    "PNPLA3 I148M (rs738409) and rs1234567890 were typed.",
    "See 10.1371/journal.pone.0329876 for the analysis.",
    "doi:10.1016/j.jalz.2019.06.123456 was cited.",
    "PMID: 31234567 and PMID 12345678 report it.",
    "Three studies 58 59 60 related to unknown causes.",
    "lipid management. 112 , 113 114 Limitations",
    "For instance, 18 F-flortaucipir (known as 18 F-AV-1451) PET.",
    "Imaging used 18F-FDG and 99mTc-exametazime.",
    "Imaging used 11C-PiB (known as an amyloid tracer).",
    "Imaging used 18F-Florbetapir (known as an amyloid tracer).",
]


@pytest.mark.parametrize("text", KEPT)
def test_evidence_text_is_never_altered(text: str) -> None:
    assert scrub_pii(text) == text
    assert scrub_with_report(text).events == ()


REDACTED = [
    ("ref 12345678 filed", "12345678"),
    ("ref 123456789012 filed", "123456789012"),
    ("NHS 943 476 5919 seen", "943 476 5919"),
    ("number 943-476-5919 seen", "943-476-5919"),
    ("seen 943  476  5919 today", "943  476  5919"),
    ("seen 943 4765919 today", "943 4765919"),
    ("call 07700 900123 today", "07700 900123"),
    ("call 0113 243 3144 today", "0113 243 3144"),
    ("call 020 7946 0958 today", "020 7946 0958"),
    ("record A1234567.", "A1234567"),
    ("born 12/03/1948 here", "12/03/1948"),
    ("born 12.03.1948 here", "12.03.1948"),
    ("born 1948-03-12 here", "1948-03-12"),
    ("born 12 03 1948 here", "12 03 1948"),
    ("born 12Mar1948 here", "12Mar1948"),
    ("born 19480312 here", "19480312"),
    ("born 12-03-48 here", "12-03-48"),
    ("born 03/25/1948 here", "03/25/1948"),
]


@pytest.mark.parametrize(("text", "value"), REDACTED)
def test_identifiers_are_still_redacted(text: str, value: str) -> None:
    out = scrub_pii(text)
    assert value not in out and "[" in out


#: Joins the locked pypdf 7.3.0 makes: a grouping runs into the next value, or a label into its value.
GLUED = [
    ("0113 496 023122 Kingsway Avenue", ("0113 496 0231", "0231", "Kingsway")),
    ("943 476 591922 Kingsway Avenue", ("943 476 5919", "5919", "Kingsway")),
    ("943 476 5919 | NHS NumberAB654321D | National Insurance", ("AB654321D", "654321", "943 476")),
    ("4857773456: NHS NoQQ123456C: NI Number", ("QQ123456C", "123456", "4857773456")),
    ("Seen at Hospital Record1234567 today", ("1234567",)),
    ("12/03/1948020 7946 0958 Telephone", ("7946", "0958")),
    ("943 476 59190044 7700 900123 Phone", ("7700", "900123")),
    ("Phone: (212) 555-014722 Kingsway Avenue", ("555-0147", "Kingsway")),
    ("NI Number: ab 65 43 21 dSeen in clinic", ("65 43 21",)),
]


@pytest.mark.parametrize(("text", "values"), GLUED)
def test_a_grouping_glued_to_its_neighbour_is_still_removed(text: str, values: tuple[str, ...]) -> None:
    out = scrub_pii(text)
    assert not [value for value in values if value in out], out


#: A matcher takes the end of one grouping with the value glued to it; the rest is still that person's number.
CUT = [
    ("Telephone: 020 7946 0958h.nkemdirim@example-nhs.example.org", ("020 7946", "7946")),
    ("Email: h.nkemdirim@example-nhs.example.org943 476 5919", ("476 5919", "5919")),
    ("NI Number: QQ123456C07700 900123", ("900123",)),
    ("Case No: MC-2024-88231943 476 5919", ("476 5919", "5919")),
    ("19480312020 7946 0958", ("0958",)),
    ("+44 7700 9004560044 7700 900123", ("900123",)),
]


@pytest.mark.parametrize(("text", "values"), CUT)
def test_a_grouping_a_matcher_took_part_of_is_removed_whole(text: str, values: tuple[str, ...]) -> None:
    out = scrub_pii(text)
    assert not [value for value in values if value in out], out


@pytest.mark.parametrize(("text", "readings"), [
    ("Platelets 12/03/2024 142 138 150", "142 138 150"),
    ("WCC 12/03/2024 250000", "250000"),
    ("CRP 12/03/2024 112 98 45 12", "112 98 45 12"),
    ("Cost 12/03/2024 142 1385 units", "142 1385"),
])
def test_readings_after_a_date_are_kept(text: str, readings: str) -> None:
    """The date is removed; the results beside it are clinical text."""
    assert readings in scrub_pii(text)


def test_a_name_beside_an_alias_label_is_still_redacted() -> None:
    out = scrub_pii("For instance, Harold Smith (known as Harry) attended.")
    assert "Harold" not in out and "Harry" not in out


@pytest.mark.parametrize("text", [
    "Seen 18 J-Smith (known as Jo).",
    "Seen 18 F-Smith (known as Jo).",
])
def test_a_number_before_a_hyphenated_name_does_not_hide_the_name(text: str) -> None:
    """Only a real isotope of a real element is a tracer; a bed number or an age before a name is not."""
    out = scrub_pii(text)
    assert not [part for part in ("Smith", "Jo)") if part in out], out


def test_an_invalid_date_shape_is_not_a_date() -> None:
    for text in ("score 32/13/1948 noted", "score 1948-13-40 noted"):
        assert "[DOB]" not in scrub_pii(text)
