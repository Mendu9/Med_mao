"""Owner GO, 2026-12-23: after an identifier label, any grouping of six or more digits is that identifier.

The second narrowing of 2026-12-20 kept evidence numbers intact by asking for a shape, and typed text writes phones,
birth dates and NHS numbers in many shapes. A label settles what the digits are, so after one the shape does not
matter. Without a label only three shapes were added: a hyphenated or dotted NI number, a `+` country code and
"12th of March 1948". Every identifier here is invented.
"""
from __future__ import annotations

import re

import pytest

from mao.core.pii_scrubber import scrub_pii

RECORD_LABELS = ["MRN", "MRN No.", "Medical record number", "Hospital number", "Patient ID", "Patient No", "Case no.",
                 "Chart number", "Episode number", "Account", "Account number", "Invoice no", "Passport", "Passport no",
                 "Passport number", "Driving licence", "Driving licence number", "Driver's license no"]
PHONE_LABELS = ["Contact number", "Telephone", "Mobile", "Phone", "Phone number", "Tel", "Tel no.", "Mob", "Cell"]
BIRTH_LABELS = ["Date of birth", "Birth date", "D.O.B.", "DOB", "Born"]
NHS_LABELS = ["NHS", "NHS number", "NHS no.", "NHS #"]
LINKS = [" ", ": ", " is ", " - ", ":", " = ", " (", " was: ", "; ", " \"", "\n"]

RECORDS = ["1234567", "123 456", "12 34 56", "12 345 6789", "1234-5678", "123.456.789", "12/3456/78", "1 2 3 4 5 6 7"]
PHONES = ["98765 43210", "98765-43210", "7700 900123", "+91 98765 43210", "01632 96 00 01", "555.0147.22", "(01632) 960001"]
BIRTHS = ["12 03 48", "1948 03 12", "12.03 1948", "120348", "12-03-48", "12/03/'48", "12 / 03 / 48", "12th of March 1948",
          "3rd of April, 1948", "March 12th 48", "12 Mar 48", "12-Mar-48"]
NHS_NUMBERS = ["4857 773 456", "48577 73456", "94 3476 5919", "485 777 34 56", "485.777.3456", "485. 777. 3456", "4857-773-456"]

CASES = [(f"my {label}{link}{value} thanks", value)
         for labels, values in ((RECORD_LABELS, RECORDS), (PHONE_LABELS, PHONES), (BIRTH_LABELS, BIRTHS),
                                (NHS_LABELS, NHS_NUMBERS), (["NI number", "National Insurance no"], ["12 34 56", "123456"]))
         for label in labels for link in LINKS for value in values]


def test_no_digit_of_a_labelled_identifier_survives() -> None:
    survived = [(text, out) for text, _ in CASES if re.search(r"\d", (out := scrub_pii(text)))]
    assert len(CASES) > 2300 and survived == []


def test_the_words_around_a_labelled_identifier_are_kept() -> None:
    changed = [(text, out) for text, _ in CASES
               if not ((out := scrub_pii(text)).startswith("my ") and out.endswith(" thanks"))]
    assert changed == []


@pytest.mark.parametrize(("text", "left"), [
    ("Mobile 98765-43210", "Mobile "),
    ("Passport no 12 345 6789", "Passport no "),
    ("NHS number 485 777\n3456 seen", "NHS number "),
    ("Phone: 07700\n900123", "Phone: "),
    ("DOB\n12 03 48\nseen", "DOB\n"),
    ("Phone\n\n98765 43210 thanks", "Phone\n\n"),
    ("phone is 627 73 1117 17.", "phone is "),
    ("NI number\n\n187 000", "NI number"),
    ("Phone: 700 000", "Phone: "),
    ("NHS no 100 000", "NHS no "),
    ("mobile number 2012 2019", "mobile number "),
    ("invoice number (162 212 5112 44)", "invoice number "),
    ("Her Hospital No., 542/430/8400 today", ""),
    ("Account 12 345 678 901 2345", "Account "),
    ("Account 234 567 8901 23 45", "Account "),
    ("Driving licence MORGA 657054 SM9IJ", "Driving licence "),
    ("NI number AB 12-34-56 C", "NI number "),
    ("Born on Friday 12 March 1948", "Born on "),
    ("DOB12/03/48,2 kids", ""),
])
def test_a_labelled_value_is_removed_whole(text: str, left: str) -> None:
    out = scrub_pii(text)
    assert out.startswith(left) and not re.search(r"\d{2}|MORGA|SM9|AB|March", out), out


@pytest.mark.parametrize("text", [
    "NI-looking AB-12-34-56-C here", "seen AB.12.34.56.C here", "seen ab-12-34-56-c here", "seen AB12-34-56C here",
    "my number is +91 98765 43210", "ring me on +61 412 345 678", "or +353 87 123 4567", "or +33 1 23 45 67 89",
    "or +49 30 901820", "or +86 138 0013 8000", "arrived 12th of March 1948", "since the 3rd of April, 1948",
])
def test_the_listed_unlabelled_shapes_are_removed(text: str) -> None:
    out = scrub_pii(text)
    assert not re.search(r"\d", out), out


@pytest.mark.parametrize("text", [
    "Infants born 2001-2005 were followed.",
    "NHS 2015-2016 data and NHS 2019/2020 data.",
    "NHS 100 000 operations.",
    "Cell 1 000 000 per well.",
    "Babies born 38.5-40.2 weeks after conception.",
    "Children born 12 may have asthma.",
    "They account for 846 000 cases, or 12 34 56 in the table.",
    "The change was +0.064 0.190 and +2821 (130.25) units.",
    "The mother was born at 28 weeks; Hb 131 128 125.",
    "Analysed in Python (Version 3.9.10) and StrokeViewer (v2.1.22).",
])
def test_evidence_text_with_a_label_word_is_kept(text: str) -> None:
    assert scrub_pii(text) == text


@pytest.mark.parametrize(("text", "readings"), [
    ("DOB: 12/03/1948 138 102 98", "138 102 98"),
    ("MRN: 1234567 120/80 72 98", "120/80 72 98"),
    ("Phone: 020 7946 0958 BP 120/80", "BP 120/80"),
    ("NHS No: 943 476 5919\n138 102 98", "138 102 98"),
])
def test_readings_after_a_whole_labelled_value_are_kept(text: str, readings: str) -> None:
    assert readings in scrub_pii(text)


def test_a_label_glued_to_a_number_does_not_name_it() -> None:
    """The locked pypdf glues a column's header to the next column's value: the MRN header is not the NHS number's."""
    out = scrub_pii("NHS Number   Postcode   MRN943 476 5919   seen")
    assert "[MRN]" not in out and "[ID_NUMBER]" in out and not re.search(r"\d", out), out
    out = scrub_pii("NHS No   Post Code   Contact Number4857773456   seen")
    assert "[PHONE]" not in out and not re.search(r"\d", out), out


# --- the second review's findings, 2026-12-23 ---

@pytest.mark.parametrize("text", [
    # F1: a record matcher took the first six digits or more, and the rest stayed.
    "MRN: 123456 789", "MRN 004512 399", "Invoice no 123456 789", "Account: 601613 31 926819", "Passport no 123456 7 89",
    # F2: a plural, a form's hint or a second word stood between the label and the number.
    "Telephone numbers: 98765-43210", "NHS numbers: 485 77 73456", "Account nos: 601613 31 926819", "Phone(s): 98765-43210",
    "DOB (dd/mm/yyyy): 12 03 48", "Date of Birth (DD/MM/YY): 12 03 48", "NHS Number (10 digits): 485 77 73456",
    "Tel/Fax: 98765-43210", "Mobile (personal): 98765-43210", "phone number of 98765-43210", "MRN of 123 456",
    "Phone (01632) 960001", "Phone (02) 9374 4000", "Phone (+44) 7700 900 123",
    # F3: no space after the sentence before it.
    "Thanks.Mobile 98765-43210", "Pt.DOB 12 03 48", "Seen today.NHS number 485 77 73456",
    # F4: a month name in another order.
    "DOB: 1948-Mar-03", "DOB: 1948 March 3", "born March the 3rd 1948", "born 3rd day of March 1948",
    "born in March of 1948", "born on the 3rd day of March, 1948", "Date of birth 1948, March the 3rd",
    "DOB: third of March 1948", "born on the twenty-first of March, 1948", "born March the third 1948", "born thirtieth March 48",
    # F5: lower-case letters and a space before the digits.
    "MRN ab 123 456", "MRN: rg 12 34 56", "passport no ab 123 456",
    # F6: a second number under the same label.
    "Mobile: 98765-43210 and 91234 56789", "Phone 98765-43210, 98765-43211", "Phone: 98765-43210 (home), 91234-56789 (work)",
    "Tel. (work) 98765 43210; (home) 91234 56789", "Tel 98765-43210 or 98765-43211 or 98765-43212", "MRN: 123 456, 123 457", "DOB: 12 03 48 and 14 05 50",
])
def test_second_review_no_digit_or_month_of_a_labelled_identifier_survives(text: str) -> None:
    out = scrub_pii(f"{text} thanks")
    left = re.sub(r"\((?:DD/MM/YY|dd/mm/yyyy|10 digits)\)", "", out)
    assert not re.search(r"\d|Mar|third|first|thirtieth|\b(?:ab|rg)\b", left) and out.endswith(" thanks"), out


@pytest.mark.parametrize(("text", "kept"), [
    ("MRN: 1234567 120/80 72 98", "120/80 72 98"),
    ("Patient ID 12345678 45 years old", "45 years old"),
    ("Patient ID 12345678 75 mg aspirin", "75 mg aspirin"),
    ("MRN: 1234567, 120/80 72 98", "120/80 72 98"),
    ("MRN: 1234567, 12/03/1948 138 102 98", "138 102 98"),
    ("DOB: 12/03/1948, 138 102 98", "138 102 98"),
    ("MRN: 1234567, 72 98 120/80", "72 98 120/80"),
    ("MRN: 1234567; Hb 131 128 125", "Hb 131 128 125"),
    ("MRN: 1234567, BP 138 102 98", "BP 138 102 98"),
    ("Mobile: 98765-43210, HR 72 98 120", "HR 72 98 120"),
    ("Mobile: 98765-43210 and 100 000 people", "and 100 000 people"),
])
def test_second_review_readings_beside_a_labelled_value_are_kept(text: str, kept: str) -> None:
    out = scrub_pii(text)
    assert out.endswith(kept) and "12345" not in out and "98765" not in out, out


@pytest.mark.parametrize("text", [
    "Adults born in 1946-1964 were followed.",
    "NHS in 2015-2016 spent more.",
    "Dementia is diagnosed in 846 000 a year.",
    "NHS (England) 2015-2016 data and NHS (UK) 100 000 operations.",
    "Babies born (mean) 38.5-40.2 weeks after conception.",
    "Falls on account of 2019 2020 closures.",
    "A case number of 846 000 a year.",
    "First March, then a second May election; the first of many born 12 weeks early.",
    "Children born 2001 may have asthma.",
    "AUC 0.641 0.573\u20130.707 61.1 0.270 and 0.641 (0.573\u20130.707) 61.1 0.270",
])
def test_second_review_evidence_text_is_kept(text: str) -> None:
    assert scrub_pii(text) == text


# --- the re-check's findings and the owner's rulings on them, 2026-12-23 ---

@pytest.mark.parametrize("text", [
    "doi:10.1016/j.cell.2020.01.021", "see 10.1016/j.tel.2019.101234 for details", "Cell. 2015 May 21;161(5):1012",
])
def test_a_citation_with_a_label_word_in_it_is_kept(text: str) -> None:
    assert scrub_pii(text) == text


@pytest.mark.parametrize("text", [
    "Mobile 98765-43210 days only", "My mobile 98765-43210 day or night", "Phone 98765-43210 weeks 1 and 2",
    "Jane White cell 98765-43210", "Contact Ann Stem cell: 98765-43210", "Jo Blood cell 98765-43210",
    "Thanks.Mobile-98765-43210", "Thanks.Mobile#98765-43210", "Thanks.Mobile: 98765-43210",
])
def test_no_word_beside_a_labelled_number_saves_it(text: str) -> None:
    out = scrub_pii(text)
    assert "98765" not in out and "43210" not in out, out


@pytest.mark.parametrize("text", [
    "passport number 90 - 73662 - 58 grams", "MRN 94 4755 67 days only", "episode no 31-7260 00 years",
    "Account 785 / 3507 / 804 day or night", "driving licence 566 550 585 7 g", "MRN 123 456 120/80",
])
def test_the_last_group_of_a_record_number_is_not_a_reading(text: str) -> None:
    """Only one unbroken number is known to be whole before a reading: `MRN 1234567 120/80`."""
    assert not re.search(r"\d", scrub_pii(text)), scrub_pii(text)


@pytest.mark.parametrize(("text", "expected"), [
    ("T cell 200-500 and white cell 4000-11000 per microlitre.", "T cell [PHONE] and white cell [PHONE] per microlitre."),
    ("T cell (CD4) 200-500 per microlitre.", "T cell (CD4) [PHONE] per microlitre."),
])
def test_cell_is_a_phone_label_whatever_stands_before_it(text: str, expected: str) -> None:
    """Owner, 2026-12-23: a cell count lost is accepted; a phone number kept because the name before it is White is not."""
    assert scrub_pii(text) == expected


@pytest.mark.parametrize("text", [
    "DOB 1203-1948 G Patel", "Seen today, DOB 1203-1948 G.P. today", "Date of birth 1203-1948 g", "Infants born at 500-999 g",
    "Passport 533401 372 G Patel", "passport number 533401 372 days left", "MRN LDS 123456 78 G Patel",
])
def test_no_unit_or_initial_saves_a_labelled_number(text: str) -> None:
    """Owner, 2026-12-23: a birth weight range lost is accepted."""
    assert not re.search(r"\d", scrub_pii(text)), scrub_pii(text)


@pytest.mark.parametrize("text", ["case numbers 100 000 a year", "The chart no. 12 shows a rise.", "A patient no. 2 had BP 120/80"])
def test_a_plural_or_a_short_number_after_a_new_label_is_kept(text: str) -> None:
    assert scrub_pii(text) == text


def test_a_label_word_inside_an_address_still_names_nothing() -> None:
    out = scrub_pii("see https://example.org/a.phone/12-34-56 and x@trust.nhs.example.org today")
    assert out == "see [URL] and [EMAIL] today"
