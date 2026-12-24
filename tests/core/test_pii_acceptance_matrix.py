"""The release's fixed acceptance test for typed text (owner, 2026-12-23): every label and table shape, nothing visible.

Labels: six or more digits after any registered label, whole and in groups. Tables: a patient's row, first or later,
whatever its surname, its blank cells or the medical row above it. Every identifier here is invented.
"""
from __future__ import annotations

import itertools
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from mao.core.deident import labelled_numbers
from mao.core.pii_scrubber import scrub_pii, scrub_with_report

LABELS = [
    "MRN", "MRN no", "Medical record number", "Hospital number", "Hospital no", "Hosp no", "Hosp number", "Patient ID",
    "Patient no", "Patient number", "Patient identifier", "Pt no", "Record no", "Case no", "Case number", "Chart no",
    "Episode no", "Unit no", "NHS no", "NHS number", "NHS", "NI number", "National Insurance number", "Account",
    "Account no", "Account number", "Acct no", "A/c no", "Invoice no", "Sort code", "Passport no", "Passport number",
    "Passport", "Driving licence", "Driver's licence", "Driving licence no", "Driving licence number", "Contact number", "Phone", "Phone number", "Tel",
    "Telephone", "Mobile", "Mob", "Cell", "DOB", "D.O.B.", "Date of birth", "Birth date", "Born", "Policy no",
    "Insurance no", "Membership no", "Claim no", "Ref no", "Our ref no", "Reference number",
]
NUMBERS = ["4471882", "447188", "4471882935"]
LINKS = [" ", ": ", " is ", "# ", " - "]
AFTER = [". Feels well.", " and has a headache.", "\nFeels well.", " today", ", aged over seventy"]


def _written(digits: str) -> list[str]:
    ways = [digits]
    for gap in " -./":
        ways += [gap.join(digits[i : i + size] for i in range(0, len(digits), size)) for size in (3, 2)]
        ways.append(gap.join([digits[:4], digits[4:]]))
    return list(dict.fromkeys(ways))


def test_every_registered_label_is_in_the_matrix() -> None:
    missing = [pattern.pattern for pattern, _ in labelled_numbers._KIND_OF if not any(pattern.fullmatch(x) for x in LABELS)]
    assert missing == []


@pytest.mark.parametrize("label", LABELS)
def test_no_digit_after_a_label_is_visible(label: str) -> None:
    survived = []
    for digits, before in itertools.product(NUMBERS, ("", "Seen in clinic. ")):
        for value in _written(digits):
            for n, link in enumerate(LINKS):
                text = f"{before}{label}{link}{value}{AFTER[(len(value) + n) % len(AFTER)]}"
                if re.search(r"\d", out := scrub_pii(text)):
                    survived.append((text, out))
    assert survived == []


#: Words before a number and ways of joining it, far wider than the registered labels: what hides these is the
#: number's shape, not the word (owner, 2026-12-23).
WORDS = [
    "Hosp no", "Hosp. No.", "Patient ID", "Patient", "MRN", "NHS", "CHI no", "Sort code", "S/C", "Ref", "Our ref", "Policy",
    "A/C", "Fax", "Tel", "Pager", "D.O.B.", "Birthday", "Born", "Passport", "Licence", "NINO", "SSN", "Medicare", "Card",
    "Reg", "File no", "Sample", "Barcode", "Visit", "Case", "Unit no", "ID", "PIN", "Claim", "Emergency contact", "Code",
]
JOINS = [
    " ", ": ", ":", " - ", " = ", " is ", " of ", " is now ", " given as ", " (new) ", "\n", ":\n", "\n\n", ": [", "** ", "</b> ",
    '": "', " | ", "\t", ", ", " -> ", " AB ", " RGT/", " recorded today as ", " (see letter) ",
]
AROUND = ["{}", "[{}]", "({})", "Seen today. {}, ok", "<b>{}", "**{} today", "a {}.", "x\n{}\nWell"]
NO_REAL_DAY = ["86-29-84", "45/13/48", "73/62/8330", "73-62-8330", "2048-73-62", "45-13-1948"]


@pytest.mark.parametrize("word", WORDS)
def test_a_number_shaped_like_a_date_is_hidden_however_it_is_named(word: str) -> None:
    survived = []
    for (j, join), (n, number) in itertools.product(enumerate(JOINS), enumerate(NO_REAL_DAY)):
        text = AROUND[(j + n) % len(AROUND)].format(f"{word}{join}{number}")
        if re.search(r"\d", out := scrub_pii(text)):
            survived.append((text, out))
    assert survived == []


@pytest.mark.parametrize("text", [
    "score 32/13/1948 noted", "score 1948-13-40 noted", "73-62-8330", "She gave 73-62-8330 and 73-62-8331.",
    "2020 Hospital number- 2004 March 19 45 kg", "2020 account = 1958 Aug 16g", "2020 Chart no  1979 Aug 8 ml",
    "2020 patient ID -1998 Jan 15 g",
])
def test_an_unnamed_or_year_first_date_shape_is_hidden(text: str) -> None:
    kept = {"45", "2020"}
    assert set(re.findall(r"\d+", scrub_pii(text))) <= kept


@pytest.mark.parametrize("text", ["[Hosp no] 4471882", "[Chart no] 1990 March 26", "account] 1982, March 11th", "[Ref no] 73/62/8330"])
def test_a_label_closed_by_a_bracket_still_names_its_number(text: str) -> None:
    assert not re.search(r"\d", scrub_pii(text))


@pytest.mark.parametrize("text", ["NHS 2019 March secondary prevention", "Cell. 2015 May 21;161(5):1012", "HR 0.84-0.95"])
def test_a_word_is_not_cut_and_a_citation_or_interval_stays(text: str) -> None:
    assert scrub_pii(text) == text


#: Labels, and names that are also medical or everyday words: a gap or a bar names them as a colon does.
PERSON_LABELS = [
    "Patient Name", "Name", "Full name", "Surname", "First name", "Forename", "Patient", "Next of kin", "GP", "Consultant",
    "Carer", "Mother", "Emergency contact",
]
PEOPLE = ["Parkinson", "May Heart", "Rose Block", "O'Brien", "OKAFOR", "Harold Okafor", "Pain, Priya", "John van der Berg"]
GAPS = ["  ", "    ", ": ", ":  ", " | ", " = "]
AFTER_A_NAME = ["", "    DOB    12/03/1948", "\nMRN  4471882", "\nFeels well."]


def _left(text: str, *values: str) -> list[str]:
    """The words and digits of `values` still in the scrubbed text."""
    out = re.sub(r"\[[A-Z_]+\]", " ", scrub_pii(text))
    return [part for value in values for part in re.findall(r"[^\W_]{2,}", value) if re.search(rf"\b{part}\b", out)]


@pytest.mark.parametrize("label", PERSON_LABELS)
def test_a_name_after_a_label_is_hidden_however_it_is_joined(label: str) -> None:
    survived = []
    for (g, gap), (n, name), before in itertools.product(enumerate(GAPS), enumerate(PEOPLE), ("", "Seen today. ")):
        text = f"{before}{label}{gap}{name}{AFTER_A_NAME[(g + n) % len(AFTER_A_NAME)]}"
        if _left(text, name, "4471882", "12/03/1948"):
            survived.append((text, scrub_pii(text)))
    assert survived == []


@pytest.mark.parametrize("label", PERSON_LABELS)
def test_two_people_on_one_line_are_both_hidden(label: str) -> None:
    survived = []
    for name, joined, colon in itertools.product(
        ["Mary Bell", "Siobhan O'Brien", "John van der Berg"], [" ", "  ", "\t", " - ", " | ", " (", ": "], [": ", " = ", ":"]
    ):
        text = f"{name}{joined}{label}{colon}Harold Okafor{')' if '(' in joined else ''}"
        if _left(text, name, "Harold Okafor"):
            survived.append((text, scrub_pii(text)))
    assert survived == []


@pytest.mark.parametrize("label", ["Patient Name", "Consultant", "Surname", "Full name"])
def test_two_people_and_no_colon_are_both_hidden(label: str) -> None:
    """The second name has other capitalised words after it, so its end is not known."""
    survived = []
    for left, name, words in itertools.product(
        ["Seen by Rich Fears", "Ward 30 GP: H Khan"], ["Dawn Butler", "Ivy Rice", "Harold Okafor"],
        [" Stroke Unit 21/03/2024", " Hosp No: 6974706701", " Memory Clinic", " Heart Failure"],
    ):
        text = f"{left} {label} {name}{words}"
        if _left(text, left.split()[-1], name):
            survived.append((text, scrub_pii(text)))
    assert survived == []


@pytest.mark.parametrize("label", ["Patient", "GP", "Next of Kin", "Mother"])
def test_a_name_before_an_empty_field_and_a_person_label_is_hidden(label: str) -> None:
    """Known limit, the same in 6506ebdd: a one-word field after a space (`Mary Bell NHS patient`) shows the name."""
    survived = []
    fields = [" Contact Number", *(f"-{w}" for w in ("Contact Number", "NHS", "hospital", "clinic", "ward", "phone", "MRN"))]
    for name, field, rest in itertools.product(
        ["Mary Bell", "John van der Berg", "Siobhan O'Brien"], fields, ["", " Peter Bishop", ": Peter Bishop", " since 2019"]
    ):
        text = f"{name}{field} {label}{rest}"
        if _left(text, name, "Peter Bishop"):
            survived.append((text, scrub_pii(text)))
    assert survived == []


@pytest.mark.parametrize("label", ["Patient's name", "Mother's maiden name", "Mother\u2019s maiden name", "GP's name", "PATIENT'S NAME"])
def test_a_name_before_a_possessive_label_is_hidden(label: str) -> None:
    for name in ("Smith, Ada", "Mary Bell"):
        assert not _left(f"{name}  {label} is Peter Bishop", name)
        assert not _left(f"{name}  {label}: Peter Bishop", name, "Peter Bishop")


@pytest.mark.parametrize("text", [
    "Alzheimer Disease hospital patient", "Vascular Dementia clinic patient review", "Heart Failure NHS patient",
    "Can a hospital patient take aspirin?", "Is Donepezil NHS patient guidance available?",
])
def test_a_condition_before_an_empty_field_and_a_person_label_is_kept(text: str) -> None:
    assert scrub_pii(text) == text


def test_a_short_record_number_with_a_value_before_its_label_is_hidden() -> None:
    for text in ("12-Mar-1948 MRN 44 71", "4471882 Patient ID 44 71"):
        assert not re.search(r"\d", scrub_pii(text))


@pytest.mark.parametrize("text", [
    "Sian Fears\t16.03.1945\t40390 35533\theart failure", "Mary Bell 12 03 1948 44 71 882", "Bell 12.03.1948 4471",
    "Smith, Ada 495 068 12 03 1948", "Pt H Boyle 053-747-2 1987/05/02 Bell", "MARY BELL 00-210112 12/Mar/1948",
    "12.03.1948 98765-43210", "17:00 Olga Rivers 02 03 1966 8534/93 ?TIA", "Kwame Sharp 04.09.2005 81/87371 follow up",
    "12/03/1927 05 09 1944 3455 08004 167649", "Art Long 1988/08/04 735.382.74 AF", "Art Long 1988.08.04 735.382.74",
    "050.513.06 24 07 1987", "03-131623 03 06 1946", "04 01 42 03.04.1957", "1966/03/09 06.02.43 58/25726",
])
def test_a_number_beside_a_date_goes_with_it(text: str) -> None:
    """The release before read the date and the number as one telephone number; the date alone must not go instead."""
    left = re.findall(r"\d+", re.sub(r"^\d\d:\d\d|\[[A-Z_]+\]", " ", scrub_pii(text)))
    assert left in ([], ["35533"], ["882"], ["495"])


@pytest.mark.parametrize("text", [
    "Born 08.11.1965 26 March 1983 seen", "01.02.2024 12/03/2024", "01.02.2024 12.03.2024", "01 02 2024 12 03 2024",
    "01.02.2024 5.3.24", "01.02.2024 12 Mar 2024 clinic", "12.03.1948 01632 960001", "1948/03/12 07700 900123",
])
def test_a_date_beside_another_date_or_a_telephone_number_leaves_no_part(text: str) -> None:
    assert not re.search(r"\d|March|Mar ", scrub_pii(text))


@pytest.mark.parametrize("text", [
    "Home visit at 1430 22b High St", "Fall at 14 30 22b Elm Rd, ambulance called", "Grace Ma\t1948\t12b Oak Rd\tLeeds",
    "Will Ng 1971 50a Elm Rd EC1A 1BB", "My daughter Mary Ng 1971 50a Elm Rd Leeds", "ab 12 34 56c Elm Rd",
    "Mary Bell 12.03.1948 High St", "Mary Bell 12 03 1948 Mill Rd, Leeds", "Mary Bell 1948/03/12 Mill Ln",
    "MARY BELL 12.03.1948 HIGH STREET LEEDS", "Kwame Sharp 04.09.2005 81 High St", "12.03.1948 22b High St.",
    "12-Mar-1948 HIGH ST", "0044 7700 900123 3 Church Ln", "0044 7700 900123\t32b Church Ln", "+44 7700 900123 3 Church Ln",
])
def test_a_street_after_a_date_a_time_or_a_telephone_number_is_hidden(text: str) -> None:
    """The number a street follows may be read as part of the date, a National Insurance number or the telephone number first."""
    assert not re.search(r"(?i)\d|\b(?:high|elm|oak|mill|church|mary ng|street|st|rd|ln)\b", scrub_pii(text))


@pytest.mark.parametrize("text", [
    "ECG 21.03.2024 Inferior ST elevation", "21.03.2024 New ST depression in V4", "21.03.2024 Lateral ST-T changes",
    "21/03/2024 Stroke Unit close to home",
])
def test_a_heart_tracing_after_a_date_is_not_a_street(text: str) -> None:
    assert scrub_pii(text) == re.sub(r"\d\d[./]\d\d[./]\d{4}", "[DOB]", text)


@pytest.mark.parametrize("text", [
    "Seen 12.03.2024 BP 120/80, Na 138", "Review 05.06.2023 aspirin 75 mg", "12 03 2024 120/80 mmHg", "12.03.2024 28 days",
    "21/03/2024 28/30",
])
def test_a_medical_number_near_a_date_is_kept(text: str) -> None:
    """Not every one: a result straight after a dotted or spaced date goes with it where the digits add up to a
    telephone number (`01.02.2024 120/80`, `Na 02.03.2024 138`), most of it already in the release before."""
    date = re.compile(r"\d\d[. /]\d\d[. /]\d{4}")
    assert scrub_pii(text) == date.sub("[DOB]", text)


def _pieces(text: str) -> Counter[str]:
    return Counter(re.findall(r"[^\W\d_]{2,}|\d+", re.sub(r"\[[A-Z_]+\]", " ", text)))


def test_no_random_composition_shows_more_than_the_release_before_did() -> None:
    """Labels, names, numbers and ordinary words in random order: a fixed sample of the sweeps of 2026-12-23.

    Each row is a text, the pieces of its (invented) identifiers, and how many of each the scrubber of 6506ebdd left.
    """
    rows = json.loads(Path(__file__).with_name("pii_compositions.json").read_text(encoding="utf-8"))
    survived = []
    for text, identifiers, left in rows:
        seen = _pieces(scrub_pii(text))
        if any(seen[piece] > left.get(piece, 0) for piece in identifiers):
            survived.append((text, scrub_pii(text)))
    assert len(rows) > 1000
    assert survived == []


@pytest.mark.parametrize("label", ["Patient", "Patient Name", "Surname", "GP"])
def test_a_name_before_its_label_in_a_row_with_bars_is_hidden(label: str) -> None:
    survived = []
    for name, joined, rest in itertools.product(
        ["MARY BELL", "Harold Okafor", "Siobhan O'Brien", "John van der Berg", "Pain, Priya"],
        [" | ", ": ", "  ", "\t"],
        ["943 476 5919 | NHS number", "4471882 | MRN", "12/03/1948 | DOB"],
    ):
        text = f"{name}{joined}{label} | {rest}"
        if _left(text, name, rest.split(" | ")[0]):
            survived.append((text, scrub_pii(text)))
    assert survived == []


@pytest.mark.parametrize("text", [
    "Patient Name\nMRN\nDate of birth\nHarold Okafor\n4471882\n12/03/1948", "Patient:\nPain, Priya\nDOB:\n12/03/1948",
    "Surname  Parkinson\nFirst name  May\nDOB  12/03/1948\nMRN  4471882", "Patient  4471882  DOB  12/03/1948", "Patient  RGT/72209/B",
])
def test_a_form_with_its_labels_stacked_or_spaced_shows_no_value(text: str) -> None:
    assert _left(text, "Parkinson", "May", "Harold Okafor", "Priya", "4471882", "12/03/1948", "RGT/72209/B") == []


@pytest.mark.parametrize("text", [
    "Patient  has dementia", "The patient  takes donepezil", "Is my mother  at risk of stroke?", "GP  referral for memory loss",
    "Memory clinic | Patient | has dementia",
])
def test_a_sentence_with_a_double_space_is_not_a_form(text: str) -> None:
    assert scrub_pii(text) == text


NAMES = ["Harold Okafor", "John Parkinson", "Parkinson", "Mary Bell", "Esme Block", "Ada Graves", "Okafor", "May Block",
         "Priya Alzheimer", "Harold Nkemdirim"]
RECORDS, BIRTHS = ["4471882", "RGT/44219/B", "44 71 882"], ["12/03/1948", "12 03 48", "14 07 51", "3 May 1951"]
PHONES, NHS = ["01632 960001", "98765-43210", "+44 7700 900123"], ["943 476 5919", "48577 73456", "9434765919"]
#: The header, which cell is the name, and the values of the other cells.
TABLES = [
    (["Name", "MRN"], 0, [RECORDS]),
    (["Patient Name", "Date of Birth"], 0, [BIRTHS]),
    (["Name", "DOB", "Phone"], 0, [BIRTHS, PHONES]),
    (["Patient", "NHS number"], 0, [NHS]),
    (["MRN", "Name"], 1, [RECORDS]),
]
MEDICAL = {2: ["Blood pressure", "120/80"], 3: ["Warfarin", "INR 2.4", "daily"]}


def _row(name: str, at: int, others: list[str]) -> list[str]:
    return [*others[:at], name, *others[at:]]


@pytest.mark.parametrize("case", ["first", "later", "blank", "dash", "after a medical row"])
@pytest.mark.parametrize("join", [" | ", "\t", ",", ", ", ";", "  ", "    ", " / ", " - "])
def test_no_patient_row_of_a_table_is_visible(join: str, case: str) -> None:
    if case == "blank" and not join.strip(" "):
        pytest.skip("a blank cell between spaces is no cell")
    survived = []
    for (header, at, values), (n, name) in itertools.product(TABLES, enumerate(NAMES)):
        full = lambda who, k: _row(who, at, [column[k % len(column)] for column in values])  # noqa: E731
        above = {
            "first": [],
            "after a medical row": [full("Harold Okafor", 0), MEDICAL[len(header)]],
        }.get(case, [full("Harold Okafor", 0)])
        filler = {"blank": "", "dash": "-"}.get(case)
        row = full(name, n) if filler is None else _row(name, at, [filler] * len(values))
        text = "\n".join(join.join(line) for line in [header, *above, row, full(NAMES[(n + 3) % 10], n + 1)])
        lines = scrub_pii(text).split("\n")
        rows = [line for k, line in enumerate(lines) if k and not (case == "after a medical row" and k == 2)]
        if any(re.search(r"[^\W_]", re.sub(r"\[[A-Z_]+\]", "", line)) for line in rows):
            survived.append((text, lines))
    assert survived == []


@pytest.mark.parametrize(("text", "expected"), [
    ("0044 7700 900123 3 Church Ln", "[PHONE] [ADDRESS]"), ("+44 7700 900123 3 Church Ln, Leeds", "[PHONE] [ADDRESS], Leeds"),
    ("DOB 12.03.1948 22b High St today", "DOB [DOB] [ADDRESS] today"), ("Seen 12-Mar-1948 HIGH ST", "Seen [DOB] [ADDRESS]"),
])
def test_a_street_and_the_date_or_number_before_it_each_keep_their_name(text: str, expected: str) -> None:
    result = scrub_with_report(text)
    assert result.text == expected
    assert [r.value for r in result.removals] == [text[r.start:r.end] for r in result.removals]
    assert [f"[{r.kind}]" for r in result.removals] == re.findall(r"\[[A-Z]+\]", expected)
