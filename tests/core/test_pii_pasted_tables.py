"""Owner, 2026-12-23 (A27): a pasted table's data row is hidden whole unless every value in it was matched.

`Patient Name: NHS Number: Date of Birth: MRN:` over `Harold Nkemdirim 943 476 5919 12/03/1948 RGT/44219/B` kept the
name and the record number, because single spaces say nothing about where a cell ends. A line that is nothing but two
or more identifier labels says what the next line is, so whatever is left of that line goes. Every identifier here is
invented.
"""
from __future__ import annotations

import itertools
import re

import pytest

from mao.core.pii_scrubber import scrub_pii

LABELS = ["Patient Name", "NHS Number", "Date of Birth", "MRN", "Postcode", "Telephone", "Passport no"]
PEOPLE = [
    ["Harold Nkemdirim", "943 476 5919", "12/03/1948", "RGT/44219/B", "LS9 7TF", "020 7946 0958", "AB 12 345 6789"],
    ["Fiona MacDonald", "4857773456", "12 March 1948", "LDS9931C", "SW1A 1AA", "07700 900123", "533380006"],
    ["Maria Gonzalez Perez", "485 777 3456", "1948-03-12", "004512399", "M1 1AE", "0113 496 0231", "925665416"],
]
JOINS = [" ", "  ", "\t", " | ", ", ", ": "]
NOTES = ["MMSE 22/30 and Hb 131", "Donepezil 10 mg started in March", "What does normal pressure hydrocephalus mean?"]
COLUMNS = [c for n in (2, 3, 4) for c in itertools.combinations(range(7), n)] + [tuple(range(7)), (3, 0), (2, 1, 0), (5, 3, 0)]


def test_the_row_under_a_header_is_hidden_and_the_medical_lines_after_it_are_not() -> None:
    header = "Patient Name: NHS Number: Date of Birth: MRN:"
    out = scrub_pii(f"{header}\nHarold Nkemdirim 943 476 5919 12/03/1948 RGT/44219/B\n" + "\n".join(NOTES))
    lines = out.split("\n")
    assert lines[0] == header and lines[2:] == NOTES
    assert re.sub(r"\[[A-Z_]+\]", "", lines[1]).strip() == "", lines[1]
    assert "[NHS]" in lines[1] and "[DOB]" in lines[1], "a value that was matched keeps its own name"


def test_no_part_of_any_row_survives_in_any_table() -> None:
    failed = []
    for columns, join, colon, person in itertools.product(COLUMNS, JOINS, ("", ":"), PEOPLE):
        header = join.join(LABELS[c] + colon for c in columns)
        row = join.join(person[c] for c in columns)
        out = scrub_pii(f"{header}\n{row}\n" + "\n".join(NOTES)).split("\n")
        if out[2:] != NOTES or re.search(r"[A-Za-z0-9]", re.sub(r"\[[A-Z_]+\]", "", out[1])):
            failed.append((header, row, out[:2]))
    assert failed == []


@pytest.mark.parametrize("text", [
    "| Patient Name | MRN |\n|---|---|\n| Harold Nkemdirim | RGT/44219/B |",
    "Patient Name MRN\n\nHarold Nkemdirim RGT/44219/B",
    "Patient Name MRN\r\nHarold Nkemdirim RGT/44219/B",
    "Patient Name: NHS Number:\nDate of Birth: MRN:\nHarold Nkemdirim 943 476 5919\n12/03/1948 RGT/44219/B",
    "Name DOB Ward MRN\nharold nkemdirim 12 03 48 Seacroft RGT/44219/B",
    "Name, NHS Number, DOB\nHarold Nkemdirim, 943 476 5919, 12/03/1948\nFiona Macleod, 485 777 3456, 01/02/1950",
    "| Name | MRN |\n|---|---|\n| Harold Nkemdirim | RGT/44219/B |\n| Fiona Macleod | RGT/44220/C |",
    "Name\tMRN\nHarold Nkemdirim\tRGT/44219/B\nFiona Macleod\tRGT/44220/C",
])
def test_other_ways_to_paste_a_table(text: str) -> None:
    out = scrub_pii(text)
    assert not re.search(r"(?i)harold|nkemdirim|fiona|macleod|44219|RGT|seacroft|\d", out), out


@pytest.mark.parametrize("text", [
    "Patient/Carer\nReports memory loss for two years",
    "Mobile phone\nCan screen use affect memory?",
    "MRN\nMMSE 22/30",
    "Does the NHS offer statins to a patient?\nAnd what about aspirin 75 mg?",
    "Ward Bed\nStroke rehabilitation outcomes",
    "Patient Name: NHS Number:",
])
def test_a_line_that_is_not_a_table_header_hides_nothing(text: str) -> None:
    assert scrub_pii(text) == text


@pytest.mark.parametrize("row", ["Harold Nkemdirim    RGT/44219/B    12/03/1948", "[NAME]    [MRN]    [DOB]"])
def test_a_row_above_its_header_leaves_the_medical_line_below_alone(row: str) -> None:
    out = scrub_pii(f"{row}\nPatient Name:    Hospital Number:    Born:\nFrontal Assessment Battery").split("\n")
    assert out[0] == "[NAME]    [MRN]    [DOB]" and out[2] == "Frontal Assessment Battery"


def test_text_above_a_table_does_not_stand_in_for_its_row() -> None:
    out = scrub_pii("My DOB is 12/03/1948, NHS 943 476 5919:\nPatient Name MRN\nHarold Nkemdirim RGT/44219/B")
    assert not re.search(r"Harold|Nkemdirim|44219", out), out


@pytest.mark.parametrize("join", JOINS)
def test_a_second_pass_changes_nothing(join: str) -> None:
    once = scrub_pii(join.join(LABELS[:4]) + "\n" + join.join(PEOPLE[0][:4]) + "\n" + "\n".join(NOTES))
    assert scrub_pii(once) == once


@pytest.mark.parametrize("line", [
    "Geriatric Depression Scale", "Warfarin INR 2.4", "Donepezil 10 mg once daily", "MMSE 22/30", "Prolonged QTc 520 ms",
    "Vitamin B12 Folate Thyroid", "Bradycardia 48 bpm untreated", "Lasting Power of Attorney", "BRADYCARDIA PRESENT",
])
def test_a_purely_medical_line_under_a_header_is_not_its_row(line: str) -> None:
    """The locked pypdf puts one there (`Name:Medical Record Number:`), and so does an empty form."""
    header = "Patient Name: Medical Record Number:"
    assert scrub_pii(f"{header}\n{line}\nReports low mood") == f"{header}\n{line}\nReports low mood"
    out = scrub_pii(f"{header}\n{line}\nHarold Nkemdirim RGT/44219/B").split("\n")
    assert out[1] == line and not re.search(r"Harold|Nkemdirim|44219", out[2]), out


@pytest.mark.parametrize("row", ["Harold Parkinson RGT/44219/B", "Mary Heart LDS9931C", "Fiona Block 4417", "Harold Nkemdirim"])
def test_a_medical_word_in_a_name_does_not_save_its_row(row: str) -> None:
    out = scrub_pii(f"Patient Name: MRN:\n{row}").split("\n")[1]
    assert not re.search(r"[A-Za-z0-9]", re.sub(r"\[[A-Z_]+\]", "", out)), out


#: Several patients (senior review, 2026-12-23): every row that holds an identifier or a record code is hidden.
PATIENTS = ["Harold Nkemdirim 943 476 5919 RGT/44219/B", "Mary Okafor 485 777 3456 RGT/55120/C",
            "John Bello 450 557 7104 RGT/66231/D"]
AFTER = ["MMSE 22/30", "donepezil 10 mg daily", "Levetiracetam 1000 mg twice daily", "Warfarin INR 2.4 in 2024"]


def _legible(line: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", re.sub(r"\[[A-Z_]+\]", "", line))


@pytest.mark.parametrize("after", AFTER)
@pytest.mark.parametrize("join", JOINS)
def test_every_patient_row_is_hidden_and_the_medical_line_after_them_is_not(join: str, after: str) -> None:
    rows = [re.sub(r" (?=\d{3} |RGT)", lambda m: join, row, count=0) if join != " " else row for row in PATIENTS]
    out = scrub_pii("\n".join([join.join(["Patient Name", "NHS Number", "MRN"]), *rows, after, *NOTES])).split("\n")
    assert [_legible(line) for line in out[1:4]] == ["", "", ""], out
    assert out[4:] == [after, *NOTES]


@pytest.mark.parametrize("rows", [
    ["Harold Nkemdirim RGT/44219/B", "Mary Okafor LDS9931C", "John Bello 66231"],
    ["Harold Parkinson RGT/44219/B", "Mary Heart LDS9931C", "Fiona Block 4417"],
    ["Harold Nkemdirim RGT/44219/B", "Will Wei 1940 976 628", "John Bello 123 456 789"],
])
def test_a_record_code_alone_marks_a_further_row(rows: list[str]) -> None:
    out = scrub_pii("\n".join(["Patient Name MRN", *rows, "MMSE 22/30"])).split("\n")
    assert [_legible(line) for line in out[1:4]] == ["", "", ""] and out[4] == "MMSE 22/30", out


@pytest.mark.parametrize("line", ["Hb 131 128 125", "Warfarin INR 2.4 in 2024", "Seen in 2024 and 2025", "Serum sodium 138 140 139"])
def test_readings_and_years_under_the_patients_are_not_a_row(line: str) -> None:
    out = scrub_pii(f"Patient Name MRN\nHarold Nkemdirim RGT/44219/B\n{line}").split("\n")
    assert _legible(out[1]) == "" and out[2] == line, out


def test_a_medical_table_under_the_patients_is_kept() -> None:
    text = "| Name | MRN |\n|---|---|\n| Harold Nkemdirim | RGT/44219/B |\n| MMSE | 22/30 |\n| Hb | 131 |"
    assert scrub_pii(text).split("\n")[3:] == ["| MMSE | 22/30 |", "| Hb | 131 |"]


def test_a_question_after_a_blank_line_is_not_a_row() -> None:
    out = scrub_pii("Patient Name MRN\nHarold Nkemdirim RGT/44219/B\n\nDoes aspirin help? I was born 12/03/1948")
    assert out.split("\n")[3] == "Does aspirin help? I was born [DOB]"


def test_double_spaced_rows_are_all_hidden() -> None:
    out = scrub_pii("\n\n".join(["Patient Name NHS Number MRN", *PATIENTS, "MMSE 22/30"])).split("\n\n")
    assert [_legible(line) for line in out[1:4]] == ["", "", ""] and out[4] == "MMSE 22/30", out


def test_several_rows_are_stable_on_a_second_pass() -> None:
    once = scrub_pii("\n".join(["Patient Name NHS Number MRN", *PATIENTS, "MMSE 22/30", *NOTES]))
    assert scrub_pii(once) == once


# --- the second review's findings, 2026-12-23 ---

@pytest.mark.parametrize(("header", "row"), [
    ("Patient Name, Date of Birth, Phone Number", "Harold Nkemdirim, 12/03/1948, 07700 900123"),
    ("Patient Name\tMobile number", "Harold Nkemdirim\t98765-43210"),
    ("Name  Phone No", "Harold Nkemdirim  98765-43210"),
    ("Name  Tel. No.", "Harold Nkemdirim  98765-43210"),
    ("Name Telephone number", "Harold Nkemdirim 98765-43210"),
    ("Name | DOB (dd/mm/yyyy) | Phone (home)", "Harold Nkemdirim | 12/03/1948 | 98765-43210"),
    ("Name | NHS Number (10 digits)", "Harold Nkemdirim | 48577 73456"),
])
def test_a_label_with_number_or_a_hint_after_it_is_still_a_header(header: str, row: str) -> None:
    out = scrub_pii(f"{header}\n{row}\nMMSE 22/30").split("\n")
    assert out[0] == header and _legible(out[1]) == "" and out[2] == "MMSE 22/30", out


@pytest.mark.parametrize(("header", "rows"), [
    ("Name | DOB | NHS", ["Ali Khan | 12/03/1948 | 943 476 5919", "Bob Roe |  | 401 023 2137", "Mei Lin | 01/02/1950 | 485 777 3456"]),
    ("Name | DOB | NHS", ["Ali Khan | 12/03/1948 | 943 476 5919", "Bob Roe |  | ", "Mei Lin | 01/02/1950 | 485 777 3456"]),
    ("| Name | DOB | NHS |", ["| Ali Khan | 12/03/1948 | 943 476 5919 |", "| Bob Roe | | |", "| Mei Lin | | |"]),
    ("Name\tDOB\tMRN", ["Ali Khan\t12/03/1948\tRGT/44219/B", "Bob Roe\t\t", "Mei Lin\t\tRGT/44220/C"]),
    ("Name,DOB,MRN", ["Ali Khan,12/03/1948,RGT/44219/B", "Mei Lin,01/02/1950,RGT/44220/C", "Bo Roe,,RGT/44221/C"]),
    ("Name,DOB,MRN", ["Ali Khan,12/03/1948,RGT/44219/B", "Jo Fox,,", "Su Lee,,LDS9931C"]),
    ("Name, DOB, MRN", ["Ali Khan, 12/03/1948, RGT/44219/B", "Jo Fox, , ", "Su Lee, , LDS9931C"]),
    ("Surname,DOB,MRN", ["Ali Khan,12/03/1948,RGT/44219/B", "Will MacDonald,,", "Harold Parkinson,,"]),
    ("Name | Phone", ["Ali Khan | 98765-43210", "Will Bello | ", "Mary Heart | "]),
    ("Name;DOB;MRN", ["Ali Khan;12/03/1948;RGT/44219/B", "Jo Fox;;", "Su Lee;;LDS9931C"]),
])
def test_a_row_with_a_blank_cell_does_not_end_the_table(header: str, rows: list[str]) -> None:
    out = scrub_pii("\n".join([header, *rows, "MMSE 22/30"])).split("\n")
    assert [_legible(line) for line in out[1 : len(rows) + 1]] == [""] * len(rows) and out[-1] == "MMSE 22/30", out


@pytest.mark.parametrize(("cell", "kept"), [("Donepezil | 10 mg daily", "Donepezil | 10 mg daily"), ("MMSE | 22/30", "MMSE | 22/30")])
def test_a_row_that_reads_as_medical_does_not_end_a_table_with_delimiters(cell: str, kept: str) -> None:
    rows = ["Ali Khan | RGT/44219/B", cell, "Hb | 131", "Mei Lin | RGT/44220/C", "Bob Roe | "]
    out = scrub_pii("\n".join(["Name | MRN", *rows, "MMSE 22/30"])).split("\n")
    assert out[2:4] == [kept, "Hb | 131"] and out[6] == "MMSE 22/30", out
    assert [_legible(out[n]) for n in (1, 4, 5)] == ["", "", ""], out


def test_a_medical_row_with_a_blank_cell_is_kept() -> None:
    text = "| Name | MRN |\n|---|---|\n| Harold Nkemdirim | RGT/44219/B |\n| Geriatric Depression Scale | |\n| Hb | 131 |"
    assert scrub_pii(text).split("\n")[3:] == ["| Geriatric Depression Scale | |", "| Hb | 131 |"]


def test_a_line_between_the_header_and_its_row_does_not_save_the_row() -> None:
    out = scrub_pii("Name: Phone:\nReports low mood\nAli Khan 98765-43210").split("\n")
    assert _legible(out[2]) == "", out


# --- the re-check's findings and the owner's rulings on them, 2026-12-23 ---

@pytest.mark.parametrize("row", ["Mary Okafor 66231.", "Mary Okafor No.66231", "Mary Okafor 66231. Ward 4"])
def test_a_full_stop_beside_a_record_number_does_not_save_its_row(row: str) -> None:
    out = scrub_pii(f"Patient Name MRN\nHarold Nkemdirim RGT/44219/B\n{row}\nJohn Bello RGT/66231/D\nMMSE 22/30").split("\n")
    assert [_legible(line) for line in out[1:4]] == ["", "", ""] and out[4] == "MMSE 22/30", out


@pytest.mark.parametrize("blank", [".", "-", "--", "?", ""])
@pytest.mark.parametrize("name", ["Sean Parkinson", "Will Bello", "Will O'Brien", "Will Parkinson"])
def test_a_cell_with_only_punctuation_is_a_blank_cell(name: str, blank: str) -> None:
    out = scrub_pii(f"Surname\tPhone\nAli Khan\t98765-43210\n{name}\t{blank}\nMMSE 22/30").split("\n")
    assert _legible(out[2]) == "" and out[3] == "MMSE 22/30", out


@pytest.mark.parametrize("filler", ["none", "unknown", "n/a", "Ward 4", "412", ""])
@pytest.mark.parametrize("name", ["Harold Parkinson", "Esme Parkinson", "Will Parkinson", "May Block", "J Heart"])
@pytest.mark.parametrize("join", ["\t", " | ", ";", "   "])
def test_a_medical_surname_does_not_save_a_row_with_the_tables_columns(join: str, name: str, filler: str) -> None:
    if join == "   " and not filler:
        pytest.skip("no second column is left")
    rows = [f"Ali Khan{join}RGT/44219/B", f"MMSE{join}22/30", f"{name}{join}{filler}"]
    out = scrub_pii("\n".join([f"Name{join}MRN", *rows, "MMSE 22/30"])).split("\n")
    assert out[2] == f"MMSE{join}22/30" and _legible(out[3]) == "" and out[4] == "MMSE 22/30", out


def test_one_medical_word_and_a_blank_cell_reads_as_a_surname() -> None:
    """Owner, 2026-12-23: `Depression | ` and `Parkinson | ` read the same, so both are hidden, and the rows after them."""
    out = scrub_pii("Name | MRN\nAli Khan | RGT/44219/B\nDepression |  \nMei Lin | RGT/44220/C\nMMSE 22/30").split("\n")
    assert [_legible(line) for line in out[1:4]] == ["", "", ""] and out[4] == "MMSE 22/30", out


def test_a_decimal_under_the_patients_is_not_a_record_number() -> None:
    out = scrub_pii("Patient Name MRN\nHarold Nkemdirim RGT/44219/B\nD-dimer 1234.5").split("\n")
    assert out[2] == "D-dimer 1234.5"


def test_a_blank_line_between_rows_with_delimiters_does_not_end_the_table() -> None:
    out = scrub_pii("Name\tMRN\nAli Khan\tRGT/44219/B\n\nMei Lin\tRGT/44220/C\nMMSE 22/30").split("\n")
    assert _legible(out[1]) == _legible(out[3]) == "" and out[4] == "MMSE 22/30", out


def test_a_line_with_a_long_number_straight_under_the_patients_is_hidden() -> None:
    """Owner, 2026-12-23: accepted. A number of four digits or more there is read as a record number."""
    out = scrub_pii("Patient Name MRN\nHarold Nkemdirim RGT/44219/B\nDoes walking 5000 steps a day help?").split("\n")
    assert _legible(out[2]) == "", out
