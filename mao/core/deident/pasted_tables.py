"""The data row of a pasted table, hidden whole (owner, 2026-12-23; OPEN_ISSUES A27).

    Patient Name: NHS Number: Date of Birth: MRN:
    Harold Nkemdirim 943 476 5919 12/03/1948 RGT/44219/B

With single spaces nothing says where one cell ends, so the name and the record
number matched no rule and stayed. But a line that is nothing except two or more
identifier labels says what the line under it is, unless the row stands ABOVE it:
a line already matched completely, or one laid out in the header's columns. So
this fails closed: whatever the matchers left of that row is hidden. A value they did match keeps its own
placeholder, and a row they matched completely is unchanged. The lines after it
are rows too, one patient each, while they hold an identifier or a record code or
keep the header's columns, blank cells counted, without being medical; the first that does not ends the
table, and so does a blank line unless the table is double-spaced or the columns
go on after it. A medical row with the header's columns is kept without ending it.

A line that is purely medical (`Warfarin INR 2.4`) is not a row: nothing in it was
matched, no word of it looks like a code, and the clinical lexicon knows it. The
row may then be the line after it, when that one shows an identifier. Not under
labels with nothing between them (`Name:MRN:`): only the PDF reader writes those,
uploads are off, and that layout belongs to the PDF work (A27).

The header must hold nothing but labels this package registers, each with its
`number` or bracketed hint (`Tel. No.`, `DOB (dd/mm/yyyy)`), so an unknown
column (`Age`) means it is not recognised. Two bare words for people
(`Patient/Carer`) are a heading in ordinary notes, not a table, unless punctuated
as fields.
"""
from __future__ import annotations

import re
from collections.abc import Iterator

from mao.core.deident.fields import FieldType, find_labels, is_ambiguous_person_label
from mao.core.deident.text import split_lines
from mao.core.deident.values import is_clinical_phrase, person_evidence
from mao.core.deident.labelled_numbers import whole_date

__all__ = ["hidden_cells"]

_DOCUMENTS = re.compile(
    r"\b(?:(?P<PASSPORT>passport)|(?P<DRIVING_LICENCE>driv(?:ing|er['’]?s?)[ \t]+licen[cs]e))"
    r"(?:[ \t]+(?:number|no\.?|#))?(?![A-Za-z0-9])",
    re.IGNORECASE,
)
#: What a header may add to a label it registers.
_LABEL_TAIL = re.compile(r"\.?(?:[ \t]*(?:(?:numbers?|nos?\.?)(?![A-Za-z0-9])|#|\([^()\n]{1,30}\)))+", re.IGNORECASE)
_WORDY = re.compile(r"[^\W_]")
#: Output of an earlier pass: nothing legible is left in it.
_PLACEHOLDER = re.compile(r"\[[A-Z_]+\]")
#: `Mobile phone`, `Email address`, `GP name`: one label written as two words.
_ONE_LABEL = frozenset({("mobile", "phone"), ("mobile", "telephone"), ("cell", "phone"), ("email", "address"),
                        ("e-mail", "address"), ("gp", "name"), ("consultant", "name"), ("doctor", "name")})
#: Kinds a value may carry when only its shape was known.
_SAME = {"NHS_ID": "NHS"}
_UNIT = r"(?:mg|mcg|µg|ug|ng|pg|g|kg|ml|l|dl|mmol|nmol|umol|iu|units?|ms|bpm|hz|kcal|days?|weeks?|months?|years?)"
#: A record code (`RGT/44219/B`, `LDS9931C`) or a number of four or more digits;
#: not `B12`, `22/30`, `520ms` or `1000 mg`.
_CODE = re.compile(
    rf"(?<!\d)(?<!\d\.)\d{{4,}}(?!\d|\.\d)(?![ ]?{_UNIT}(?![a-z]))"
    rf"|(?<![A-Za-z0-9/\-])(?!\d+{_UNIT}(?![a-z]))(?=[A-Za-z0-9/\-]*[A-Za-z])"
    r"(?:[A-Za-z/\-]*\d){3}[A-Za-z0-9/\-]*",
    re.IGNORECASE,
)
_A_YEAR = re.compile(r"(?:19|20)\d{2}")
#: `1940 976 628` is a number that starts like a year, and two words before three
#: groups are a name and its number; `Hb 131 128 125` has one word.
_YEAR_LED = re.compile(r"(?<![\d.])(?:19|20)\d{2}[ \-]\d{3}[ \-]\d{3,4}(?![\d.])")
_NAMED_GROUPS = re.compile(r"(?<![^\W\d_])[^\W\d_]{2,40}[ \t]+[^\W\d_][^\W\d_'’\-]{0,40}[^\W\d_][^\w\n]{1,4}\d{2,4}(?:[ \-]\d{2,4}){2,}(?![\d./])")
_RUN_TOGETHER = re.compile(r"[:：][^\W\d_]")
_WORD = re.compile(r"[^\W_]+")
_COLUMN_EDGE = re.compile(r"[ ]*[|\t][ \t]*|[ ]{2,}")
#: Given names the name list leaves out because they are words: `Will Parkinson`, `May Block`.
_FILLER = re.compile(r"\W+|none|nil|unknown|not known|n/?a|pending|tb[ac]", re.IGNORECASE)
_NUMBERS = frozenset({"NHS", "PHONE", "ID_NUMBER", "MRN", "ACCOUNT", "SSN", "PASSPORT", "DRIVING_LICENCE"})
_ONLY_DIGITS = re.compile(r"\d[\d \t./\-]*")
_ALSO_WORDS = frozenset({"will", "may"})
_UNNAMED = "ID_NUMBER"


def hidden_cells(text: str, removed: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    """What is still legible of each data row under a header row, as (start, end, kind)."""
    hidden: list[tuple[int, int, str]] = []
    headers: list[tuple[list[str], str, bool]] = []  # its kinds, its line, its labels stand apart
    row_of: tuple[list[str], str] | None = None  # its kinds, its header line
    above: tuple[int, int] | None = None
    waited = False  # a medical line has already stood between this header and its row
    blank = double_spaced = interrupted = False
    for start, end in _lines(text):
        line = text[start:end]
        if not _WORDY.search(line):
            blank = blank or not line.strip()
            continue  # blank, or the rule under a markdown header
        after_blank, blank = blank, False
        header = _header(line)
        if header is not None:
            if above is not None and _is_row_above(text, above, _columns(line), removed):
                hidden += _left_legible(text, *above, removed, header)
                row_of = (header, line)
            else:
                headers.append((header, line, not _RUN_TOGETHER.search(line)))
                row_of = None
            above, waited = None, False
            continue
        if headers:
            identifies = _identifies(text, start, end, removed)
            if not identifies and not _names_somebody(line, headers[0][1]) and (waited or _is_medical(line)):
                waited = not waited and headers[0][2]
                headers = headers if waited else []
                continue
            waited = False
        above = None if headers or row_of is not None else (start, end)
        if headers:
            row_of, double_spaced = headers.pop(0)[:2], after_blank
            interrupted = False
        elif row_of is None or (after_blank and not double_spaced and not _same_columns(line, row_of[1])
                                 and not _two_columns_matched(row_of[0], start, end, removed)):
            row_of, above = None, (start, end)
            continue
        elif not _shows_an_identifier(text, start, end, removed, row_of[1]) and not _keeps_the_columns(line, row_of[1], interrupted):
            # A medical row with the header's columns is kept, and the patients after it are still rows.
            interrupted = _same_columns(line, row_of[1])
            if not interrupted:
                row_of, above = None, (start, end)
            continue
        if _starts_with_a_label(line):
            continue  # `NHS Number: 943 476 5919` is a field of its own, not a row of cells
        hidden += _left_legible(text, start, end, removed, row_of[0])
    return hidden


def _lines(text: str) -> Iterator[tuple[int, int]]:
    position = 0
    for content, terminator in zip(*split_lines(text), strict=True):
        yield position, position + len(content)
        position += len(content) + len(terminator)


def _header(line: str) -> list[str] | None:
    """The identifier columns of a line that is two or more labels and nothing else."""
    found = [(m.start(), m.end(), str(m.lastgroup)) for m in _DOCUMENTS.finditer(line)]
    rest = _DOCUMENTS.sub(lambda m: " " * len(m.group()), line)
    if not found and any(character.isdigit() for character in _LABEL_TAIL.sub("", rest)):
        return None
    labels = find_labels(rest)
    found = sorted(found + [(start, _tail_end(line, end), kind.value) for start, end, kind in labels])
    cursor, outside = 0, ""
    for start, end, _ in found:
        outside += line[cursor:start]
        cursor = end
    if _WORDY.search(outside + line[cursor:]):
        return None
    kinds: list[str] = []
    people = 0
    for index, (start, end, kind) in enumerate(found):
        word = " ".join(line[start:end].lower().split())
        if index:
            before, gap = found[index - 1], line[found[index - 1][1] : start]
            if gap == " " and (" ".join(line[before[0] : before[1]].lower().split()), word) in _ONE_LABEL:
                continue
        if kind != FieldType.STRUCTURAL.value:
            kinds.append(kind)
            people += is_ambiguous_person_label(word) and line[end : end + 2].strip()[:1] not in {":", "：", "|"}
    return kinds if len(kinds) >= 2 and people < len(kinds) else None


def _tail_end(line: str, end: int) -> int:
    tail = _LABEL_TAIL.match(line, end)
    return tail.end() if tail is not None else end


def _starts_with_a_label(line: str) -> bool:
    labels = find_labels(line)
    return bool(labels) and not _WORDY.search(line[: labels[0][0]])


def _identifies(text: str, start: int, end: int, removed: list[tuple[int, int, str]]) -> bool:
    return _was_matched(text, start, end, removed) or bool(_CODE.search(text, start, end))


def _was_matched(text: str, start: int, end: int, removed: list[tuple[int, int, str]]) -> bool:
    """Whether a removal, of this pass or an earlier one, is in the line."""
    return any(low < end and high > start for low, high, _ in removed) or bool(_PLACEHOLDER.search(text, start, end))


def _shows_an_identifier(text: str, start: int, end: int, removed: list[tuple[int, int, str]], header: str) -> bool:
    """Whether the line after a data row is one too; a year alone (`INR 2.4 in 2024`) is no record code."""
    if _was_matched(text, start, end, removed):
        return True
    if any(not _A_YEAR.fullmatch(code.group()) for code in _CODE.finditer(text, start, end)):
        return True
    line = text[start:end]
    if _same_columns(line, header) and _is_a_surname_and_fillers(line, header):
        return True
    if _same_columns(line, header) and any(map(_is_a_number_or_date, _COLUMN_EDGE.split(line) + _cells(line, header))):
        return True
    return bool(_YEAR_LED.search(line) or (_NAMED_GROUPS.search(line) and not _is_medical(line)))


def _keeps_the_columns(line: str, header: str, interrupted: bool) -> bool:
    """Whether a line with no identifier is still a row, by its layout: a name whose other cells are blank, say."""
    cells, columns = _cells(line, header), _cells(header, header)
    if len(cells) == len(columns) > 1:
        if not all(_WORDY.search(cell) for cell in cells):
            # `Harold Parkinson |  | `: one medical word does not make a name medical.
            return not _all_medical(line) or any(map(_may_be_a_name, cells))
        if ", " not in header + line and (any(map(_may_be_a_name, cells)) or not (interrupted or _is_medical(line))):
            return True
    if not _columns(line) == _columns(header) > 1:
        return False
    return any(map(_may_be_a_name, _COLUMN_EDGE.split(line))) or not (interrupted or _is_medical(line))


def _names_somebody(line: str, header: str) -> bool:
    """Whether the first line under a header is a row although a word of it is medical: `John Parkinson 12 03 48`."""
    if _same_columns(line, header):
        cells = _COLUMN_EDGE.split(line) + _cells(line, header)
        if any(_may_be_a_name(cell) or _is_a_number_or_date(cell) for cell in cells):
            return True
    words = [(m.group(), m.start(), m.end()) for m in _WORD.finditer(line)]
    letters = [word for word, _, _ in words if not word.isdigit()]
    if len(letters) < 2:
        return False
    named = person_evidence(line, words, strong_only=True) or letters[0].lower() in _ALSO_WORDS
    return named or (_NAMED_GROUPS.search(line) is not None and not _all_medical(" ".join(letters)))


def _is_a_surname_and_fillers(line: str, header: str) -> bool:
    """`Parkinson | -`, `Parkinson,`: one word, and every other cell is blank or says that there is nothing to say."""
    cells = [cell.strip() for cell in _cells(line, header) or _COLUMN_EDGE.split(line.strip())]
    told = [cell for cell in cells if cell and not _FILLER.fullmatch(cell)]
    return len(told) == 1 < len(cells) and told[0].isalpha()


def _two_columns_matched(kinds: list[str], start: int, end: int, removed: list[tuple[int, int, str]]) -> bool:
    """Whether values of two of the header's columns were matched in the line; numbers are often named by guess."""
    there = [kind for low, high, kind in removed if low < end and high > start]
    wanted = list(kinds)
    met = 0
    for kind in there:
        kind = _SAME.get(kind, kind)
        fits = [k for k in wanted if k == kind or (k in _NUMBERS and kind in _NUMBERS)]
        if fits:
            wanted.remove(fits[0])
            met += 1
    return met >= 2


def _is_a_number_or_date(cell: str) -> bool:
    """Whether a cell is nothing but six or more digits in groups, or a date with its month in words."""
    return bool(_ONLY_DIGITS.fullmatch(cell.strip())) and sum(map(str.isdigit, cell)) >= 6 or whole_date(cell.strip())


def _all_medical(words: str) -> bool:
    return all(_is_medical(word.group()) for word in _WORD.finditer(words))


def _may_be_a_name(cell: str) -> bool:
    """Whether a cell could be somebody: a given name, or two words or more that are not all medical (`Esme Parkinson`)."""
    words = [(m.group(), m.start(), m.end()) for m in _WORD.finditer(cell)]
    if len(words) < 2 or any(character.isdigit() for character in cell):
        return False
    if person_evidence(cell, words, strong_only=True) or not _all_medical(cell):
        return True
    return len(words) == 2 and words[0][0].lower() in _ALSO_WORDS


def _same_columns(line: str, header: str) -> bool:
    return len(_cells(line, header)) == len(_cells(header, header)) > 1 or _columns(line) == _columns(header) > 1


def _cells(line: str, header: str) -> list[str]:
    """The line cut at the header's delimiter, blank cells included; none when the header has no delimiter."""
    for delimiter in ("|", "\t", ";", ",", " / ", " - "):
        if delimiter in header:
            cells, outer = line.split(delimiter), header.strip()
            return cells[1:-1] if outer.startswith(delimiter) and outer.endswith(delimiter) else cells
    return []


def _is_medical(line: str) -> bool:
    return is_clinical_phrase(line, [(m.group(), m.start(), m.end()) for m in _WORD.finditer(line)])


def _is_row_above(text: str, line: tuple[int, int], columns: int, removed: list[tuple[int, int, str]]) -> bool:
    """Whether the line before a header is its row: nothing legible is left of it, or it has the same columns."""
    if _columns(text[line[0] : line[1]]) == columns > 1:
        return True
    return not _left_legible(text, *line, removed, [])


def _columns(line: str) -> int:
    return len([cell for cell in _COLUMN_EDGE.split(line.strip(" \t|")) if cell])


def _left_legible(
    text: str, start: int, end: int, removed: list[tuple[int, int, str]], kinds: list[str]
) -> list[tuple[int, int, str]]:
    met = [(max(low, start), min(high, end), kind) for low, high, kind in removed if low < end and high > start]
    met += [(m.start(), m.end(), m.group()[1:-1]) for m in _PLACEHOLDER.finditer(text, start, end)]
    met.sort()
    pieces: list[tuple[int, int]] = []
    cursor = start
    for low, high, _ in [*met, (end, end, "")]:
        words = [m.start() for m in _WORDY.finditer(text, cursor, max(cursor, low))]
        if words:
            pieces.append((words[0], words[-1] + 1))
        cursor = max(cursor, high)
    missing = list(kinds)
    for _, _, kind in met:
        if _SAME.get(kind, kind) in missing:
            missing.remove(_SAME.get(kind, kind))
    if len(missing) != len(pieces):
        missing = [_UNNAMED] * len(pieces)
    return [(low, high, kind) for (low, high), kind in zip(pieces, missing, strict=True)]
