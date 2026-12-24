"""What a label says about the digits after it (owner GO, 2026-12-23).

Without a label a run of digits needs a SHAPE to count as an identifier, or a
trial's statistics would be redacted. Typed text writes one phone number or
birth date in many shapes, and `DOB: 12 03 48` and `NHS 48577 73456` survived for
want of the right one. A label settles the question: after one, any run of six
or more digits, however it is grouped, is that identifier, and so is a date with
its month in words.

The labels are the ones `fields` registers for record numbers, NHS and NI
numbers, accounts, phones and births, plus passport, driving licence and the
short forms people type (`Hosp no`, `Acct no`, `Sort code`, `Ref no`; owner,
2026-12-23). Singular only: `case numbers 100 000 a year` is a count.

Three things a label word is also used for in ordinary prose are not identifiers:
a range of years (`born in 2001-2005`, `NHS 2015-2016`), a count in thousands
(`cell 100 000`) and a range of decimals (`born 38.5-40.2 weeks`). They are kept only straight after a bare NHS, phone or birth word,
or after "number of": `Phone: 700 000` and `NHS no 100 000` name somebody's
number. `T cell 200-500` is not kept: `Jane White cell 98765-43210` reads the same.

A record number has no known length, so everything grouped with it is part of
it; after one unbroken number, up to a blood pressure or a number with its unit
(`MRN 1234567 120/80`). A
second number joined to the first (`98765-43210 or 98765-43211`) is under the
same label.

Every pattern is linear: gaps between digits are one bounded character class, so
no run can be divided two ways.
"""
from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass

from mao.core.deident import values
from mao.core.deident.fields import FieldType, address_spans, spellings

__all__ = ["LabelledNumber", "labelled_numbers", "whole_date"]


@dataclass(frozen=True)
class LabelledNumber:
    """One labelled value, in the offsets of the text that was read."""

    start: int
    end: int
    kind: str
    #: The kind the label promises, before a month name made the value a date.
    label: str


_PASSPORT = "PASSPORT"
_LICENCE = "DRIVING_LICENCE"
_UNNAMED = "ID_NUMBER"
_RECORDS = frozenset({FieldType.MRN.value, FieldType.ACCOUNT.value, _PASSPORT, _LICENCE})
#: Labels whose value may open with letters: `NI AB 12-34-56 C`, `MRN RG 123 456`.
_READINGS_FOLLOW = frozenset({FieldType.MRN.value, FieldType.ACCOUNT.value})
_LETTERED = _RECORDS | {FieldType.NI_NUMBER.value}

_LABELS: tuple[tuple[str, str], ...] = (
    (r"driv(?:ing|er['’]?s?)[ \t]+licen[cs]e", _LICENCE),
    (r"passport", _PASSPORT),
    (r"(?:hosp|pt|patient|record|unit|chart|case)\.?[ \t]*(?:number|no\.?|num|nr|id|#)", FieldType.MRN.value),
    (r"(?:acct|a/c|policy|insurance|member(?:ship)?|claim)\.?[ \t]*(?:number|no\.?|num|nr|id|#)", FieldType.ACCOUNT.value),
    (r"sort[ \t]*code", FieldType.ACCOUNT.value),
    (r"(?:our|your|patient|hospital|clinic)?[ \t]*ref(?:erence)?\.?[ \t]*(?:number|no\.?|num|nr|id|#)", FieldType.MRN.value),
    *(
        (spelling, field.value)
        for spelling, field in spellings(
            FieldType.MRN, FieldType.NHS, FieldType.NI_NUMBER, FieldType.ACCOUNT, FieldType.PHONE, FieldType.DOB
        )
    ),
)
_KIND_OF = tuple((re.compile(spelling, re.IGNORECASE), kind) for spelling, kind in _LABELS)

#: What may stand between a label and its value: `NHS number is`, `Tel (home):`,
#: `DOB (dd/mm/yyyy):`. Brackets with no letter, or three digits together, hold
#: the value itself: `Phone (01632) 960001`.
_LINK = (
    r"(?:\((?=[^()\n]{0,30}[A-Za-z])(?![^()\n]{0,30}\d{3})[^()\n]{1,30}\)"
    r"|(?:(?<=number )|(?<=numbers )|(?<=mrn )|(?<=passport )|(?<=licen[cs]e ))of(?![A-Za-z])"
    r"|[:：;=#|.,()\[*~>\"“”/\-–—]|(?:'s|’s|numbers?|nos?|num|nr|fax|id|ref|reference|is|was|are|on|in|at|the|my|his|her|to|and|or"
    r"|it|its|which|home|work|old|new|current|called|issued"
    r"|(?:mon|tues|wednes|thurs|fri|satur|sun)day)(?![A-Za-z]))"
)
#: Not inside a word or this package's own `[DOB]`; one inside an address is
#: skipped by `labelled_numbers`, so `Thanks.Mobile` is still a label. A digit may touch
#: the label (`DOB12/03/48`); a letter may not (`borne`, `cellular`).
_LABEL = re.compile(
    rf"(?<![A-Za-z0-9@])(?P<label>{'|'.join(spelling for spelling, _ in _LABELS)})(?![A-Za-z])\]?"
    rf"(?:[ \t]*{_LINK}){{0,6}}[ \t]*",
    re.IGNORECASE,
)
#: The value of a bare label may sit a line or two below it.
_NEXT_LINE = re.compile(r"[ \t]*(?:\r?\n[ \t]*){1,3}")

_GAP = r"[ \t./\-‐‑–—−∕⁄_·'’()]"
_RUN = re.compile(rf"[+(]{{0,2}}\d(?:{_GAP}{{0,8}}\d)*")
#: Capitals, letters closed up to the digits, or an NI number's two letters; never
#: a word of the sentence (`account for 846 000 cases`). An MRN or a passport may
#: also have two small letters and a space.
_LETTERS = re.compile(r"(?:[A-Z]{1,5}[ \t./\-]?|[A-Za-z]{1,5}[./\-]?)(?=\d)")
_SMALL_LETTERS = re.compile(
    r"(?!(?:am|an|as|at|be|by|do|he|if|in|is|it|me|my|no|of|on|or|so|to|up|us|we|bp|hb|hr|rr|wt|ht)[ \t])[a-z]{2}[ \t](?=\d)"
)
_NI_LETTERS = re.compile(r"[A-Za-z]{2}[ \t./\-]?(?=\d)")
_NI_SUFFIX = re.compile(r"[ \t.\-]?[A-Da-d](?![A-Za-z0-9])")
_LICENCE_TAIL = re.compile(r"[ \t]+(?=[A-Za-z]{0,4}\d)[A-Za-z0-9]{2,5}(?![A-Za-z0-9])")

_WORD_GAP = r"[ \t.\-/,]{0,8}"
_YEAR = r"['’]?(?:\d{4}|\d{2})(?!\d)"
_DAY = (
    r"(?:\d{1,2}(?:st|nd|rd|th)?|(?:(?:twenty|thirty)[ \t\-]?)?(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth)"
    r"|tenth|eleventh|twelfth|(?:thir|four|fif|six|seven|eigh|nine)teenth|twentieth|thirtieth)"
)
_MONTH = rf"{values._MONTHS}(?![A-Za-z])"
_MONTH_DATE = re.compile(
    rf"(?:the[ \t]+)?(?:{_DAY}{_WORD_GAP}(?:day[ \t]+)?(?:of[ \t]+)?{_MONTH}{_WORD_GAP}(?:of[ \t]+)?{_YEAR}"
    rf"|{_MONTH}{_WORD_GAP}(?:the[ \t]+)?{_DAY}(?!\d){_WORD_GAP}(?:of[ \t]+)?{_YEAR}"
    rf"|{_MONTH}{_WORD_GAP}(?:of[ \t]+)?(?:19|20)\d{{2}}(?!\d))",
    re.IGNORECASE,
)
#: Only a birth is written so; `Cell. 2015 May 21;161(5)` is a citation.
_YEAR_FIRST = re.compile(
    rf"(?:19|20)\d{{2}}{_WORD_GAP}{_MONTH}{_WORD_GAP}(?:the[ \t]+)?{_DAY}(?:(?<=\d)|(?![A-Za-z]))(?!\d)", re.IGNORECASE
)

_YEARS = re.compile(rf"(?:19|20)\d{{2}}(?:{_GAP}{{1,8}}(?:19|20)\d{{2}})+")
_THOUSANDS = re.compile(r"[1-9]\d{0,2}(?:[ \t]000)+")
_DECIMALS = re.compile(rf"\d{{1,3}}\.\d{{1,2}}(?:[ \t]*[\-–—/ \t][ \t]*\d{{1,3}}\.\d{{1,2}})+")
_UNIT = r"[ \t]?(?:years?|yrs?|y/?o|months?|weeks?|days?|mcg|mg|kg|g|grams?|ml|mmhg|bpm)(?![A-Za-z])"
#: Where the readings after a record number begin: a blood pressure, or a number with its unit.
_READING = re.compile(
    rf"[ \t]+(?=(?:[6-9]\d|1\d\d|2[0-5]\d)/(?:[3-9]\d|1[0-4]\d)(?![\d/])|\d{{1,3}}(?:\.\d{{1,2}})?{_UNIT})"
)
#: A record number known to be whole; the last group of `94 4755 67 days` is not a reading.
_UNBROKEN = re.compile(rf"\d{{6,}}[).]?")
#: Joins a second value to the first, under one label.
_ALSO = re.compile(
    r"(?:[ \t]*\([A-Za-z \t]{1,20}\))?(?:[ \t]*(?:[,;&]|(?:and|or)(?![A-Za-z]))){1,2}(?:[ \t]*\([A-Za-z \t]{1,20}\))?[ \t]*",
    re.IGNORECASE,
)
_WORD_BEFORE = re.compile(r"[A-Za-z]+[ \t]+\d")
_WHOLE_DATE = re.compile(rf"\d{{1,2}}{_GAP}\d{{1,2}}{_GAP}(?:19|20)\d{{2}}(?!\d)|(?:19|20)\d{{2}}{_GAP}\d{{1,2}}{_GAP}\d{{1,2}}(?!\d)")
_BIRTH = re.compile(rf"(?:[12]?\d|0\d|3[01]){_GAP}(?:0?\d|1[0-2]){_GAP}(?:(?:19|20)\d{{2}}|\d{{2}})")

#: Labels that are also ordinary words before a count (`NHS 100 000 operations`).
_IN_PROSE = frozenset({FieldType.NHS.value, FieldType.PHONE.value, FieldType.DOB.value})
#: How many digits a whole number has, where that is known.
_WHOLE = {FieldType.NHS.value: (10,), FieldType.PHONE.value: (10, 11)}
_ENOUGH = 6
_MOST_VALUES = 6
_BRACKETED = re.compile(r"\([^()]*\)")
#: Words between a label and a count that leave the label a word of the sentence.
_BEFORE_A_COUNT = frozenset({"in", "at", "on", "the"})


def labelled_numbers(text: str) -> Iterator[LabelledNumber]:
    """Each identifier-labelled number or month-name date in `text`, in order."""
    addresses = address_spans(text)
    for match in _LABEL.finditer(text):
        at = bisect_right(addresses, (match.start(), len(text)))
        if at and match.start() < addresses[at - 1][1]:
            continue
        if text[match.start() - 1 : match.start()] == "." == text[match.end("label") : match.end("label") + 1]:
            continue  # `10.1016/j.cell.2020.01.021`, not `Thanks.Mobile 98765 43210`
        if text[match.end("label") : match.end("label") + 1] == "]" and match["label"].isupper():
            continue  # this package's own `[DOB]`, not a typed `[Chart no]`
        kind = _kind(match["label"])
        link = _BRACKETED.sub(" ", text[match.end("label") : match.end()]).lower().split()
        bare = kind in _IN_PROSE and all(word in _BEFORE_A_COUNT for word in link)
        bare = bare and re.search(r"(?:number|no\.?|#)$", match["label"], re.IGNORECASE) is None
        bare = bare or link[-1:] == ["of"]
        found = _value(text, match.end(), kind, may_be_a_count=bare)
        if found is None:
            below = _NEXT_LINE.match(text, match.end())
            if below is not None:
                found = _value(text, below.end(), kind, may_be_a_count=False)
        for _ in range(_MOST_VALUES):
            if found is None:
                break
            yield found
            found = _another(text, found.end, kind)


def whole_date(text: str) -> bool:
    """Whether the text is one date with its month in words, in any order."""
    return bool(_MONTH_DATE.fullmatch(text) or _YEAR_FIRST.fullmatch(text))


def _another(text: str, at: int, kind: str) -> LabelledNumber | None:
    """A second value under one label: `98765-43210 and 91234 56789`; never the readings after it."""
    joined = _ALSO.match(text, at)
    if joined is None:
        return None
    if kind != FieldType.DOB.value and _WHOLE_DATE.match(text, joined.end()):
        return None  # a date is found as one, and may have readings after it
    if _WORD_BEFORE.match(text, joined.end()):
        return None  # `Hb 131 128 125` is a result
    found = _value(text, joined.end(), kind, may_be_a_count=True)
    if found is not None and _READING.search(text, joined.end() - 1, found.end + 1):
        return None
    if found is None or kind != FieldType.DOB.value or _MONTH_DATE.match(text, found.start) or _YEAR_FIRST.match(text, found.start):
        return found
    return found if _BIRTH.fullmatch(text, found.start, found.end) else None


def _kind(label: str) -> str:
    return next(kind for pattern, kind in _KIND_OF if pattern.fullmatch(label))


def _digits(text: str) -> int:
    return sum(character.isdigit() for character in text)


def _value(text: str, at: int, kind: str, *, may_be_a_count: bool) -> LabelledNumber | None:
    date = _MONTH_DATE.match(text, at) or (_YEAR_FIRST.match(text, at) if kind != FieldType.PHONE.value else None)
    if date is not None:
        return LabelledNumber(at, date.end(), FieldType.DOB.value, kind)
    start = at
    if kind in _LETTERED:
        letters = (_NI_LETTERS if kind == FieldType.NI_NUMBER.value else _LETTERS).match(text, at)
        if letters is None and kind in (FieldType.MRN.value, _PASSPORT):
            letters = _SMALL_LETTERS.match(text, at)
        at = letters.end() if letters is not None else at
    run = _RUN.match(text, at)
    if run is None:
        return None
    end = run.end()
    if kind in _WHOLE:
        end = _carried_over(text, run, _WHOLE[kind])
    if kind in _READINGS_FOLLOW and at == start:
        end = _before_readings(text, at, end)
    if _digits(text[at:end]) < _ENOUGH or (may_be_a_count and _is_a_quantity(run)):
        return None
    if kind == FieldType.NI_NUMBER.value:
        suffix = _NI_SUFFIX.match(text, end)
        end = suffix.end() if suffix is not None else end
    if kind == _LICENCE:
        tail = _LICENCE_TAIL.match(text, end)
        end = tail.end() if tail is not None else end
    # A label touching the digits may be another column's header, glued on
    # by the PDF reader: the digits go, and nothing is claimed about whose they are.
    glued = start > 0 and text[start - 1].isalpha()
    return LabelledNumber(start, end, _UNNAMED if glued else kind, kind)


def _carried_over(text: str, run: re.Match[str], lengths: tuple[int, ...]) -> int:
    """The run's end, on the next line when only that completes the number: `485 777` / `3456`."""
    have = _digits(run.group())
    if have >= min(lengths):
        return run.end()
    line = _NEXT_LINE.match(text, run.end())
    rest = _RUN.match(text, line.end()) if line is not None else None
    if rest is not None and have + _digits(rest.group()) in lengths:
        return rest.end()
    return run.end()


def _before_readings(text: str, start: int, end: int) -> int:
    for reading in _READING.finditer(text, start, end + 12):
        if reading.start() < end and _UNBROKEN.fullmatch(text, start, reading.start()):
            return reading.start()
    return end


def _is_a_quantity(run: re.Match[str]) -> bool:
    return any(pattern.fullmatch(run.group()) for pattern in (_YEARS, _THOUSANDS, _DECIMALS))
