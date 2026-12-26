"""One vital sign or laboratory value, read whole or not at all (SLICE-F1).

The patterns this replaces took the first digits they found: `HbA1c 7.5%` was carried as 7 and `creatinine 1.2 mg/dL` as 1, and the
account said that nothing was missing. The note and the caller's fields now go through the same `Reader`. What it cannot take whole it
does not take: it says why, so that it can be counted. A number is never cut, rounded or converted, and a missing unit is never guessed.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace

#: Why a value that stands beside a name is not used. Fixed words, never the value.
COMPARISON, SEVERAL, FORM, OUTSIDE, CONTRADICTORY = "comparison", "several", "form", "outside", "contradictory"


@dataclass(frozen=True)
class Value:
    """`text` is what is carried: the number with a decimal point, and its unit where the kind of value has a list of units."""

    start: int
    end: int
    number: str
    unit: str = ""

    @property
    def text(self) -> str:
        return f"{self.number} {self.unit}" if self.unit else self.number


@dataclass(frozen=True)
class Unread:
    start: int
    end: int
    why: str


#: Outside these ends a value is not read. They catch a slip of the pen or a wrong unit. They are not a medical judgement about anybody.
#: The empty unit has the ends of all units together.
_ENDS: dict[str, dict[str, tuple[float, float]]] = {
    "hba1c": {"%": (3, 20), "mmol/mol": (9, 200)},
    "egfr": {"mL/min/1.73m2": (0, 200), "mL/min": (0, 200)},
    "creatinine": {"mg/dL": (0.1, 30), "umol/L": (10, 2700)},
    "glucose": {"mmol/L": (0.5, 100), "mg/dL": (10, 1800)},
}
#: (first unit, second unit, factor, addend, how near) from the second unit into the first, only to see that `7.5 % (58 mmol/mol)` is one value
#: written twice. HbA1c by the IFCC formula, and no further apart than rounding both numbers brings them.
_SAME = {"hba1c": ("%", "mmol/mol", 0.09148, 2.152, 0.05 + 0.09148 / 2), "creatinine": ("mg/dL", "umol/L", 1 / 88.42, 0.0, 6 / 88.42),
         "glucose": ("mmol/L", "mg/dL", 1 / 18.02, 0.0, 2 / 18.02)}
_UNIT_FORMS = (
    (r"mmol\s?/\s?mol", "mmol/mol"), (r"mmol\s?/\s?l", "mmol/L"), (r"[uµμ]mol\s?/\s?l", "umol/L"), (r"mg\s?/\s?dl", "mg/dL"),
    (r"ml\s?/\s?min(?:ute)?\s?(?:/|per)\s?1[.,]73\s?m(?:2|²|\^2)?", "mL/min/1.73m2"), (r"ml\s?/\s?min(?:ute)?", "mL/min"), (r"%", "%"))
_UNIT = re.compile(r"\s*(?:" + "|".join(f"(?P<u{n}>{form})" for n, (form, _) in enumerate(_UNIT_FORMS)) + r")(?![A-Za-z0-9/])", re.I)
#: Another measure where a unit would stand: the number is not a value of the kinds above.
_OTHER_UNIT = re.compile(r"\s*(?:mcg|[munpk]?g|[mµuμd]?l|[munpµμ]?mol|m?iu|u|units?)\b(?:\s?/\s?\w+)?|\s*(?:h|hrs?|hour(?:s|ly)?|mins?|minutes?|days?|daily|wks?|week(?:s|ly)?|month(?:s|ly)?|y|yrs?|year(?:s|ly)?|times|micrograms?|milligrams?|grams?|"
                         r"injections?|tablets?|capsules?|doses?|breaths?)\b|\s*(?:%|bpm\b|mmhg\b|cm\b)", re.I)

#: The units a value of the other kinds may have; any other unit beside its number means that the number is something else (`sodium 500 mg`).
_OWN_UNITS = {
    "heart_rate": ("bpm", "/min"), "blood_pressure": ("mmHg",), "temperature": ("C", "F"), "oxygen_saturation": ("%",),
    "respiratory_rate": ("/min", "breaths/min"), "weight": ("kg",), "b12": ("ng/L", "pg/mL", "pmol/L"),
    "tsh": ("mU/L", "mIU/L"), "sodium": ("mmol/L",)}
_WRITTEN_UNITS = {name: re.compile(r"\s*(?:" + "|".join(r"\s?/\s?".join(map(re.escape, unit.split("/"))) for unit in units) + r")(?![A-Za-z0-9/])", re.I)
                  for name, units in _OWN_UNITS.items()}
#: Also written out; `12 breaths` beside another name is a second quantity.
_WRITTEN_UNITS["respiratory_rate"] = re.compile(r"\s*(?:(?:breaths?)?\s?/\s?min|breaths?(?:\s+(?:per|a)\s+min(?:ute)?)?)(?![A-Za-z0-9/])", re.I)
_MONTH = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may(?=\W+\d)|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b"
#: The number belongs to a date, or it is cut in two: `12 March 7.5%`, `7 .5%`, `7. 5%`.
_NO_VALUE = re.compile(rf"\s*(?:st|nd|rd|th)?\s*(?:of\s+)?{_MONTH}|\s+[.,]\d|\.\s+\d|['\u2019\u00b7]\d", re.I)
#: The number is a change or a part of a decimal: `up 10 kg`, `+10`, `.05`.
_NO_GAP = re.compile(r"[.,+-]$|\b(?:up|by|no)\b", re.I)
#: The highest value of the kinds that have one.
_TOP = {"oxygen_saturation": 100}
#: Below this the first number of a ratio is a day or a month: `128/76 on 12/03`.
_LOWEST_SYSTOLIC = 40
#: What may stand between two values of one thing. After any other word a number is about something else.
_LINK = re.compile(rf"(?:[\s,()\[\]/-]|%|\b(?:and|then|now|today|currently|latest|last|previous(?:ly)?|prev|formerly|earlier|before|to|from|was|is|in|on|at|vs|"
                   rf"(?:19|20)\d\d|{_MONTH})(?![A-Za-z]))+", re.I)
_REFERENCE = re.compile(r"[^\d]{0,3}\d+(?:[.,]\d+)?\s*(?:-|\u2013|to)\s*\d+(?:[.,]\d+)?", re.I)
#: How far a reading is looked at on each side, so that a long line costs no more than a short one.
_NEAR = 120

#: Names of other measurements that a percentage may follow.
_OTHER_NAMES = r"oxygen|saturation|fio2|ldl|hdl|lvef|ef|bmi|haematocrit|hct"
_WITH_UNIT = re.compile(r"(?<![\w.,/])" + r"(?P<number>\d+(?:[.,]\d+)?)" + r"(?![\d/:])")

_GAP = r"(?P<gap>\D{0,4}?)"
_SIGN = r"(?P<sign>[<>≤≥~≈±]\s*=?\s*)?"
_NUMBER = r"(?P<number>\d+(?:[.,]\d+)*)"
_LIMIT_WORDS = r"(?:target|goal|aim|threshold|cut-?off|limit)"
_BEFORE = re.compile(r"\b" + _LIMIT_WORDS + r"\w*\b[^.;,\d]{0,15}$", re.I)
_LIMITED = re.compile(r"\W{0,10}(?:\w{1,20}\W{1,5}){0,2}?(?:" + _LIMIT_WORDS + r"\w*|below|above|under|over|less than|more than|greater than|lower than|"
                      r"higher than|at least|at most|up to|between)\b[^\d.;]{0,15}\d", re.I)
_AFTER_LIMIT = re.compile(r"\s*(?:" + _LIMIT_WORDS + r"|or\s+(?:less|more|below|above|lower|higher|under|over))\b", re.I)
_RANGE = re.compile(r"\s*(?:-|\u2013|\u2014|to|until)\s*[<>]?\d", re.I)
#: `sodium 138 140 139`; not `24/30 12 months ago` and not a date.
_SERIES = re.compile(r"\s+\d+(?:[.,]\d+)?(?![\d./:-])(?!\s*(?:days?|weeks?|months?|years?|hours?|mg|mcg|g|ml|units?)\b)", re.I)
#: A second value of the same thing without its name: `9.1 % in March, now 7.4 %`.
_LATER = re.compile(r"(?:\b(?:now|today|currently|latest|previously|formerly|before|then|to|from|was|is)\b|->|\u2192)\W{0,3}" + _NUMBER, re.I)


class Reader:
    """The words of one kind of value and the form of its number: `digits` before the point, and whether a scale (`24/30`) may follow."""

    def __init__(self, name: str, words: str, digits: tuple[int, int], *, scale: int | None = None, ratio: bool = False,
                 needs: str = "", decimals: bool = True, series: bool = False) -> None:
        self.name, self._digits, self._scale, self._ratio, self._decimals = name, digits, scale, ratio, decimals
        self._series = series
        self.words = rf"\b(?:{words})(?![^\W\d_])"
        self._words = re.compile(self.words, re.I)
        self._value = re.compile(_GAP + _SIGN + _NUMBER)
        self._needs = re.compile(rf"\s*{needs}\b", re.I) if needs else None

    def all(self, line: str) -> list[Value | Unread]:
        """Every place of the line where the name stands beside a number."""
        found = []
        for named in self._words.finditer(line):
            # Only what is near it is read, and the places are given back as places of the whole line.
            first = max(0, named.start() - _NEAR)
            one = self._at(line[first:named.end() + _NEAR], named.start() - first, named.end() - first)
            if one is not None:
                found.append(replace(one, start=one.start + first, end=one.end + first))
        return found

    def _at(self, line: str, start: int, end: int) -> Value | Unread | None:
        beside = self._value.match(line, end)
        if beside is None:
            limited = _LIMITED.match(line, end)
            return Unread(start, limited.end(), COMPARISON) if limited else None
        at = beside.end()
        if beside["sign"] or _BEFORE.search(line, 0, start) or re.search("[<>\u2264\u2265]", beside["gap"]):
            return Unread(start, at, COMPARISON)
        if _NO_GAP.search(beside["gap"]) or _NO_VALUE.match(line, at):
            return Unread(start, at, FORM)
        number = _plain(beside["number"], self._digits, self._decimals)
        if self._ratio:
            second = re.compile(r"/(\d{2,3})(?![\d/.,]*\d)").match(line, at)
            if number is None or second is None:
                return Unread(start, at, FORM)
            number, at = f"{number}/{second[1]}", second.end()
        elif self._scale is not None:
            whole = re.compile(rf"\s*/\s*{self._scale}\b").match(line, at)
            at = whole.end() if whole else at
            if whole and number is not None and float(number) > self._scale:
                return Unread(start, at, OUTSIDE)
        if number is None or re.match(r"[A-Za-z_]|\s*/\s*\d", line[at:]) and not (_UNIT.match(line, at)
                                                                                   or self._needs and self._needs.match(line, at)):
            return Unread(start, at, FORM)
        unit = ""
        if self._needs is not None:
            needed = self._needs.match(line, at)
            if needed is None:
                return Unread(start, at, FORM)
            at = needed.end()
        elif self.name in _ENDS:
            given = _UNIT.match(line, at)
            if given is None and _OTHER_UNIT.match(line, at):
                return Unread(start, at, FORM)
            if given is not None:
                unit, at = next(_UNIT_FORMS[n][1] for n in range(len(_UNIT_FORMS)) if given[f"u{n}"]), given.end()
                if unit not in _ENDS[self.name]:
                    return Unread(start, at, FORM)
            low, high = self._ends(unit)
            if not low <= float(number) <= high:
                return Unread(start, at, OUTSIDE)
        else:
            own = _WRITTEN_UNITS[self.name].match(line, at) if self.name in _WRITTEN_UNITS else None
            if own is None and _OTHER_UNIT.match(line, at):
                return Unread(start, at, FORM)
            at = own.end() if own else at
            if self._scale is None and not self.is_possible(number):
                return Unread(start, at, OUTSIDE)
        if _AFTER_LIMIT.match(line, at):
            return Unread(start, at, COMPARISON)
        if _RANGE.match(line, at) or self._series and _SERIES.match(line, at):
            return Unread(start, at, SEVERAL)
        return Value(start, at, number, unit)

    def is_possible(self, number: str) -> bool:
        """Whether the kind can have this value. A score over its scale that was written without the scale is still read for the full assistant,
        as before, and not for the evidence brief."""
        top = self._scale or _TOP.get(self.name)
        return top is None or float(number) <= top

    def _ends(self, unit: str) -> tuple[float, float]:
        ends = _ENDS[self.name]
        return ends[unit] if unit else (min(low for low, _ in ends.values()), max(high for _, high in ends.values()))

    def agrees(self, one: Value, other: Value) -> bool:
        if "/" in one.number or "/" in other.number:
            return one.number == other.number
        if float(one.number) == float(other.number) and (one.unit == other.unit or not one.unit or not other.unit):
            return True
        if self.name not in _SAME or {one.unit, other.unit} != set(_SAME[self.name][:2]):
            return False
        first, _, factor, addend, near = _SAME[self.name]
        small, large = (one, other) if one.unit == first else (other, one)
        return abs(float(large.number) * factor + addend - float(small.number)) <= near

    def changed_later(self, line: str, value: Value) -> bool:
        """Whether a different value of the same kind follows without its name, up to the end of the clause."""
        near = line[value.end:value.end + _NEAR]
        rest = re.split(r";|\.\s", near, maxsplit=1)[0]
        if self._linked(rest, value) or self._again_with_its_unit(near, value):
            return True
        for later in _LATER.finditer(rest):
            if self._is_other(rest, later.end()):
                continue
            number, unit = _plain(later["number"], self._digits, self._decimals), _UNIT.match(rest, later.end())
            if number is not None and (unit is None or not value.unit or value.unit in _names(unit)) and float(number) != float(
                    value.number.split("/")[0]):
                return True
        return False


    def _own(self, text: str, at: int) -> re.Match[str] | None:
        """One of this kind's own units at this place."""
        if self.name in _ENDS:
            return _UNIT.match(text, at)
        return _WRITTEN_UNITS[self.name].match(text, at) if self.name in _WRITTEN_UNITS else None

    def _is_other(self, text: str, at: int) -> bool:
        """Whether the number that ends here is a dose, a time, a date or a ratio."""
        return self._own(text, at) is None and re.compile(rf"{_OTHER_UNIT.pattern}|{_NO_VALUE.pattern}|\s*/|:\d", re.I).match(text, at) is not None

    def _again_with_its_unit(self, near: str, value: Value) -> bool:
        """Whether a different number with a unit of this kind follows before the name of another measurement: `9.1%, repeat 7.4%`."""
        other = _ANY_NAME.search(near)
        for later in _WITH_UNIT.finditer(near[:other.start()] if other else near):
            unit, number = self._own(near, later.end()), _plain(later["number"], self._digits, self._decimals)
            if unit is None or number is None or self._ratio:
                continue
            named = next(iter(_names(unit)), "") if self.name in _ENDS else ""
            if not self.agrees(value, Value(0, 0, number, named)):
                return True
        return False

    def _linked(self, rest: str, value: Value) -> bool:
        """Whether another value follows with only dates and joining words between: `9.1%, 7.4%`, `42 (previous 55)`, `24/30 (2022), 21/30 (2024)`."""
        at = 0
        while (range_ := _REFERENCE.match(rest, at)) is not None or (link := _LINK.match(rest, at)) is not None:
            if range_ is not None:
                at = range_.end()
                continue
            at = link.end()
            number = re.compile(r"\d+(?:[.,]\d+)*(?:/\d+)?(?![\w/:])").match(rest, at)
            if number is None:
                return False
            first, _, second = number[0].partition("/")
            plain = _plain(first, self._digits, self._decimals)
            unit = self._own(rest, number.end())
            if plain is None or self._is_other(rest, number.end()) or self._ratio and int(first) < _LOWEST_SYSTOLIC or bool(second) != (self._ratio or bool(second) and second == str(self._scale)):
                return False
            named = next(iter(_names(unit)), "") if unit and self.name in _ENDS else value.unit
            if not self.agrees(value, Value(0, 0, f"{plain}/{second}" if self._ratio else plain, named)):
                return True
            at = (unit or number).end()
        return False


def _names(unit: re.Match[str]) -> set[str]:
    return {name for n, (_, name) in enumerate(_UNIT_FORMS) if unit[f"u{n}"]}


def _plain(number: str, digits: tuple[int, int], decimals: bool) -> str | None:
    """The number with a decimal point. A comma is one if one or two digits follow it (`7,5`); `1,200` is left alone."""
    parts = re.fullmatch(r"(\d+)(?:(\.)(\d{1,3})|(,)(\d{1,2}))?", number)
    if parts is None or not digits[0] <= len(parts[1]) <= digits[1]:
        return None
    rest = parts[3] or parts[5]
    if rest and not decimals:
        return None
    return f"{parts[1]}.{rest}" if rest else parts[1]


def _lab(name: str, words: str, digits: tuple[int, int], *, scale: int | None = None) -> Reader:
    return Reader(name, words, digits, scale=scale, series=True)


def is_own_unit(name: str, unit: str) -> bool:
    """Whether the reading `name` can have this unit, or has none written."""
    return not unit or unit in _ENDS.get(name, ()) or unit in _OWN_UNITS.get(name, ())


def settled(reader: Reader, values: Iterable[tuple[str, Value]]) -> Value | None:
    """The one value that all places give, with its unit if one of them has it, or None if they differ: which one is current is never guessed."""
    places = list({(line[value.end:value.end + _NEAR], value.number, value.unit): (line, value) for line, value in values}.values())
    if not places or any(reader.changed_later(line, value) for line, value in places):
        return None
    found = list({(value.number, value.unit): value for _, value in places}.values())
    if any(not reader.agrees(one, other) for one in found for other in found):
        return None
    return next((value for value in found if value.unit), found[0])


VITALS = (
    Reader("heart_rate", r"hr|heart rate|pulse", (2, 3)), Reader("blood_pressure", r"bp|blood pressure", (2, 3), ratio=True, decimals=False),
    Reader("temperature", r"temp|temperature", (2, 2)), Reader("oxygen_saturation", r"sats?|spo2|o2 sat\w*", (2, 3)),
    # Whole numbers only: `RR 0.50` is a relative risk.
    Reader("respiratory_rate", r"rr|resp rate|respiratory rate", (1, 2), decimals=False), Reader("weight", r"weight", (2, 3), needs="kg"))
#: The named instruments are the ones a memory clinic letter reports numerically, where the NUMBER is the clinical fact.
LABS = (
    _lab("mmse", r"mmse", (1, 2), scale=30), _lab("moca", r"moca", (1, 2), scale=30),
    _lab("acer", r"ace-?(?:iii|3|r)?", (1, 3), scale=100), _lab("inr", r"inr", (1, 2)), _lab("egfr", r"egfr", (1, 3)),
    _lab("hba1c", r"hba1c", (1, 3)), _lab("b12", r"b12|vitamin b12", (2, 4)), _lab("tsh", r"tsh", (1, 3)),
    _lab("creatinine", r"creatinine", (1, 4)), _lab("sodium", r"na|sodium", (3, 3)))
#: Read for the case of the evidence brief only. The live projection carries a glucose as the line it stands in, with its unit.
GLUCOSE = _lab("glucose", r"glucose", (1, 4))
_ANY_NAME = re.compile("|".join([*(reader.words for reader in (*VITALS, *LABS, GLUCOSE)), rf"\b(?:{_OTHER_NAMES})\b"]), re.I)
