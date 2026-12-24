r"""The fail-closed residual check: what the matchers left, read once more.

## Why this exists

Every leak the 2026-12-19 privacy review measured had one shape: a matcher took
PART of an identifier, or none of it, and the rest stayed legible, sometimes
right beside the placeholder that claimed to have removed it:

    'Patient Name: Harold Nkemdirim RGT/44219/B'  ->  '... [NAME]/44219/B'
    'Date of Birth h.nkemdirim@example-nhs.example.org'  ->  '... [DOB]nhs.example.org'
    '943 476 5919 12 03 1948'                     ->  '[NHS] 12 03 1948'

Each matcher can be fixed, and each one has been, but a list of matchers is
never complete. So the scrubbed text is read again by a check that does not try
to know what an identifier IS. It only knows what one LOOKS like, and it fails
closed: a matcher miss becomes a refusal, never a leak.

## The policy (owner ruling, 2026-12-19)

A CLEAN SHAPE, standing apart from every placeholder, is redacted whole and
settled: a run of eight or more contiguous digits, an identifier grouping (an
NHS 3-3-4 number, a UK phone shape, a letter-prefixed record code of six or
more digits), a postcode or a National Insurance number in any case, a VALID
day/month/year date, a phone number with a `+44`, `0044` or `001` prefix, an
email address or a URL. Nothing is refused for these, because an ordinary
clinical report carries dates and long numbers and refusing it would be a
broken product, not a policy. Redacting a long run of lab digits is accepted;
altering a word is not, and no rule here can match a word.

Narrowed by the owner ruling of 2026-12-20, because the frozen W8 gold set
showed evidence text altered: a decimal, range or ratio (`0.84-0.95`,
`17.2/100`) is never a date; thousand-grouped numbers (`100 000`), spaced
citation numbers (`58 59 60`), rs ids, DOIs and PMIDs are never identifiers.

Two clean shapes that overlap are two values glued together, and become one
guessed run. So does a grouping of the original text that a matcher took only
part of (`cut_groupings`): `020 7946` left beside the email address that took
`0958` has no shape of its own any more.

A clean shape that had to be grown over ANOTHER digit-bearing piece of its
token is two values glued with no separator, and is a guess for the same reason
as below; grown over letters only (`A1234567`) it is one code, redacted whole.
A street-shaped phrase directly after a placeholder is the rest of an address
whose house number a preceding value absorbed, and is a guess too.

A FRAGMENT GLUED TO A PLACEHOLDER (no whitespace between) that carries a digit,
an `@` or a `.`, or that is one or two letters, cannot be redacted whole,
because nothing says where the identifier it belongs to ends. It is a GUESS: the
whole run, placeholder and fragment, becomes one guessed removal. Under
`ambiguity`'s existing policy the upload path refuses the document with a 422
and the chat path redacts the whole run.

Sentence punctuation on the far side of a fragment is not part of it (`[DOB].`
and `([NAME])` are ordinary prose), and neither is a possessive (`[NAME]'s`).
A fragment of three or more letters with no digit is a word (`[NAME]Hospital`
is a glued label, not an identifier) and is left alone, because clinical words
are never altered here.

## Coordinates

`residual_spans` reads the STAGED text: the match view with every removal
already written as its placeholder. The caller passes those placeholders'
positions explicitly, so a `[NAME]` a caller typed is text and not a removal.
The spans it returns are in the same coordinates; `pii_scrubber` maps them back
to the source through the staging map, so a guessed run covers the original
identifier as well as the fragment.

## Cost

Every pattern is linear: the digit-run and shape patterns start only at a digit
or a letter and cannot backtrack across a whitespace run more than once, the
address spans come from `fields.address_spans`, which never uses a regex, and
the fragment walk visits each character beside a placeholder at most once per
round. There are at most `_ROUNDS` rounds.
"""
from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from mao.core.deident.fields import address_spans
from mao.core.deident.labelled_numbers import LabelledNumber, labelled_numbers
from mao.core.deident.values import NOT_A_COUNT

__all__ = ["ResidualSpan", "cut_groupings", "residual_spans"]


@dataclass(frozen=True)
class ResidualSpan:
    """One span the residual check removes, in staged-text offsets."""

    start: int
    end: int
    kind: str
    guessed: bool


#: Content-free, because it is logged and reaches an HTTP body.
REASON = "an identifier fragment was left beside a removal"

_MONTHS = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?"
    r"|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_UNITS = r"(?:mg|ml|kg|hr|mm|cm|bd|od)"

def _valid_date(first: str, middle: str, last: str) -> bool:
    """A real date: `12/03/1948`, `03/25/1948`, `1948-03-12`, `12-03-48`; never `84-0.95` or `32/13/2001`."""
    if len(first) == 4:
        return 1 <= int(middle) <= 12 and 1 <= int(last) <= 31
    day_month = 1 <= int(first) <= 31 and 1 <= int(middle) <= 12
    month_day = 1 <= int(first) <= 12 and 1 <= int(middle) <= 31
    return day_month or month_day


def _numeric_date(match: re.Match[str]) -> bool:
    return _valid_date(match["first"], match["middle"], match["last"])


def _eight_digits(match: re.Match[str]) -> bool:
    return sum(character.isdigit() for character in match.group()) >= 8


def _named_month_date(match: re.Match[str]) -> bool:
    return 1 <= int(match["first"]) <= 31


_NI_LABEL = r"(?:NI|National[ \t]+Insurance)"
_NI_LABEL_BEFORE = re.compile(rf"\b{_NI_LABEL}(?:[ \t]+(?:Number|No\.?))?[ \t:：=#|\-]*$", re.IGNORECASE)
_NI_LABEL_AFTER = re.compile(rf"[ \t:：=#|\-]*{_NI_LABEL}\b", re.IGNORECASE)


def _labelled_ni(match: re.Match[str]) -> bool:
    """An NI number glued to the next word counts beside its label; bare, `in 846 000 cases` has its shape."""
    text, start = match.string, match.start()
    before = _NI_LABEL_BEFORE.search(text, max(0, start - 40), start)
    return bool(before or _NI_LABEL_AFTER.match(text, match.end()))


_YEAR = r"(?:19|20)\d{2}"
#: One separator, used twice; a separator is never optional.
_SEP = r"[ \t]*(?P<sep>[./\-])[ \t]*"
_SAME = r"[ \t]*(?P=sep)[ \t]*"
#: UK national number groupings of ten or eleven digits (3-4-4, 4-3-4, 5-3-3 and
#: 5-3-2), with or without their separators, the area code bracketed or not.
_UK_PHONE = (
    r"0\d{2}\)?[ \t\-]*\d{4}[ \t\-]*\d{4}|0\d{3}\)?[ \t\-]*\d{3}[ \t\-]*\d{4}"
    r"|0\d{4}\)?[ \t\-]*\d{3}[ \t\-]*\d{2,3}"
)

#: Where a phone number may start: at the edge of a digit run, or two or more
#: digits into one, where another value ran into it (`12/03/1948020 7946 0958`).
_EDGE = r"(?:(?<![0-9])|(?<=[0-9]{2}))"

#: Clean shapes, most specific first. Each may carry a check the match must pass.
#:
#: An identifier grouping does not require the run to END where it does: in
#: `0113 496 023122 Kingsway Avenue` the next value's digits are glued on, and
#: the locked pypdf makes exactly that join. Growing the match over them makes it
#: a guess (`_joined`). What stops evidence text matching is the grouping itself
#: (a real date with a whole year, 3-3-4, a UK area code), not the edge.
_SHAPES: tuple[tuple[re.Pattern[str], str, Callable[[re.Match[str]], bool] | None], ...] = tuple(
    (re.compile(pattern, re.IGNORECASE), kind, check)
    for pattern, kind, check in (
        (rf"(?:\+|{_EDGE}00)(?:44|1)(?:[ \t.\-]?\(?\d\)?){{9,11}}", "PHONE", None),
        (rf"(?<![a-z0-9]){NOT_A_COUNT}[a-z]{{2}}[ \t]?(?:\d[ \t]?){{6}}[a-d](?![a-z0-9])", "NI_NUMBER", None),
        # Closed up, it may also be glued to its label: `NHS NumberAB654321D`.
        (r"[a-z]{2}\d{6}[a-d](?![a-z0-9])", "NI_NUMBER", None),
        (r"[a-z]{2}[ \t]?(?:\d[ \t]?){6}[a-d]", "NI_NUMBER", _labelled_ni),
        # Hyphens or dots (`AB-12-34-56-C`). With spaces outside them, only in
        # capitals: `on 12-03-48 a man` has the same letters.
        (r"(?<![a-z0-9])[a-z]{2}[.\-]?\d{2}(?P<sep>[.\-])\d{2}(?P=sep)\d{2}[.\-]?[a-d](?![a-z0-9])", "NI_NUMBER", None),
        (
            r"(?<![a-z0-9])(?-i:[A-Z]{2}) \d{2}(?P<sep>[.\-])\d{2}(?P=sep)\d{2} (?-i:[A-D])(?![a-z0-9])",
            "NI_NUMBER",
            None,
        ),
        # Any other country's number, eight digits or more with its code.
        (r"\+[1-9]\d{0,2}[ .\-]?(?:\(\d{1,4}\)[ .\-]?)?(?:\d[ .\-]?){6,11}\d(?![0-9])", "PHONE", _eight_digits),
        (rf"(?<![a-z0-9])\d{{1,2}}(?:st|nd|rd|th)[ \t]+of[ \t]+{_MONTHS},?[ \t]+{_YEAR}(?![0-9])", "DOB", None),
        (
            rf"(?<![a-z0-9])[a-z]{{1,2}}\d{{1,2}}[a-z]?[ \t]?\d(?!{_UNITS}(?![a-z]))"
            r"[abd-hjlnp-uw-z]{2}(?![a-z0-9])",
            "POSTCODE",
            None,
        ),
        (
            rf"(?<![a-z0-9])(?P<first>\d{{1,2}})[ \t.\-/]*{_MONTHS}[ \t.\-/,]*(?:{_YEAR}|\d{{2}}(?![0-9]))",
            "DOB",
            _named_month_date,
        ),
        (rf"(?P<first>{_YEAR}){_SEP}(?P<middle>\d{{1,2}}){_SAME}(?P<last>\d{{1,2}})", "DOB", _numeric_date),
        (rf"(?P<first>\d{{1,2}}){_SEP}(?P<middle>\d{{1,2}}){_SAME}(?P<last>{_YEAR})", "DOB", _numeric_date),
        (rf"(?P<first>\d{{1,2}})[ \t]+(?P<middle>\d{{1,2}})[ \t]+(?P<last>{_YEAR})", "DOB", _numeric_date),
        # A two-digit year says little, so this one stands clear of any decimal and version (`v2.1.22`).
        (
            rf"(?<![0-9])(?<![0-9][.,])(?<!\bv)(?<!\bversion )(?P<first>\d{{1,2}}){_SEP}(?P<middle>\d{{1,2}}){_SAME}(?P<last>\d{{2}})"
            r"(?![0-9])(?![.,/\-][0-9])",
            "DOB",
            _numeric_date,
        ),
        # A run with no separator at all is one number, taken whole by the last rules.
        (rf"{_EDGE}(?!\d{{10}})\(?(?:{_UK_PHONE})", "PHONE", None),
        (r"(?!\d{10})\d{3}\)?[ \t\-]*\d{3}[ \t\-]*\d{4}", "ID_NUMBER", None),
        (r"(?<![0-9])\d{8,}", "ID_NUMBER", None),
        # Shaped like a date, but no real day: hidden whether or not a label names it, as before 2026-12-20.
        (r"(?<![0-9])(?:\d{4}-\d{2}-\d{2}|\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4})(?![0-9])", "ID_NUMBER", None),
        # A record code, or a number glued to its label: `A1234567`, `Record1234567`.
        (r"(?<=[a-z])\d{6,}", "ID_NUMBER", None),
    )
)

#: Public reference numbers, never a person's: an rs id, a PubMed Central id, a DOI.
_REFERENCE_TOKEN = re.compile(r"rs\d+|pmc\d+|(?:doi:?)?10\.\d{4,9}/\S*", re.IGNORECASE)
#: A PubMed id is a bare number; its label says what it is.
_PMID_LABEL = re.compile(r"\b(?:pmid|pmcid|pubmed(?:[ \t]+id)?)[ \t]*[:#]?[ \t]*$", re.IGNORECASE)


def _reference(text: str, start: int, end: int) -> bool:
    """Whether a grown match is a public reference number rather than an identifier."""
    return bool(_REFERENCE_TOKEN.fullmatch(text, start, end)) or bool(
        _PMID_LABEL.search(text, max(0, start - 16), start)
    )

#: Characters that may join two alphanumeric pieces of ONE identifier.
_JOINERS = frozenset("/-._+@")
#: Punctuation that ends or opens a sentence or an aside, never an identifier.
_CLOSERS = frozenset(".,;:!?)]}\"'»”’>")
_OPENERS = frozenset("([{\"'«“‘<")
_POSSESSIVES = ("'s", "’s", "'", "’")
_ROUNDS = 3


def residual_spans(
    text: str, placeholders: list[tuple[int, int, str]]
) -> list[ResidualSpan]:
    """What the matchers left in `text`, given where their placeholders are.

    `placeholders` are (start, end, kind) in `text`'s own offsets. The result is
    sorted and non-overlapping, and never overlaps a placeholder except where a
    guessed run deliberately absorbs one.
    """
    covered = sorted((start, end, kind, False) for start, end, kind in placeholders)
    found: list[ResidualSpan] = []
    for span in _clean_shapes(text, covered):
        found.append(span)
    for _ in range(_ROUNDS):
        intervals = _merge(
            [(start, end, kind, guessed) for start, end, kind, guessed in covered]
            + [(span.start, span.end, span.kind, span.guessed) for span in found]
        )
        runs = _glued_runs(text, intervals) + _street_runs(text, intervals)
        if not runs:
            break
        found = _absorb(found, runs)
    return sorted(found, key=lambda span: span.start)


def _every_match(pattern: re.Pattern[str], text: str) -> Iterator[re.Match[str]]:
    """Matches that may overlap: `2024-88231943 476 5919` holds `024-8823194` and `943 476 5919`."""
    match = pattern.search(text)
    while match is not None:
        yield match
        match = pattern.search(text, match.start() + 1)


def _clean_shapes(text: str, covered: list[tuple[int, int, str, bool]]) -> list[ResidualSpan]:
    taken = [(start, end) for start, end, _, _ in covered]
    spans: list[ResidualSpan] = []  # sorted and disjoint
    for start, end in address_spans(text):
        if not _overlaps(taken, start, end):
            kind = "EMAIL" if "@" in text[start:end] else "URL"
            _add(spans, ResidualSpan(start, end, kind, False))
    # Before the shapes: a shape may be only part of what the label names.
    for number in labelled_numbers(text):
        if not _overlaps(taken, number.start, number.end) and not _inside(spans, number.start, number.end):
            _add(spans, ResidualSpan(number.start, number.end, number.kind, False))
    for pattern, kind, check in _SHAPES:
        for match in pattern.finditer(text) if check else _every_match(pattern, text):
            # Checked BEFORE the match is grown over its token: once one match
            # has taken a long token, every later match inside it is rejected
            # here in O(log n) instead of re-walking the token.
            if _overlaps(taken, match.start(), match.end()) or _inside(spans, match.start(), match.end()):
                continue
            if check is not None and not check(match):
                continue
            start, end = _extend(text, match.start(), match.end())
            if _overlaps(taken, start, end) or _reference(text, start, end):
                continue
            # A shape that had to be GROWN to reach its token's edges is glued
            # to something else with no separator: `LS9 7TF123456789`, or
            # `NHS No485777345622 Kingsway Avenue`, where the next value's house
            # number is in the run. Where one identifier ends is not known, so
            # this is a guess, not a clean redaction.
            _add(spans, ResidualSpan(start, end, kind, _joined(text, match, start, end)))
    return spans


#: A match that starts inside a four-digit number reads a year as an area code:
#: `12/03/2024 142 1385` is a date and two readings, not `024 142 1385`.
_FOUR_DIGITS = re.compile(r"(?<![0-9])\d{4}(?![0-9])")


def cut_groupings(text: str, removed: list[tuple[int, int, str]]) -> list[ResidualSpan]:
    """Each labelled number, and each grouping a removal took only part of, in the ORIGINAL text.

    `020 7946 0958h.nkemdirim@example.org` loses its last group to the email
    matcher, and `020 7946` beside a placeholder no longer has a shape. The
    grouping and every removal it touches become one guessed run.
    """
    taken = _union([(start, end) for start, end, _ in removed])
    spans: list[ResidualSpan] = []
    for number in labelled_numbers(text):
        met = _met(taken, number.start, number.end)
        if not met:
            # Read here as well as in the scrubbed text, where another removal
            # may have taken the label: `Her Hospital No.` is an organisation.
            _add(spans, ResidualSpan(number.start, number.end, number.kind, False))
        elif _cut_value(text, number, met, removed):
            _add(spans, ResidualSpan(min(number.start, met[0][0]), max(number.end, met[-1][1]), number.kind, True))
    for pattern, kind, check in _SHAPES:
        for match in pattern.finditer(text) if check else _every_match(pattern, text):
            start, end = match.span()
            met = _met(taken, start, end)
            if not met or not _digits_outside(text, start, end, met):
                continue
            if check is not None and not check(match):
                continue
            if any(four.start() < start < four.end() for four in _FOUR_DIGITS.finditer(text, max(0, start - 4), end)):
                continue
            if _reference(text, *_extend(text, start, end)):
                continue
            _add(spans, ResidualSpan(min(start, met[0][0]), max(end, met[-1][1]), kind, True))
    return spans


_RECORD_KINDS = frozenset({"MRN", "ACCOUNT", "PASSPORT", "DRIVING_LICENCE"})


def _cut_value(
    text: str, number: LabelledNumber, met: list[tuple[int, int]], removed: list[tuple[int, int, str]]
) -> bool:
    """Whether a removal took part of a labelled value, rather than all of it with readings after it.

    `DOB: 12/03/1948 138 102` is a whole date and two results. It is a part when
    digits are left BEFORE the removal, when what was taken is too short to be the
    value, when it is a record number, which has no length of its own (`MRN:
    123456 789`; `labelled_numbers` already stopped before any readings), when a
    phone number is still no longer than one, or when a shape rule for something
    else cut in (`phone 627 73 1117 17` read as an SSN).
    """
    if not _digits_outside(text, number.start, number.end, met):
        return False
    first_start, first_end = met[0]
    if _digit_count(text[number.start : max(number.start, first_start)]):
        return True
    if _digit_count(text[max(number.start, first_start) : min(number.end, first_end)]) < 6:
        return True
    if number.label in _RECORD_KINDS:
        return True
    if number.label == "PHONE" and _digit_count(text[number.start : number.end]) <= 11:
        return True
    return any(kind == "SSN" and start < number.end and end > number.start for start, end, kind in removed)


def _digit_count(text: str) -> int:
    return sum(character.isdigit() for character in text)


def _union(removed: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(removed):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        elif start < end:
            merged.append((start, end))
    return merged


def _met(taken: list[tuple[int, int]], start: int, end: int) -> list[tuple[int, int]]:
    """The removals overlapping `start:end`; `taken` is sorted and disjoint."""
    index = bisect_right(taken, start, key=lambda interval: interval[1])
    last = index
    while last < len(taken) and taken[last][0] < end:
        last += 1
    return taken[index:last]


def _digits_outside(text: str, start: int, end: int, met: list[tuple[int, int]]) -> bool:
    cursor = start
    for low, high in [*met, (end, end)]:
        if any(character.isdigit() for character in text[cursor:max(cursor, low)]):
            return True
        cursor = max(cursor, high)
    return False


def _first_ending_after(spans: list[ResidualSpan], start: int) -> int:
    index = bisect_right(spans, start, key=lambda span: span.start)
    return index - 1 if index and spans[index - 1].end > start else index


def _inside(spans: list[ResidualSpan], start: int, end: int) -> bool:
    index = _first_ending_after(spans, start)
    return index < len(spans) and spans[index].start <= start and end <= spans[index].end


def _add(spans: list[ResidualSpan], new: ResidualSpan) -> None:
    """Add a span, merging it with any it overlaps into one GUESSED run.

    Two shapes that share characters are two values glued together
    (`07700 900123QQ123456C`: the token `900123QQ123456C` belongs to both).
    Keeping only the first left `07700` legible.
    """
    low = high = _first_ending_after(spans, new.start)
    while high < len(spans) and spans[high].start < new.end:
        high += 1
    if low < high:
        met = spans[low:high]
        new = ResidualSpan(
            min(new.start, met[0].start), max(new.end, met[-1].end), met[0].kind, True
        )
    spans[low:high] = [new]


def _joined(text: str, match: re.Match[str], start: int, end: int) -> bool:
    """Whether growing the match took in ANOTHER digit-bearing piece.

    Letters on a digit run are part of one code (`A1234567`), which is redacted
    whole and settled. A digit beyond the shape is a second value glued on with
    no separator, and where the first one ends is not known.
    """
    return any(
        character.isdigit()
        for character in text[start : match.start()] + text[match.end() : end]
    )


def _extend(text: str, start: int, end: int) -> tuple[int, int]:
    """Grow a match over the rest of its token: `x12345678/B` is one value."""
    while start > 0 and (
        text[start - 1].isalnum()
        or (text[start - 1] in _JOINERS and start > 1 and text[start - 2].isalnum())
    ):
        start -= 1
    while end < len(text) and (
        text[end].isalnum()
        or (text[end] in _JOINERS and end + 1 < len(text) and text[end + 1].isalnum())
    ):
        end += 1
    return start, end


def _glued_runs(
    text: str, intervals: list[tuple[int, int, str, bool]]
) -> list[ResidualSpan]:
    """Each fragment glued to a removal, as one guessed run covering both."""
    runs: list[ResidualSpan] = []
    for index, (start, end, kind, _) in enumerate(intervals):
        floor = intervals[index - 1][1] if index else 0
        ceiling = intervals[index + 1][0] if index + 1 < len(intervals) else len(text)
        left = start
        while left > floor and not text[left - 1].isspace():
            left -= 1
        right = end
        while right < ceiling and not text[right].isspace():
            right += 1
        left_fragment = _trim_left(text, left, start)
        right_fragment = _trim_right(text, end, right)
        run_start = left_fragment if _is_fragment(text[left_fragment:start], left=True) else start
        run_end = right_fragment if _is_fragment(text[end:right_fragment]) else end
        if (run_start, run_end) != (start, end):
            runs.append(ResidualSpan(run_start, run_end, kind, True))
    return runs


_STREET_AFTER = re.compile(
    r"[ \t]+(?:[A-Z][A-Za-z'\-]*[ \t]+){1,4}"
    r"(?:Street|Road|Avenue|Lane|Drive|Boulevard|Court|Close|Way|Place|Terrace"
    r"|Crescent|Gardens?|Square|Highway|Parkway)(?![A-Za-z])"
)


def _street_runs(
    text: str, intervals: list[tuple[int, int, str, bool]]
) -> list[ResidualSpan]:
    """A street left beside the placeholder that took its house number.

    `NHS No485777345622 Kingsway Avenue` is a ten-digit NHS number with the
    house number `22` glued on; the digit run is redacted and `Kingsway Avenue`
    is left, a street with nothing to say it was ever part of an address.
    """
    runs: list[ResidualSpan] = []
    for index, (start, end, kind, _) in enumerate(intervals):
        ceiling = intervals[index + 1][0] if index + 1 < len(intervals) else len(text)
        street = _STREET_AFTER.match(text, end, ceiling)
        if street is not None:
            runs.append(ResidualSpan(start, street.end(), kind, True))
    return runs


def _trim_left(text: str, left: int, start: int) -> int:
    while left < start and text[left] in _OPENERS:
        left += 1
    return left


def _trim_right(text: str, end: int, right: int) -> int:
    while right > end and text[right - 1] in _CLOSERS:
        right -= 1
    fragment = text[end:right]
    for possessive in _POSSESSIVES:
        if fragment == possessive:
            return end
    return right


def _is_fragment(piece: str, *, left: bool = False) -> bool:
    """Whether a glued piece is identifier-shaped rather than punctuation or a word.

    A piece with no letter or digit is decoration (`@[MRN]` from `MRN: @RGT/...`)
    and identifies no one. A short piece with a field separator on the side
    that touches the placeholder is a label abbreviation: `No:[NHS]` from
    `NHS No：4857773456`, and `[NI_NUMBER]:NI` from `QQ123456C：NI Number`.
    Either is still a fragment if it carries a digit, an `@` or a `.`.
    """
    if not any(character.isalnum() for character in piece):
        return False
    if any(character.isdigit() or character in "@." for character in piece):
        return True
    near = piece[-1:] if left else piece[:1]
    if near in _FIELD_SEPARATORS:
        return False
    letters = sum(character.isalpha() for character in piece)
    return 0 < letters <= 2


_FIELD_SEPARATORS = frozenset(":：=#|")


def _absorb(found: list[ResidualSpan], runs: list[ResidualSpan]) -> list[ResidualSpan]:
    """`found` with each guessed run added, overlapping spans merged into it."""
    merged: list[ResidualSpan] = []
    for span in sorted([*found, *runs], key=lambda span: (span.start, -span.end)):
        if merged and span.start < merged[-1].end:
            previous = merged[-1]
            merged[-1] = ResidualSpan(
                previous.start,
                max(previous.end, span.end),
                previous.kind,
                previous.guessed or span.guessed,
            )
            continue
        merged.append(span)
    return merged


def _merge(
    intervals: list[tuple[int, int, str, bool]],
) -> list[tuple[int, int, str, bool]]:
    merged: list[tuple[int, int, str, bool]] = []
    for start, end, kind, guessed in sorted(intervals, key=lambda item: (item[0], -item[1])):
        if merged and start < merged[-1][1]:
            previous = merged[-1]
            merged[-1] = (previous[0], max(previous[1], end), previous[2], previous[3] or guessed)
            continue
        merged.append((start, end, kind, guessed))
    return merged


def _overlaps(taken: list[tuple[int, int]], start: int, end: int) -> bool:
    index = bisect_right(taken, (start, end))
    return (index > 0 and taken[index - 1][1] > start) or (
        index < len(taken) and taken[index][0] < end
    )
