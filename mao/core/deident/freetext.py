r"""Identifiers with no field label at all, matched by shape.

These rules are unchanged in substance from the ones the Wave 8 and Wave 10
adversarial reviews probed and could not break; they are moved here so that the
labelled path and the shape path stop sharing a regex list, which is how a fix
to one kept reopening the other.

Ordering is most-specific-first. A national insurance number must be tried
before the bare ten-digit rule, or its digits are consumed by it.

A bare name in arbitrary prose is not regex-detectable and is recorded as a
residual risk in the phase report. A name introduced by a relationship or a
clinical encounter is, and those are the shapes a referral letter actually uses.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from . import values
from .fields import is_ambiguous_person_label
from .lexicon import NOT_A_NAME_RE, has_clinical_head
from .report import Removal
from .text import join_lines, map_lines, split_lines

_TITLES = r"(?:Mr|Mrs|Ms|Miss|Mx|Dr|Prof(?:essor)?|Sir|Dame|Lord|Lady|Rev)"

_RELATION = (
    r"(?:wife|husband|spouse|partner|son|daughter|mother|father|brother|sister"
    r"|parents?|carer|caregiver|guardian|next\s+of\s+kin|neighbour|neighbor|friend)"
)
_ENCOUNTER = (
    r"(?:reviewed|saw|assessed|examined|met|admitted|discharged|referred"
    r"|consulted|treated|followed\s+up)"
)
# Eponyms and clinical vocabulary are the collision set for a name rule in a
# neurology letter: without this, "I reviewed Alzheimer's Disease guidance"
# redacts the disease.
_NAME_WORD = rf"(?!(?i:{NOT_A_NAME_RE})(?![A-Za-z]))[A-Z][a-z]+(?:-[A-Z][a-z]+)*"
# Two name-words minimum: one capitalised word after "saw" is far more often a
# place, an instrument or a drug than a patient.
_PERSON_NAME = rf"{_NAME_WORD}(?:[ \t]+[A-Z]\.)?(?:[ \t]+{_NAME_WORD})+"

_STREET = (
    r"(?i:street|road|avenue|lane|drive|boulevard|court|close|way|place|terrace"
    r"|crescent|gardens?|square|highway|parkway|st|rd|ave|blvd|ln|hwy|pkwy)"
)

def _nhs_number(match: re.Match[str]) -> str:
    """Redact ten digits only when they check out as an NHS number.

    Modulus 11: weight the first nine digits by 10..2, sum, take 11 minus the
    remainder mod 11; 11 means 0 and 10 means the number is invalid. A column of
    lab values passes the SHAPE and fails this, which is the whole point.
    """
    digits = [int(character) for character in match.group() if character.isdigit()]
    if len(digits) != 10:
        return match.group()
    total = sum(digit * weight for digit, weight in zip(digits[:9], range(10, 1, -1), strict=True))
    check = (11 - total % 11) % 11
    if check == 10 or check != digits[9]:
        return match.group()
    return "[NHS]"


def _cued_name(match: re.Match[str]) -> str:
    """Redact a name introduced by a relationship or an encounter — but only
    when the cue is unambiguous, or the name itself looks like one.

    `Carer Strain Index` is a validated instrument. `carer` is a relation cue
    and `Strain Index` is two capitalised words, so this rule rewrote it as
    `Carer [NAME]` and deleted the instrument's name from 276 generated
    documents. `Carer`, `Partner`, `Mother` and `Guardian` are ordinary clinical
    words; `wife`, `daughter`, `reviewed` and `saw` are not, and those keep
    working on shape alone so the prose coverage is not narrowed.
    """
    cue, gap = match.group(1), match.group(2)
    name = match.group()[len(cue) + len(gap) :]
    tokens = values.name_tokens(name, 0)
    if not tokens:
        return match.group()

    # The clinical head may sit just OUTSIDE the match, because `_NAME_WORD`
    # excludes clinical vocabulary and so stops before it: in `Next of Kin
    # Rockwood Frailty Scale` the rule matched `Rockwood Frailty` and `Scale`
    # was already excluded. Looking one token past the match is what tells a
    # relative's name from the instrument named after its author.
    #
    # The following word must be CAPITALISED to count. An instrument's name is
    # a title-case noun phrase — `Rockwood Frailty Scale` — whereas `Her
    # daughter Sarah Okonjo reports increasing confusion` continues into a
    # lower-case VERB that happens to share a stem with the head noun `report`.
    # Without the case test this rule stopped redacting real relatives' names.
    tail = match.string[match.end() :].lstrip(" \t")
    following = re.match(r"[^\W\d_]+", tail)
    if (
        following is not None
        and following.group()[:1].isupper()
        and has_clinical_head([following.group().lower()])
    ):
        return match.group()
    if values.is_clinical_phrase(name, tokens):
        return match.group()
    if is_ambiguous_person_label(cue) and not values.person_evidence(name, tokens):
        return match.group()
    return f"{cue}{gap}[NAME]"


#: A street after a date or an international number, whose last figures the address rule would read as its house
#: number. `Inferior ST elevation` is a heart tracing, not a street.
_THEN_STREET = (
    r"(?P<gap>[ \t]+)(?:(?:\d{1,5}[A-Za-z]?[ \t]+)?(?:[A-Z][A-Za-z'\-]*[ \t]+){1,4}"
    rf"(?!ST[ \t\-]+(?i:elevat|depress|segment|chang|deviat|T\b)){_STREET}\b\.?)"
)


def _street_after(match: re.Match[str]) -> str:
    """Take the street alone; the date or number before it is left for its own rule, so each keeps its own name."""
    return f"{match.string[match.start() : match.start('gap')]}{match.group('gap')}[ADDRESS]"


#: The day and month of a date, and telephone numbers by shape alone.
_DAY = r"(?:0?[1-9]|[12]\d|3[01])"
_MONTH = r"(?:0?[1-9]|1[0-2])"
_INTERNATIONAL = r"[ \t.\-]?\(?0?\)?[ \t.\-]?(?:\d[ \t.\-]?){9,10}\d\b"  # after 0044 or +44
_UK_NUMBER = r"\(?\b0(?!\.\d)\)?(?:[ \t.\-]?\d\)?){9,10}\b"

#: The spellings of a date added after 6506ebdd (the ones it knew were matched before any telephone number).
_ADDED_DATE = re.compile(
    rf"\b(?:(?:19|20)\d{{2}}[/.]{_MONTH}[/.]{_DAY}|{_DAY}([ \t.]){_MONTH}\1(?:19|20)\d{{2}}"
    rf"|{_DAY}[\-/.]?(?i:{values._MONTHS})[\-/.]?(?:19|20)\d{{2}}"
    r"|(?:0[1-9]|[12]\d|3[01])(?:0[1-9]|1[0-2])(?:19|20)\d{2})\b"
)


def _number_beside_a_date(match: re.Match[str]) -> str:
    """A date and the number written beside it, where together they read as a telephone number.

    `16.03.1945 40390 35533` used to go as `16.[PHONE] 35533`. The date rules took the date alone and left all of
    the patient's number (2026-12-23 review). Without such a date inside it this is not the rule that decides.
    Accepted cost: a result written straight after such a date goes too, where the digits add up to a telephone
    number: `MMSE 01.02.2024 28/30`, `Na 02.03.2024 138`. With a word between (`12.03.2024 BP 120/80`) it stays.
    """
    text, before, after = match.group(), match.group("before") or "", match.group("after") or ""
    dates = [date.span() for date in _ADDED_DATE.finditer(text)]
    if not dates:
        return text
    kept_before = before if all(start >= len(before) for start, _ in dates) else ""
    kept_after = after if all(end <= len(text) - len(after) for _, end in dates) else ""
    return f"{kept_before}[PHONE]{kept_after}"


_RULES: list[tuple[str, str | Callable[[re.Match[str]], str]]] = [
    # --- structured national identifiers ---
    (r"\b\d{3}-\d{2}-\d{4}\b", "[SSN]"),
    (r"\b\d{2}[A-Z]\d{6}[A-Z]\b", "[MEDICARE]"),
    # UK National Insurance number, closed up or spaced. Matched by SHAPE, not
    # validated against the real prefix rules: `QQ123456C` is HMRC's own example
    # and would fail a valid-prefix check, yet it is exactly what turns up in
    # referral letters. Redacting a near-miss costs nothing; missing a real one
    # is a disclosure.
    (rf"\b{values.NI_NUMBER}", "[NI_NUMBER]"),
    # An NHS number is ten digits with a modulus-11 check digit. Validating it
    # is what separates a real one from a column of lab values: `138 102 2024`
    # became `[NHS]`, which deletes three clinical numbers and asserts a removal
    # that never happened. De-identification is not validation in general — a
    # near-miss NI number is still redacted, because missing a real one is a
    # disclosure — but here the shape is SO common in clinical data that the
    # false-positive cost is the larger one.
    # A spaced 3-3-4 ten-digit number is an NHS number AND a North American
    # phone number. Nothing in the string distinguishes them, so the order here
    # is a judgement, not a fact, and it is recorded as one:
    #
    #   NHS first  — a valid modulus-11 checksum wins. Roughly one NANP number
    #                in eleven passes by chance and is typed `[NHS]` (measured
    #                20/200), which is a (b4) mislabelling with no disclosure:
    #                the digits are removed either way.
    #   NANP first — every real NHS number in this UK clinical system is typed
    #                `[PHONE]`, which is the same class of error against the
    #                identifier the domain actually cares about, and far more
    #                often.
    #
    # NHS wins because this is a UK clinical system and its own patient
    # identifier should be named correctly. The residual is recorded as
    # NON_BLOCKING rather than hidden.
    # The international dialling prefixes written out: `0044` and `001`. Ahead
    # of every digit-group rule, which would otherwise take `212 555 0147` and
    # leave `001`, or read `0044 7700 90` as a short UK number.
    # The street first, because an eleventh digit may be its house number: `0044 7700 900123 3 Church Ln`.
    (rf"\b0044{_INTERNATIONAL}{_THEN_STREET}", _street_after),
    (rf"\b0044{_INTERNATIONAL}", "[PHONE]"),
    (r"\b001[-. \t]?\(?\d{3}\)?[-. \t]?\d{3}[-. \t]?\d{4}\b", "[PHONE]"),
    (r"\b(?:\d{3}[ \t]){2}\d{4}\b", _nhs_number),
    (r"\b[2-9]\d{2}[ \t][2-9]\d{2}[ \t]\d{4}\b", "[PHONE]"),
    # The closed-up form keeps its unconditional rule. Ten CONTIGUOUS digits is
    # not a clinical quantity — the spaced 3-3-4 form is the one that collides
    # with a column of lab values, and it is the only one gated on the checksum.
    (r"\b\d{10}\b", "[NHS_ID]"),
    # Nine bare digits is not a clinical quantity — doses, scores and lab values
    # are orders of magnitude shorter — so the false-positive cost is low.
    (r"\b\d{9}\b", "[ID_NUMBER]"),
    (r"\b[A-Z]{2,4}-\d{2,4}-\d{4,8}\b", "[ACCOUNT]"),

    # --- further HIPAA Safe Harbor categories ---
    #
    # Eight of the eighteen categories had no rule at all, and 13 of 15 probes
    # leaked on the plainest `Label: value` layout — the one shape every earlier
    # wave DID handle. Coverage of layouts had been mistaken for coverage of
    # identifiers.
    #
    # Each of these is a well-specified format matched by its own shape, not a
    # guess: a fixed list of FORMATS is a different thing from a fixed list of
    # layouts, because a format is defined by the body that issues it.
    (r"\b\d{3}[ \t]\d{2}[ \t]\d{4}\b", "[SSN]"),                    # 078 05 1120
    (r"\b\d[A-Z]{2}\d[-. ]?[A-Z]{2}\d[-. ]?[A-Z]{2}\d{2}\b", "[MEDICARE]"),  # MBI
    (r"\b[A-Z]{2,3}\d{6,9}\b(?![A-Za-z0-9])", "[PASSPORT]"),        # GBR123456789
    (r"\b[A-Z]{5}\d{6}[A-Z0-9]{5}\b", "[DRIVING_LICENCE]"),         # DVLA
    (r"\b[A-Z]{2}\d{2}[ \t]?(?:[A-Z0-9]{4}[ \t]?){2,7}[A-Z0-9]{1,4}\b", "[IBAN]"),
    (r"\b(?:\d{1,3}\.){3}\d{1,3}\b", "[IP_ADDRESS]"),
    (r"\b(?:SN|S/N|Serial)[ \t]*[-:#]?[ \t]*[A-Z0-9][A-Z0-9\-]{4,}\b", "[DEVICE_ID]"),
    (r"\bhttps?://\S+", "[URL]"),

    # --- dates ---
    #
    # The spellings below the first were measured leaking in prose by the
    # 2026-12-19 privacy review: spaced (`12 03 1948`), closed up (`19480312`,
    # `12Mar1948`), dotted (`12.03.1948`) and ISO with slashes. The eight-digit
    # forms require a real month and day, so a lab accession number of eight
    # digits that is not a calendar date is left to the digit-run residual.
    # Owner ruling 2026-12-20: only a valid day and month count, so a range or a
    # score (`32/13/1948`, `1948-13-40`) is never a date.
    (r"\b(?:19|20)\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])\b", "[DOB]"),
    # A date and the street after it: `12.03.1948 High St` used to go as `12.03.[ADDRESS]` (2026-12-23 review).
    (rf"\b(?:{_DAY}(?:[ \t]{_MONTH}[ \t]|\.{_MONTH}\.)(?:19|20)\d{{2}}|(?:19|20)\d{{2}}[/.]{_MONTH}[/.]{_DAY}"
     rf"|{_DAY}[\-/.](?i:{values._MONTHS})[\-/.](?:19|20)\d{{2}}){_THEN_STREET}", _street_after),
    # `before` and `after` are the rest of a date that the number starts or ends inside.
    (rf"(?P<before>\b(?:{_DAY}[ \t.]|(?:19|20)\d{{2}}[/.](?:{_MONTH}[/.])?))??{_UK_NUMBER}"
     rf"(?P<after>[/.]{_MONTH}[/.]{_DAY}\b|(?:[ \t.]{_MONTH})?[ \t.](?:19|20)\d{{2}}\b"
     rf"|[\-/.]?(?i:{values._MONTHS})[\-/.]?(?:19|20)\d{{2}}\b)?", _number_beside_a_date),
    (r"\b(?:19|20)\d{2}[/.](?:0?[1-9]|1[0-2])[/.](?:0?[1-9]|[12]\d|3[01])\b", "[DOB]"),
    (r"\b(?:0?[1-9]|[12]\d|3[01])[ \t](?:0?[1-9]|1[0-2])[ \t](?:19|20)\d{2}\b", "[DOB]"),
    (r"\b(?:0?[1-9]|[12]\d|3[01])\.(?:0?[1-9]|1[0-2])\.(?:19|20)\d{2}\b", "[DOB]"),
    (r"\b(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\b", "[DOB]"),
    (r"\b(?:0[1-9]|[12]\d|3[01])(?:0[1-9]|1[0-2])(?:19|20)\d{2}\b", "[DOB]"),
    (rf"\b(?:0?[1-9]|[12]\d|3[01])[\-/.]?(?i:{values._MONTHS})[\-/.]?(?:19|20)\d{{2}}\b", "[DOB]"),
    # Day/month or month/day: a US date is still a date.
    (r"\b(?:(?:0?[1-9]|[12]\d|3[01])[/-](?:0?[1-9]|1[0-2])|(?:0?[1-9]|1[0-2])[/-](?:0?[1-9]|[12]\d|3[01]))"
     r"[/-](?:\d{2}|\d{4})\b", "[DOB]"),
    (rf"\b\d{{1,2}}(?:st|nd|rd|th)?[ \t]+{values._MONTHS}\.?,?[ \t]+\d{{4}}\b", "[DOB]"),
    (rf"\b{values._MONTHS}\.?[ \t]+\d{{1,2}}(?:st|nd|rd|th)?,?[ \t]+\d{{4}}\b", "[DOB]"),

    # --- contact details ---
    #
    # `[ \t]` throughout, never `\s`. `\s` matches a newline, and these rules
    # used to run over the whole document at once, so a column of lab values
    # (`138\n102\n2024`) collapsed into one `[PHONE]` and two lines of clinical
    # data were DELETED. `redact_by_shape` is now applied line by line as well,
    # so this is belt and braces rather than the only guard.
    # The lookbehind is load-bearing for PERFORMANCE, not for correctness.
    # Without it the engine restarts the greedy local-part scan at every
    # character of every token and only then discovers there is no `@`, which is
    # quadratic: 8.2 seconds on one 60 KB line, and `_extract_pdf_text` puts no
    # size cap on an uploaded report. Anchoring the start to a token boundary
    # makes each position O(1) to reject.
    (
        r"(?<![a-zA-Z0-9_.+-])[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+",
        "[EMAIL]",
    ),
    # Any UK area-code length: 020 (London), 028 (Belfast), 029 (Cardiff) all
    # leaked because the rule demanded 3-4 digits after the leading zero.
    # The digit separator is `[ \t.-]` and the area code may be parenthesised.
    # Permitting only space and tab left three real UK spellings leaking —
    # `(01234) 567890`, `020-7946-0958`, `(020) 7946 0958` — all ordinary
    # letterhead content, none of them exotic.
    (rf"\+44{_INTERNATIONAL}{_THEN_STREET}", _street_after),
    (rf"\+44{_INTERNATIONAL}", "[PHONE]"),
    # Never a decimal: `0.707 61.1 0.270` is a confidence limit and two results.
    (_UK_NUMBER, "[PHONE]"),
    # Space-separated North American form. Removing it to stop `138 102 2024`
    # becoming `[PHONE]` traded a false placeholder for a RAW DISCLOSURE: real
    # US numbers in prose then leaked, 186/200. Under the agreed policy an
    # ambiguous shape is redacted, not left; the lab-value collision is bounded
    # by requiring a plausible NANP area and exchange code (neither starts 0 or 1).
    (r"\b[2-9]\d{2}[ \t][2-9]\d{2}[ \t]\d{4}\b", "[PHONE]"),
    # A North American number needs a real telephone separator — parentheses, a
    # dash, a dot, or a +1 country code. SPACE-separated 3-3-4 is not accepted,
    # because that is also what a column of lab values looks like: `138 102 2024`
    # became `[PHONE]`, deleting three clinical numbers and asserting a removal
    # that never happened. UK numbers are unaffected; they start 0 or +44 and
    # have their own rules above.
    (r"\+1[-. \t]?\(?\d{3}\)?[-. \t]?\d{3}[-. \t]?\d{4}\b", "[PHONE]"),
    (r"\(\d{3}\)[-. \t]?\d{3}[-. \t]?\d{4}\b", "[PHONE]"),
    (r"\b\d{3}[-.]\d{3}[-.]\d{4}\b", "[PHONE]"),
    (r"\b[A-Z]{1,2}\d{1,2}[A-Z]?[ \t]?\d[A-Z]{2}\b", "[POSTCODE]"),
    # Typed in lower case (`ls9 7tf`). The inward letters are Royal Mail's real
    # alphabet (no C, I, K, M, O, V), and dose units are excluded by name, so
    # `x2 5ml` and `q4 6hr` are not postcodes.
    (
        r"\b(?i:[a-z]{1,2}\d{1,2}[a-z]?[ \t]?\d(?!(?:mg|ml|kg|hr|mm|cm|bd|od)\b)"
        r"[abd-hjlnp-uw-z]{2})\b",
        "[POSTCODE]",
    ),

    # --- addresses ---
    (
        rf"\b\d{{1,5}}[A-Za-z]?[ \t]+(?:[A-Z][A-Za-z'\-]*[ \t]+){{1,4}}{_STREET}\b\.?",
        "[ADDRESS]",
    ),
    (r"\b(?i:flat|apt|apartment|unit|suite)[ \t]*\d+[A-Za-z]?\b", "[ADDRESS]"),

    # --- names in prose ---
    (
        rf"\b{_TITLES}\.?[ \t]+[A-Z][A-Za-z'\-]*"
        r"(?:[ \t]+(?:[A-Z]\.|[A-Z][A-Za-z'\-]*)){0,3}",
        "[NAME]",
    ),
    (rf"\b((?i:{_RELATION}))([ \t]+){_PERSON_NAME}\b", _cued_name),
    (rf"\b((?i:{_ENCOUNTER}))([ \t]+){_PERSON_NAME}\b", _cued_name),

    # --- named healthcare organisations (letterheads) ---
    #
    # Narrowly anchored on the organisation suffix. A general "two capitalised
    # words" rule would shred clinical vocabulary — "Alzheimer's Disease",
    # "Scheltens Scale", "Amyloid PET" — for no privacy gain.
    (
        r"\b(?:[A-Z][A-Za-z'\-]*[ \t]+){1,3}"
        r"(?:Surgery|Clinic|Practice|Hospital|Infirmary|Medical\s+(?:Centre|Center))\b",
        "[ORGANISATION]",
    ),
    # A National Insurance number in lower case. Last, because ordinary words have its shape: ahead of the address
    # and name rules it took `at 1430 22b` from `at 1430 22b High St` and `Ng 1971 50a` from `daughter Mary Ng 1971
    # 50a Elm Rd`, and left the street and the forename (2026-12-23 review).
    (rf"\b{values.NOT_A_COUNT}(?i:[a-z]{{2}}[ \t]?(?:\d[ \t]?){{6}}[a-d])\b", "[NI_NUMBER]"),
]

_COMPILED: list[tuple[re.Pattern[str], str | Callable[[re.Match[str]], str]]] = [
    (re.compile(pattern), replacement) for pattern, replacement in _RULES
]


_PLACEHOLDER_RE = re.compile(r"\[([A-Z_]+)\]")


def _redact_line(line: str, removed: list[Removal] | None = None, index: int = 0) -> str:
    """Apply every shape rule to one line, recording what each one removed.

    The removal is captured by comparing the match against its replacement, so
    a rule that declines to substitute — `_nhs_number` returning the digits
    unchanged when the checksum fails, `_cued_name` returning an instrument's
    name — records nothing. That is the correct behaviour: a placeholder was not
    emitted, so nothing was removed, and claiming otherwise would put clinical
    text into a record that downstream treats as identifiers.
    """
    for pattern, replacement in _COMPILED:
        if removed is None:
            line = pattern.sub(replacement, line)
            continue

        # `rule` is bound as a default rather than closed over. The call below
        # happens inside this iteration so the closure would be correct today,
        # but a rule that captured the loop variable is one refactor away from
        # applying the LAST rule's replacement to every pattern — and a silent
        # mis-typed placeholder is a (b4) failure.
        def _substitute(match: re.Match[str], rule=replacement) -> str:
            produced = rule(match) if callable(rule) else rule
            if produced != match.group():
                kind = _PLACEHOLDER_RE.search(produced)
                removed.append(
                    Removal(
                        kind=kind.group(1) if kind else "UNKNOWN",
                        value=match.group(),
                        line=index,
                    )
                )
            return produced

        line = pattern.sub(_substitute, line)
    return line


@dataclass(frozen=True)
class ShapeSpan:
    """One span a shape rule replaced, in absolute offsets of the input text."""

    start: int
    end: int
    kind: str
    replacement: str


def shape_spans(text: str) -> list[ShapeSpan]:
    r"""Every span the shape rules would replace, WITHOUT rewriting anything.

    The rules are applied in order and each one runs on the previous one's
    output, which is deliberate — a national insurance number must be consumed
    before the bare ten-digit rule sees its digits. That composition is what
    makes a span's position drift, so the position is carried rather than
    recomputed: each character of the working line remembers which range of the
    ORIGINAL line it stands for, and a match that lands partly inside an earlier
    replacement widens to cover the whole of it.

    Without this the offsets would be those of an intermediate string nothing
    downstream has, and mapping a redaction back onto the immutable source would
    be impossible for every rule after the first.
    """
    found: list[ShapeSpan] = []
    contents, terminators = split_lines(text)
    position = 0
    for content, terminator in zip(contents, terminators, strict=True):
        found.extend(
            ShapeSpan(
                start=position + span.start,
                end=position + span.end,
                kind=span.kind,
                replacement=span.replacement,
            )
            for span in _line_spans(content)
        )
        position += len(content) + len(terminator)
    return found


def _common_prefix(matched: str, produced: str) -> int:
    limit = min(len(matched), len(produced))
    index = 0
    while index < limit and matched[index] == produced[index]:
        index += 1
    return index


def _common_suffix(matched: str, produced: str) -> int:
    limit = min(len(matched), len(produced))
    index = 0
    while index < limit and matched[-1 - index] == produced[-1 - index]:
        index += 1
    return index


def _line_spans(line: str) -> list[ShapeSpan]:
    """Apply every shape rule to one line, tracking where each span began."""
    working = line
    #: For each character of `working`, the original range it stands for.
    origin: list[tuple[int, int]] = [(index, index + 1) for index in range(len(line))]
    claimed: list[ShapeSpan] = []

    for pattern, replacement in _COMPILED:
        # A forward cursor, never a rescan. `re.sub` does not re-examine what it
        # has already written, and a rescan here would both diverge from it and
        # risk a rule whose own placeholder re-matches it looping forever.
        cursor = 0
        while cursor <= len(working):
            match = pattern.search(working, cursor)
            if match is None:
                break
            produced = replacement(match) if callable(replacement) else replacement
            start, end = match.span()
            if produced == match.group():
                cursor = max(end, start + 1)
                continue
            # A rule may KEEP part of what it matched. `_cued_name` rewrites
            # `daughter Sarah Okonkwo` as `daughter [NAME]`, and recording the
            # whole match as replaced made the removal record claim that the
            # word `daughter` had been removed too. The record is what the
            # run-scoped egress backstop compares outgoing text against, so an
            # over-wide record is a backstop watching a string that never
            # existed in the output. Narrow to what actually changed.
            kept_head = _common_prefix(match.group(), produced)
            kept_tail = _common_suffix(
                match.group()[kept_head:], produced[kept_head:]
            )
            covered = origin[start + kept_head : end - kept_tail]
            if covered:
                span_start = min(item[0] for item in covered)
                span_end = max(item[1] for item in covered)
                kind = _PLACEHOLDER_RE.search(produced)
                claimed = [
                    span
                    for span in claimed
                    if not (span.start >= span_start and span.end <= span_end)
                ]
                claimed.append(
                    ShapeSpan(
                        start=span_start,
                        end=span_end,
                        kind=kind.group(1) if kind else "UNKNOWN",
                        # The CHANGED part only, to match the narrowed span.
                        # Keeping the whole replacement against a narrowed span
                        # would write the retained prefix out twice.
                        replacement=produced[kept_head : len(produced) - kept_tail],
                    )
                )
            else:
                span_start = span_end = origin[start][0] if start < len(origin) else 0
            # What the rule kept still stands for itself, so a later rule that takes it (the date before a street)
            # claims its own characters and not the ones already replaced.
            working = working[:start] + produced + working[end:]
            origin = (
                origin[: start + kept_head]
                + [(span_start, span_end)] * (len(produced) - kept_head - kept_tail)
                + origin[end - kept_tail :]
            )
            cursor = max(start + len(produced), start + 1)
    return sorted(claimed, key=lambda span: (span.start, span.end))


def redact_by_shape_with_report(text: str) -> tuple[str, list[Removal]]:
    """`redact_by_shape`, plus the record of what it replaced."""
    removed: list[Removal] = []
    contents, terminators = split_lines(text)
    rewritten = [
        _redact_line(content, removed, index)
        for index, content in enumerate(contents)
    ]
    return join_lines(rewritten, terminators), removed


def redact_by_shape(text: str) -> str:
    """Replace identifiers that no field label introduces.

    Applied LINE BY LINE. Run over the whole document these rules could and did
    join lines — `\\s` matches `\\n`, so a column of numbers became one
    `[PHONE]` and the lines between were deleted. `layout` guaranteed it never
    joined a line; this pass did not, and the module docstring claimed the
    guarantee for the whole scrubber. Going through `map_lines` makes the claim
    true by construction instead of by inspection of each rule.
    """
    return map_lines(text, _redact_line)
