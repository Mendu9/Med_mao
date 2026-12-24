"""The deterministic lexical entailment baseline. Standard library only.

It is built to avoid one error, a false ``ENTAILED``, and accepts missing paraphrases to do so:

* ``ENTAILED`` needs the sentences of the claim to be whole, consecutive sentences of the span: the same words in the
  same order, after normalisation and a small synonym table. A span sentence may add only a reporting frame that
  asserts it ("The trial showed that ..."). Anything after the claim's words is refused: "and diabetes" narrows or
  reverses a claim that stops before it. Word overlap alone never gives ``ENTAILED``.
* ``CONTRADICTED`` needs high two-way word overlap with one clause first, then exactly one disagreement in polarity,
  direction or number, with no hedge and no restriction the other side lacks.
* Anything else is ``NOT_ENTAILED``.

Score: 1.0 when entailed, 0.0 when contradicted, otherwise half the share of the claim's content words found in the
span. So a score above 0.5 and ``ENTAILED`` always coincide, and no threshold on the score can overrule the verdict.

The method identity carries a digest of :func:`configuration`: every rule table, and this file's own source. Any
edit here moves the identity.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections.abc import Iterator, Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import NamedTuple

from mao.entailment.base import EntailmentResult, TextTooLong, Verdict

VERSION = "0.1.0"

#: Share of content words both ways for a claim and a clause to be about the same statement (one word in five may
#: differ). Below it a negation or number proves nothing. Chosen by hand; the basis is in the baseline report.
TOPICAL_OVERLAP = 0.8
#: The most a verdict other than ENTAILED can score.
UNSUPPORTED_SCORE_CEILING = 0.5
#: Longer text is refused, never truncated: the part cut off could be the negation.
MAX_CLAIM_CHARS = 2_000
MAX_SPAN_CHARS = 20_000

STOPWORDS = frozenset(
    "a an the is are was were be been being am do does did has have had it its this that these those there here "
    "and or so then as of to in on at by for with from into than true evidence will shall".split())
NEGATION = frozenset(
    "not no never cannot neither nor none nobody nothing non without fail fails failed failing lack lacks lacked "
    "lacking absence absent unable false untrue incorrect wrong refute refutes refuted disprove disproved disproven "
    "debunked retracted withdrawn myth misconception contrary denied denies rejected hardly rarely scarcely barely "
    "seldom".split())
HEDGES = frozenset(
    "may might could can would perhaps maybe likely unlikely if whether thought preliminary unproven unconfirmed "
    "claim claims claimed expected question questionable questioned disagree disagreed say says said argue argues "
    "argued contend contends contended according reportedly sometimes occasionally partly partially".split())
#: Words that take a statement back wherever in the span they stand.
REFUTATIONS = frozenset(
    "false untrue incorrect refute refutes refuted disprove disproved disproven debunked retracted withdrawn myth "
    "misconception".split())
HEDGE_PREFIXES = ("hypothes", "suggest", "specul", "uncertain", "unclear", "unknown", "possib", "potential", "presum",
                  "alleg", "purport", "doubt", "disput", "theor", "appear", "seem", "believ", "propos", "assum",
                  "probab", "conjectur")
HEDGE_PHRASES = (("no", "evidence"), ("not", "known"), ("not", "clear"), ("not", "established"), ("not", "proven"))
RESTRICTORS = frozenset(
    "in among amongst for with without when where if only during after before within under versus vs compared than "
    "by at on over to from except excluding unless provided given until while whereas although though but despite "
    "aged using via per because as of against through between beyond alone combined respectively".split())
CLAUSE_BREAKS = frozenset(", ; but although though while whereas however and or".split())
CONTRAST = frozenset("however but yet nevertheless nonetheless still unfortunately".split())
ANAPHORA = frozenset("this that these those it they such which".split())
EXCEPTIONS = frozenset("not except only unless but".split())
APPROXIMATE = frozenset("about approximately around nearly roughly almost circa ~ \u2248 \u00b1".split())
#: Stems of opposite direction or quality, as (one side, other side).
OPPOSITES = (
    (("increas", "rais", "elevat", "higher", "rise", "ris"), ("reduc", "decreas", "lower", "declin", "diminish")),
    (("improv",), ("worsen", "deteriorat")),
    (("effectiv",), ("ineffectiv",)),
    (("saf",), ("unsaf",)),
    (("better",), ("wors",)),
    (("positiv",), ("negativ",)),
    (("superior",), ("inferior",)),
    (("indicat",), ("contraindicat",)),
)
SYNONYMS = {"lowers": "reduces", "decreases": "reduces", "lowered": "reduced", "decreased": "reduced",
            "raises": "increases", "raised": "increased", "renal": "kidney"}
PHRASE_SYNONYMS = {"heart attack": "myocardial infarction", "heart attacks": "myocardial infarctions"}
NUMBER_WORDS = {w: i for i, w in enumerate(
    "two three four five six seven eight nine ten eleven twelve".split(), start=2)}
COMPARATORS = {
    "no less than": "\u2265", "not less than": "\u2265", "no fewer than": "\u2265", "at least": "\u2265",
    "no more than": "\u2264", "not more than": "\u2264", "at most": "\u2264", "up to": "up-to",
    "less than": "<", "fewer than": "<", "more than": ">", "greater than": ">",
}
#: Written folded; a unit in text keeps its case ("mU" is not "MU"), apart from the l/L of litre.
UNITS = frozenset(
    "% g kg mg \u03bcg ng pg l dl ml \u03bcl fl mol mmol \u03bcmol nmol pmol meq iu u mu ku mmhg kpa bpm s sec min h hr "
    "hour hours d day days wk week weeks month months y yr year years kcal kj cm mm m \u03bcm nm hz ms gy msv".split())
UNIT_ALIASES = {"mcg": "\u03bcg", "ug": "\u03bcg", "percent": "%"}
#: A full stop after one of these is not a sentence end. Over-listing only costs a missed split.
ABBREVIATIONS = frozenset(
    "sig ref refs vs v etc cf al approx dr mr mrs ms prof fig figs no nos resp ca incl excl pts pt st inc ltd co corp "
    "llc plc phd md dvm rn jr sr gen gov rev hon dept univ assoc vol ed eds pp ser suppl ver est max min avg tab "
    "cap inj sol wt ht eg ie viz jan feb mar apr jun jul aug sep sept oct nov dec".split())
#: What may precede a quoted clause: a reporting frame that asserts it. Anything else could deny or qualify it.
ASSERTING_FRAME = (r"(?:(?:the|this|these|our) )?(?:trial|study|studies|results|data|authors|findings|we) "
                   r"(?:show|shows|showed|found|demonstrate|demonstrates|demonstrated|confirm|confirmed|concluded) that")

_FRAME = re.compile(ASSERTING_FRAME)
_SUPERSCRIPT = str.maketrans("\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u207b", "0123456789-")
_SUPERSCRIPT_RUN = re.compile("[\u2070\u00b9\u00b2\u00b3\u2074-\u2079\u207b]+")
_DASHES = re.compile("[\u2010-\u2013\u2212\ufe58\ufe63\uff0d]")
_NUM = r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\d,])|\d+(?:\.\d+)?)"
_BEFORE_NUMBER = rf"(?=\s*-?{_NUM})"
_COMPARATOR = re.compile(
    r"\b(" + "|".join(sorted((k.replace(" ", r"\s+") for k in COMPARATORS), key=len, reverse=True)) + r")\b"
    + _BEFORE_NUMBER, re.IGNORECASE)
_BETWEEN = re.compile(rf"\bbetween\s+({_NUM})\s+and\s+({_NUM})", re.IGNORECASE)
_TO_RANGE = re.compile(rf"(?<!\S)(?<!from )({_NUM})\s+to\s+({_NUM})", re.IGNORECASE)
_TOKEN = re.compile(
    rf"(?P<range>(?<![\w.]){_NUM}\s*-\s*{_NUM}(?![\d.]*\d))"
    rf"|(?P<num>(?:(?<![^\s(\[=<>\u2264\u2265~])-)?{_NUM})"
    r"|(?P<word>[^\W\d_]\w*(?:['/-]\w+)*)|(?P<sym>\S)")
_DOTTED = re.compile(r"[^\W\d]+(?:\.[^\W\d]+)+")                       # "i.v", "Ph.D"
_SENTENCE_END = re.compile(r"(?<![.!?])([.!?]+)(?=\s+[^\W\da-z_]|\s*\Z)")     # never before a digit


class _Interval(NamedTuple):
    low: Decimal | float
    low_open: bool
    high: Decimal | float
    high_open: bool

    def disjoint(self, other: _Interval) -> bool:
        for a, b in ((self, other), (other, self)):
            if a.high < b.low or (a.high == b.low and (a.high_open or b.low_open)):
                return True
        return False


class _Token(NamedTuple):
    key: str
    bounds: tuple[Decimal, Decimal] | None = None


class _Quantity(NamedTuple):
    interval: _Interval
    unit: str


_Tokens = tuple[_Token, ...]
_Keys = tuple[str, ...]


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------

def source_digest(source: bytes) -> str:
    """The sha256 of *source*, the same on a CRLF and an LF checkout."""
    return hashlib.sha256(source.replace(b"\r\n", b"\n")).hexdigest()


def configuration() -> dict[str, object]:
    """Every rule table and the digest of this source file, as canonical-JSON data."""
    return {
        "source_sha256": source_digest(Path(__file__).read_bytes()),
        "max_claim_chars": MAX_CLAIM_CHARS, "max_span_chars": MAX_SPAN_CHARS,
        "version": VERSION, "topical_overlap": TOPICAL_OVERLAP, "score_ceiling": UNSUPPORTED_SCORE_CEILING,
        "stopwords": sorted(STOPWORDS), "negation": sorted(NEGATION), "hedges": sorted(HEDGES),
        "hedge_prefixes": list(HEDGE_PREFIXES), "hedge_phrases": [list(p) for p in HEDGE_PHRASES],
        "restrictors": sorted(RESTRICTORS), "clause_breaks": sorted(CLAUSE_BREAKS), "contrast": sorted(CONTRAST),
        "anaphora": sorted(ANAPHORA), "refutations": sorted(REFUTATIONS),
        "dotted_abbreviation": _DOTTED.pattern, "exceptions": sorted(EXCEPTIONS), "approximate": sorted(APPROXIMATE),
        "opposites": [[list(a), list(b)] for a, b in OPPOSITES], "synonyms": dict(SYNONYMS),
        "phrase_synonyms": dict(PHRASE_SYNONYMS), "number_words": dict(NUMBER_WORDS),
        "comparators": dict(COMPARATORS), "units": sorted(UNITS), "unit_aliases": dict(UNIT_ALIASES),
        "abbreviations": sorted(ABBREVIATIONS), "asserting_frame": ASSERTING_FRAME,
        "token_pattern": _TOKEN.pattern, "sentence_pattern": _SENTENCE_END.pattern,
    }


def identity(config: Mapping[str, object]) -> str:
    """The IDENT-1 identity of the baseline under *config*."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return f"component:verifier/lexical-entailment@{VERSION}#{hashlib.sha256(canonical.encode()).hexdigest()[:12]}"


METHOD = identity(configuration())


# ---------------------------------------------------------------------------
# Text to tokens
# ---------------------------------------------------------------------------

def _compat(char: str) -> str:
    """NFKC for one character. A non-decimal digit form ("\u00bd", "\u2460") must not run into the digits beside it."""
    if unicodedata.category(char) == "Cf":
        return ""
    folded = unicodedata.normalize("NFKC", char)
    return f" {folded} " if unicodedata.category(char) == "No" else folded


def _normalise(text: str) -> str:
    text = _SUPERSCRIPT_RUN.sub(lambda m: "^" + m[0].translate(_SUPERSCRIPT), text)      # 10^9 must not become 109
    text = unicodedata.normalize("NFKC", "".join(_compat(c) for c in text))
    text = re.sub("[\u2018\u2019]", "'", re.sub("[\u201c\u201d]", '"', text))
    text = re.sub("[\u2014\u2015]", " ; ", _DASHES.sub("-", text))
    text = re.sub(r"(?<!\d)\s-\s", " ; ", text)                                           # a spaced dash
    text = text.replace("<=", "\u2264").replace(">=", "\u2265").replace("\u2a7d", "\u2264").replace("\u2a7e", "\u2265")
    text = re.sub("(?<=\\d)\u00b7(?=\\d)", ".", text)
    text = re.sub(r"(?<![\w.])\.(?=\d)", "0.", text)
    text = re.sub(r"\bper\s+cent\b", "%", text, flags=re.IGNORECASE)
    for phrase, synonym in PHRASE_SYNONYMS.items():
        text = re.sub(rf"\b{phrase}\b", synonym, text, flags=re.IGNORECASE)
    text = _BETWEEN.sub(r"\1-\2", text)
    text = _TO_RANGE.sub(r"\1-\2", text)
    return _COMPARATOR.sub(lambda m: COMPARATORS[" ".join(m[1].casefold().split())], text)


def _sentences(text: str) -> list[str]:
    """Split on sentence ends only where that is certain; a missed split can only cost an ENTAILED."""
    out, start = [], 0
    for m in _SENTENCE_END.finditer(text):
        words = text[start:m.start()].split()
        last = words[-1].casefold().strip("()[]\"'") if words else ""
        lead = text[max(0, m.start() - 12):m.start()]
        numbered = re.search(r"(?:\A|\n|:)\s*\d+\Z", lead) is not None                     # "1." of a list
        abbreviated = last in ABBREVIATIONS or re.fullmatch(r"[^\W\d]", last) or (
            _DOTTED.fullmatch(last) is not None)
        if m.end() < len(text.rstrip()) and (abbreviated or numbered):
            continue
        out.append(text[start:m.start()] + (" ?" if "?" in m[1] else ""))
        start = m.end()
    out.append(text[start:])
    return [s for s in out if s.strip()]


def _unit(word: str) -> str | None:
    """The canonical unit spelled by *word*, or None if it is not a unit."""
    parts = [UNIT_ALIASES.get(p, p) for p in word.split("/")]
    if all(p.casefold() in UNITS for p in parts):
        return "/".join(p.replace("l", "L") for p in parts)
    return None


def _decimal(text: str) -> Decimal:
    """The exact number, in one spelling per value ("1,200.50" and "1200.5")."""
    digits = text.replace(",", "")
    if "." in digits:
        digits = digits.rstrip("0").rstrip(".")
    sign = "-" if digits.startswith("-") else ""
    return Decimal(sign + (digits.lstrip("-").lstrip("0") or "0"))


def _tokens(sentence: str) -> _Tokens:
    """Case is significant ("CA" is not "Ca", "NO" is not "No"), except a capital that only opens the sentence."""
    out: list[_Token] = []
    opening = True
    for m in _TOKEN.finditer(sentence):
        if m["range"] or m["num"]:
            values = [_decimal(v) for v in (re.findall(_NUM, m["range"]) if m["range"] else [m["num"]])]
            out.append(_Token("..".join(map(str, values)), (values[0], values[-1])))
            opening = False
            continue
        raw = m["word"] or m["sym"]
        word = raw.casefold()
        unit = _unit(raw) if out and out[-1].bounds else None
        if unit is not None:
            out.append(_Token(unit))
        elif word in NUMBER_WORDS:
            value = Decimal(NUMBER_WORDS[word])
            out.append(_Token(str(value), (value, value)))
        else:
            plain = word if opening and not any(c.isupper() for c in raw[1:]) else raw
            out.append(_Token(UNIT_ALIASES.get(plain, SYNONYMS.get(plain, plain))))
        opening = opening and m["word"] is None
    while out and out[-1].key in {".", "!"}:
        out.pop()
    return tuple(out)


def _keys(tokens: _Tokens) -> _Keys:
    return tuple(t.key for t in tokens)


def _folded(keys: _Keys) -> _Keys:
    """The words without their case: for finding cues, never for matching a claim."""
    return tuple(k.casefold() for k in keys)


# ---------------------------------------------------------------------------
# Cues
# ---------------------------------------------------------------------------

def _parts(keys: Sequence[str]) -> Iterator[str]:
    for key in keys:
        yield key
        if "-" in key or "/" in key:
            yield from re.split("[-/]", key)


def _negated(keys: Sequence[str]) -> bool:
    return any((p in NEGATION and p != "without") or p.endswith("n't") for p in _parts(keys))


def _hedged(keys: Sequence[str]) -> bool:
    pairs = set(zip(keys, keys[1:]))
    return (any(p in HEDGES or p.startswith(HEDGE_PREFIXES) for p in _parts(keys))
            or any(phrase in pairs for phrase in HEDGE_PHRASES))


def _restrictors(keys: Sequence[str]) -> frozenset[str]:
    return frozenset(p for p in _parts(keys) if p in RESTRICTORS)


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s", "e"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def _side(stem: str) -> tuple[int, int] | None:
    for group, sides in enumerate(OPPOSITES):
        for side, stems in enumerate(sides):
            if stem in stems:
                return group, side
    return None


def _content(tokens: _Tokens) -> frozenset[str]:
    """Stems that say what a statement is about: no stopword, number, unit, polarity or direction word."""
    return frozenset(
        stem for word in _folded(_keys(tuple(t for t in tokens if t.bounds is None)))
        if any(c.isalpha() for c in word) and word not in UNITS and word not in STOPWORDS and word not in NEGATION
        and not word.endswith("n't")
        for stem in (_stem(word),) if _side(stem) is None)


# ---------------------------------------------------------------------------
# Support
# ---------------------------------------------------------------------------

class _Context:
    """What could take back a quoted run of sentences: each span sentence's cues, found once."""

    def __init__(self, span: Sequence[_Keys]) -> None:
        self._span = [_folded(s) for s in span]
        self._cue = [_negated(s) or _hedged(s) for s in self._span]
        self._refuting = [i for i, s in enumerate(self._span) if not REFUTATIONS.isdisjoint(s)]
        self._listing = next((i for i, s in enumerate(self._span) if self._cue[i] and (":" in s or "following" in s)),
                             len(self._span))

    def denies(self, start: int, end: int) -> bool:
        """Whether a sentence outside [start, end) denies the ones inside ("Myth.", "This is false.")."""
        if self._refuting and (self._refuting[0] < start or self._refuting[-1] >= end):
            return True
        if self._listing < start:
            return True
        if start and self._cue[start - 1] and len(self._span[start - 1]) <= 2:
            return True
        if end >= len(self._span):
            return False
        following = self._span[end]
        return following[0] in EXCEPTIONS or (self._cue[end] and (
            sum(len(k) > 1 for k in following) <= 2 or following[0] in CONTRAST
            or not ANAPHORA.isdisjoint(following)))


def _states(sentence: _Keys, claim: _Keys) -> bool:
    """Whether the sentence is the claim, with nothing after it and at most an asserting frame before it."""
    lead = len(sentence) - len(claim)
    return lead >= 0 and sentence[lead:] == claim and (
        lead == 0 or _FRAME.fullmatch(" ".join(_folded(sentence[:lead]))) is not None)


def _stated(claims: Sequence[_Keys], span: Sequence[_Keys]) -> bool:
    """Whether consecutive span sentences state the claim's sentences, undenied by the sentences around them."""
    n = len(claims)
    if any(c[-1] == "?" for c in claims):
        return False
    starts = [i for i in range(len(span) - n + 1) if all(_states(span[i + k], claims[k]) for k in range(n))]
    if not starts:
        return False
    context = _Context(span)
    return any(not context.denies(i, i + n) for i in starts)


# ---------------------------------------------------------------------------
# Contradiction
# ---------------------------------------------------------------------------

def _quantities(tokens: _Tokens) -> list[_Quantity]:
    """The quantities whose size can be compared: exact or bounded, not approximate and not part of a formula."""
    out = []
    for i, token in enumerate(tokens):
        if token.bounds is None:
            continue
        before = tokens[i - 1].key.casefold() if i else ""
        after = tokens[i + 1].key if i + 1 < len(tokens) else ""
        low, high = token.bounds
        if before in APPROXIMATE | {"^", "/"} or after in {"^", "/", "\u00d7", "\u00b1"} or low > high:
            continue
        interval = {"<": _Interval(-math.inf, True, high, True), "\u2264": _Interval(-math.inf, True, high, False),
                    "below": _Interval(-math.inf, True, high, True), "up-to": _Interval(-math.inf, True, high, False),
                    "above": _Interval(low, True, math.inf, True),
                    ">": _Interval(low, True, math.inf, True), "\u2265": _Interval(low, False, math.inf, True),
                    }.get(before, _Interval(low, False, high, False))
        named = after == "%" or (any(c.isalpha() for c in after) and after not in STOPWORDS)
        out.append(_Quantity(interval, after if named else ""))
    return out


def _number_disagreements(claim: _Tokens, clause: _Tokens) -> int:
    ours, theirs = _quantities(claim), _quantities(clause)
    count = 0
    for unit in {q.unit for q in ours}:
        mine, other = ([q for q in side if q.unit == unit] for side in (ours, theirs))
        if len(mine) == len(other) == 1 and mine[0].interval.disjoint(other[0].interval):
            count += 1
    return count


def _direction_disagrees(claim: _Tokens, clause: _Tokens) -> bool:
    def sides(tokens: _Tokens) -> set[tuple[int, int]]:
        return {s for t in tokens if (s := _side(_stem(t.key.casefold()))) is not None}

    ours, theirs = sides(claim), sides(clause)
    if len(ours) != 1 or len(theirs) != 1:
        return False
    (group, side), (other_group, other_side) = *ours, *theirs
    return group == other_group and side != other_side


def _clauses(tokens: _Tokens, keep: frozenset[str]) -> list[_Tokens]:
    out: list[list[_Token]] = [[]]
    breaks = CLAUSE_BREAKS - keep
    for t in tokens:
        if t.key.casefold() in breaks:
            out.append([])
        else:
            out[-1].append(t)
    return [tuple(c) for c in out if c]


class _Statement(NamedTuple):
    """A span sentence that could contradict a claim."""

    tokens: _Tokens
    restrictors: frozenset[str]
    content: frozenset[str]


def _statements(span: Sequence[_Tokens]) -> list[_Statement]:
    out = []
    for tokens in dict.fromkeys(span):
        words = _folded(_keys(tokens))
        if not _hedged(words) and "?" not in words:
            out.append(_Statement(tokens, _restrictors(words), _content(tokens)))
    return out


def _denied(claim: _Tokens, statements: Sequence[_Statement]) -> bool:
    ours, content = _folded(_keys(claim)), _content(claim)
    if not content or _hedged(ours):
        return False
    restrictors = _restrictors(ours)
    for statement in statements:
        if statement.restrictors != restrictors or len(content & statement.content) < TOPICAL_OVERLAP * len(content):
            continue
        for clause in _clauses(statement.tokens, frozenset(ours)):
            theirs = _content(clause)
            shared = len(content & theirs)
            if not theirs or min(shared / len(content), shared / len(theirs)) < TOPICAL_OVERLAP:
                continue
            disagreements = (int(_negated(ours) != _negated(_folded(_keys(clause))))
                             + int(_direction_disagrees(claim, clause)) + _number_disagreements(claim, clause))
            if disagreements == 1:
                return True
    return False


# ---------------------------------------------------------------------------
# The entailer
# ---------------------------------------------------------------------------

class LexicalEntailer:
    """The default entailer: deterministic, local, always ready."""

    name = "lexical"
    method = METHOD

    def ready(self) -> None:
        """Always ready: it needs no model."""

    def check(self, claim: str, evidence_span: str) -> EntailmentResult:
        for what, text, limit in (("claim", claim, MAX_CLAIM_CHARS), ("evidence span", evidence_span, MAX_SPAN_CHARS)):
            if len(text) > limit:
                raise TextTooLong(f"the {what} is {len(text)} characters; the limit is {limit}")
        claims, span = ([t for s in _sentences(_normalise(text)) if (t := _tokens(s))]
                        for text in (claim, evidence_span))
        content = frozenset().union(*(_content(c) for c in claims))
        if not content or not span:
            return EntailmentResult(Verdict.NOT_ENTAILED, 0.0, self.method)
        statements = _statements(span)
        stated = _stated([_keys(c) for c in claims], [_keys(s) for s in span])
        denied = any(_denied(c, statements) for c in dict.fromkeys(claims))
        if stated and not denied:
            return EntailmentResult(Verdict.ENTAILED, 1.0, self.method)
        if denied and not stated:
            return EntailmentResult(Verdict.CONTRADICTED, 0.0, self.method)
        coverage = len(content & frozenset().union(*(_content(s) for s in span))) / len(content)
        return EntailmentResult(Verdict.NOT_ENTAILED, coverage * UNSUPPORTED_SCORE_CEILING, self.method)


__all__ = ["MAX_CLAIM_CHARS", "MAX_SPAN_CHARS", "METHOD", "VERSION", "LexicalEntailer", "configuration", "identity", "source_digest"]
