"""The age gate (safety fix 2, item 4, 2026-12-24): a study of people of another age than the question asks about is not
shown.

The group asked is the one the question names ("children", "older people", "a 10-year-old"). A study's people are the
age ranges its title gives, or else its Methods, or else its conclusions ("21 to 85 years old", "aged ≥18", "adults").
A group named in the title or a conclusion is in the study. A range that leaves the group out drops the study. A study
that gives no age stays for every group but children and adolescents: for them it must name them or have a range that
includes them. A plain word rule over the record's own text: no model, no network.
"""
from __future__ import annotations

import re

from mao.public_search import populations, pubmed

_OPEN = 200.0
BANDS = {"children": (0, 17), "adolescents": (12, 17), "young adults": (18, 44), "middle-aged adults": (45, 64),
         "older people": (65, _OPEN), "very old people": (80, _OPEN), "adults": (18, _OPEN)}
_YOUNG = frozenset({"children", "adolescents"})

_N = r"(\d{1,3})"
_UNIT = r"(years?|yrs?|y|months?|mo)"
_TO = r"(?:-|to|through|until)"
_BY = r"(?:≥|>=|>|over|above|at least|older than|from|minimum)"
_UNDER = r"(?:≤|<=|<|under|below|younger than|less than|up to)"
_AGED = r"\bage(?:d|s)?(?: range| group| limits?)?(?: of| was| were| is|:)? ?"
_OLD = r"(?: |-)?(?:old|of age)"
#: Each form of a range, with its lowest and highest age (0: none given).
_FORMS = tuple((re.compile(pattern), kind) for pattern, kind in (
    (rf"{_AGED}(?:\(|(?:ranged |ranging )?from |between )?{_N}(?: ?-?{_UNIT})?(?: ?{_TO} ?| and (?!older|over|above)){_N}(?!\d)(?: ?-?{_UNIT}\b)?", "both"),
    (rf"\b{_N}(?:-| ?{_UNIT})? ?{_TO} ?{_N}(?: |-){_UNIT}{_OLD}", "both"),
    (rf"\b(?:patients|participants|adults|people|persons|men|women|subjects|individuals|volunteers|children|adolescents) \(?{_N}(?: ?{_UNIT})? ?{_TO} ?{_N}(?: |-){_UNIT}\b", "both"),
    (rf"{_AGED}{_BY} ?(?:the age of )?{_N}(?!\d)(?: ?{_UNIT}\b)?", "low"),
    (rf"\b{_N}\+?(?: |-){_UNIT}(?: old| of age)?,? (?:or|and) (?:older|over|above)\b", "low"),
    (rf"{_AGED}{_N}(?: or| and) (?:older|over|above)\b", "low"), (rf"{_AGED}{_N}\+(?: ?{_UNIT}\b)?", "low"),
    (rf"{_BY} ?{_N}(?: |-){_UNIT}{_OLD}\b", "low"), (rf"\bolder than {_N}(?: {_UNIT}\b)?", "low"),
    (rf"{_AGED}{_UNDER} ?(?:the age of )?{_N}(?!\d)(?: ?{_UNIT}\b)?", "high"),
    (rf"{_UNDER} ?{_N}(?: |-){_UNIT}{_OLD}\b", "high"), (rf"\byounger than {_N}(?: {_UNIT}\b)?", "high"),
    (rf"\b{_N}(?: |-){_UNIT}(?: old| of age)?,? (?:or|and) younger\b", "high"),
))
#: Just before a figure: it is an average, or says who was left out.
_AVERAGE = re.compile(r"\b(?:mean|median|average|averaged)\b[^.;]{0,25}$")
_LEFT_OUT = re.compile(r"\bexclu\w+|\bnot eligible|\bineligible")
_ADULTS = re.compile(r"\badults?\b|\badult (?:patients|participants)\b")


def _read(text: str) -> str:
    text = re.sub(r"[‐‑‒–—−]", "-", text.lower()).replace("⩾", "≥").replace("⩽", "≤")
    return re.sub(r"\s+", " ", text)


def _years(figure: str, unit: str | None) -> float:
    return int(figure) / 12 if unit and unit.startswith("mo") else float(figure)


def ranges(text: str) -> list[tuple[float, float]]:
    """The age ranges *text* gives for the people taken in, in order, each once."""
    found: list[tuple[int, int, tuple[float, float]]] = []
    for sentence_start, sentence in _clauses(_read(text)):
        if _LEFT_OUT.search(sentence):
            continue
        for pattern, kind in _FORMS:
            for m in pattern.finditer(sentence):
                if _AVERAGE.search(sentence[max(0, m.start() - 40):m.start()]):
                    continue
                g = m.groups()
                if kind == "both":
                    low, high = _years(g[0], g[1] or g[3]), _years(g[2], g[3] or g[1])
                    if low >= high:
                        continue
                else:
                    low, high = (_years(g[0], g[1] if len(g) > 1 else None), _OPEN) if kind == "low" else (0.0, _years(g[0], g[1]))
                if low > 110:
                    continue
                span = (sentence_start + m.start(), sentence_start + m.end())
                if not any(span[0] < end and start < span[1] for start, end, _ in found):
                    found.append((*span, (low, high)))
    return list(dict.fromkeys(r for _, _, r in sorted(found)))


def _clauses(text: str) -> list[tuple[int, str]]:
    out, start = [], 0
    for m in re.finditer(r"[;.](?= |$)|$", text):
        out.append((start, text[start:m.start()]))
        start = m.end()
    return out


#: A question about a pregnancy, a birth or breastfeeding: its studies are of the mothers, whatever child it names.
_MOTHERS = re.compile(r"\bpregnan\w*|\bbreast ?-?fe\w+|\bmothers?\b|\bmaternal\b|\bin utero\b|\bhaving (?:a|my|the|her) (?:baby|child)|"
                      r"\b(?:giving|given|gave|after) birth\b|\bpost ?-?partum\b|\bprenatal\w*|\bantenatal\w*")


def asked(question: str, phrases: tuple[frozenset[str], ...]) -> tuple[frozenset[str], ...]:
    """The age groups *question* asks about: those among its population *phrases*, and an age it gives in years."""
    groups = [found for keys in phrases if (found := keys & BANDS.keys())]
    if _MOTHERS.search(_read(question)):
        groups = [keys for keys in groups if not keys & _YOUNG]
    for figure in re.findall(r"\b(\d{1,3})[- ]years?[- ]olds?\b", _read(question)):
        age = int(figure)
        groups.append(frozenset(name for name, (low, high) in BANDS.items()
                                if low <= age <= high and not (age < 12 and name == "adolescents") and name != "adults")
                      or frozenset({"adults"}))
    return tuple(groups)


def _meets(groups: frozenset[str], given: list[tuple[float, float]]) -> bool:
    # A limit just touched ("under 18", for adults) is not an overlap.
    return any(low < BANDS[g][1] + 1 and high > BANDS[g][0] for g in groups for low, high in given)


def _judge(groups: tuple[frozenset[str], ...], shown: str, given: list[tuple[float, float]], everything: str) -> bool:
    if not groups:
        return True
    named = populations.named(shown)
    for keys in groups:
        if named & keys:
            continue
        if given:
            if not _meets(keys, given):
                return False
        elif keys <= _YOUNG and not populations.named(everything) & keys:
            return False
    return True


def admits(groups: tuple[frozenset[str], ...], study: pubmed.Study) -> bool:
    """Whether *study* may be shown for the age groups asked."""
    if not groups:
        return True
    conclusions = " ".join(text for _, text in study.conclusions)
    sections = [(label.lower(), text) for label, text in study.abstract]
    methods = " ".join(t for label, t in sections if re.search(r"method|design|participant|patient|population|setting|subject", label))
    if not methods and not any(label for label, _ in sections):  # an abstract in one piece
        methods = " ".join(text for _, text in sections)
    everything = " ".join([study.title, conclusions, *(text for _, text in sections)])
    given = ranges(study.title) or ranges(methods) or ranges(conclusions)
    if not given and _ADULTS.search(_read(f"{study.title} {methods}")) and not populations.named(methods) & _YOUNG:
        given = [(18, _OPEN)]
    return _judge(groups, f"{study.title} {conclusions}", given, everything)


def admits_text(groups: tuple[frozenset[str], ...], text: str) -> bool:
    """The same for a passage of the library: its text is all there is."""
    return _judge(groups, text, ranges(text), text)
