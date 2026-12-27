"""The conditions, non-drug interventions and key populations a question names (owner rulings on the sixth run,
2026-12-17, point 1).

The concepts are those of a frozen vocabulary, `mao/data/concept_vocabulary.json`, built once from MeSH (headings and
entry terms) and curated everyday phrases by `scripts/build_concept_vocabulary.py`, with its source recorded. A concept
is recognised only as a whole phrase ("heart failure", "normal heart rhythm"), the longest first; a word that is in no
phrase is not a concept and is not sent. Since search 1.2 the area's other MeSH names (`area`) are read beside them. Each concept is sent to PubMed as one group: its MeSH heading OR each of its
search phrases, whole, in the title or abstract.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from mao.public_search import area

VOCABULARY_PATH = Path(__file__).resolve().parents[1] / "data" / "concept_vocabulary.json"

#: British spellings read as the American ones MeSH uses ("ischaemic" -> "ischemic").
_SPELLINGS = (("ischaemi", "ischemi"), ("haemorrhag", "hemorrhag"), ("anaemi", "anemi"), ("oedema", "edema"),
              ("apnoea", "apnea"), ("behaviour", "behavior"), ("tumour", "tumor"), ("paediatric", "pediatric"),
              ("haemophilia", "hemophilia"), ("oesophag", "esophag"), ("cholesterolaemi", "cholesterolemi"))
_POSSESSIVE = re.compile(r"['’]s\b")
_NOT_A_WORD = re.compile(r"[^a-z0-9]+")
#: Outside the phrases, a word keeps its own letters ("Aβ" stays "aβ").
_NOT_A_LETTER = re.compile(r"[^\w]+")
#: Articles are read as absent ("closing a patent foramen ovale" is "closing patent foramen ovale").
_ARTICLES = frozenset({"a", "an", "the"})
#: "a-fib" is one word, not an article and "fib" (review of b5b04ae..991e151, LOW-12).
_A_FIB = re.compile(r"\ba[\s\-‐‑–]?fib\b", re.IGNORECASE)
#: Abbreviations that are also everyday words or other abbreviations: read only when written in capitals ("PAD",
#: not "a heating pad"; "MS", not "ms"; review of b5b04ae..991e151, MEDIUM-5).
CAPS_ONLY = frozenset({"pad", "ms", "pe", "mi", "als", "ich", "acs", "cad", "icd", "tms", "dbs", "sah", "pci", "osa",
                       "chd", "ihd", "af"})
#: Names of a MeSH heading sent beside it.
_NAMES_SENT = 4
_SHORT_WORD = re.compile(r"\b[A-Za-z]{2,3}\b")


@dataclass(frozen=True)
class Concept:
    """A concept a question names: its vocabulary key, its kind and the group sent to PubMed for it."""

    key: str
    kind: str  # "condition", "intervention" or "population"
    group: str
    #: The words the group sends (its heading and phrases, normalised): a question word among them is carried by it.
    words: frozenset[str] = frozenset()


def normalise(text: str, *, letters: re.Pattern[str] = _NOT_A_WORD) -> str:
    """*text* as phrases are matched: lower case, American spelling, no possessive, articles or punctuation."""
    text = _POSSESSIVE.sub("", _A_FIB.sub("afib", text).lower())
    for british, american in _SPELLINGS:
        text = text.replace(british, american)
    return " ".join(w for w in letters.split(text) if w and w not in _ARTICLES and w != "_")


@cache
def _vocabulary() -> dict:
    return json.loads(VOCABULARY_PATH.read_text(encoding="utf-8"))


def _group(entry: dict) -> str:
    parts = ([f'"{entry["mesh"]}"[mh]'] if entry["mesh"] else []) + [f'"{p}"[tiab]' for p in entry["search"]]
    return "(" + " OR ".join(parts) + ")"


@cache
def _by_phrase() -> dict[str, Concept]:
    found: dict[str, Concept] = {}
    for key, entry in _vocabulary()["concepts"].items():
        sent = [entry["mesh"] or "", *entry["search"]]
        concept = Concept(key, entry["kind"], _group(entry), frozenset(normalise(" ".join(sent)).split()))
        for name in entry["names"]:
            found.setdefault(normalise(name), concept)
    return found


@cache
def _phrase_regex() -> re.Pattern[str]:
    """Every phrase, the longest first, as whole words with an optional plural ending."""
    phrases = sorted((p for p in _by_phrase() if p), key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(re.escape(p) for p in phrases) + r")(?:s|es)?\b")


def _read(text: str, *, letters: re.Pattern[str] = _NOT_A_WORD) -> str:
    """*text* normalised, with a capitals-only abbreviation written in lower case taken out."""
    return normalise(_SHORT_WORD.sub(lambda m: m.group(0) if m.group(0).isupper() or m.group(0).lower() not in CAPS_ONLY
                                     else " ", text), letters=letters)


@cache
def _by_heading() -> dict[str, Concept]:
    """The concept of each MeSH heading the two vocabularies hold; this one's own where both do."""
    found: dict[str, Concept] = {}
    for key, entry in _vocabulary()["concepts"].items():
        if entry["mesh"]:
            found.setdefault(entry["mesh"], _by_phrase()[normalise(entry["names"][0])])
    for heading, entry in area._vocabulary()["concepts"].items():
        # the heading, and its shortest names that are no plural or other form of one sent already
        names: list[str] = []
        for name in sorted(entry["names"], key=lambda n: (n != normalise(heading), len(n))):
            if not any(name.rstrip("s") == n.rstrip("s") for n in names):
                names.append(name)
        names = names[:_NAMES_SENT]
        group = " OR ".join([f'"{heading}"[mh]', *(f'"{name}"[tiab]' for name in names)])
        found.setdefault(heading, Concept(heading.lower(), entry["kind"], f"({group})",
                                          frozenset(normalise(" ".join([heading, *names])).split())))
    return found


def _inverted(heading: str) -> str:
    first, comma, last = heading.partition(", ")
    return f"{last} {first}" if comma else heading


def _matches(read: str) -> list[tuple[int, int, str, Concept]]:
    """Each phrase of either vocabulary in *read*, the longest first where two overlap, in order: its place, the phrase
    as listed, and its concept."""
    both = [(m.start(), m.end(), m.group(1), _by_phrase()[m.group(1)]) for m in _phrase_regex().finditer(read)]
    for start, end, heading in area.matches(read):
        match = (start, end, read[start:end], _by_heading()[heading])
        # a phrase that is a heading's own name is that heading, not a wider one that lists it ("cluster headache")
        both.insert(0, match) if normalise(_inverted(heading)) == match[2] else both.append(match)
    chosen: list[tuple[int, int, str, Concept]] = []
    for match in sorted(both, key=lambda m: m[0] - m[1]):  # (the sort is stable: this vocabulary's phrase first)
        if all(match[1] <= start or match[0] >= end for start, end, _, _ in chosen):
            chosen.append(match)
    return sorted(chosen, key=lambda m: m[0])


def recognised(text: str) -> tuple[Concept, ...]:
    """Each concept *text* names, in the order named, once each (a phrase is read whole, never split)."""
    found: list[Concept] = []
    for _, _, _, concept in _matches(_read(text)):
        if concept not in found:
            found.append(concept)
    return tuple(found)


#: Words that make a condition a repeat event when they stand right before it ("another stroke", "recurrent stroke").
_CLAUSE_END = re.compile(r"[.,;:?!]")
_REPEATS = frozenset({"another", "second", "recurrent", "repeat", "repeated", "further"})


def repeat_event(text: str) -> tuple[str, frozenset[str]] | None:
    """The repeat of an event *text* asks about ("another stroke"): one group for the second search's term, and the
    phrases of `uncarried` that it covers. For the term only: no gate reads it (C2 rulings, 2026-12-24, point 4)."""
    for read, (start, end, phrase, concept) in ((read, match) for read in map(_read, _CLAUSE_END.split(text))
                                                for match in _matches(read)):
        first, _, rest = phrase.partition(" ")
        before = read[:start].split()
        if concept.kind != "condition":
            continue
        if first in _REPEATS and rest:
            event = rest
        elif before and before[-1] in _REPEATS:
            event = phrase
        else:
            continue
        names = [f'"{word} {event}"[tiab]' for word in ("recurrent", "previous", "prior")]
        group = " OR ".join([*names, f'"{event} recurrence"[tiab]', '"secondary prevention"[tiab]',
                             '"Secondary Prevention"[mh]'])
        return f"({group})", frozenset({read[start:end]})
    return None


def leftover(text: str) -> list[str]:
    """The words of *text* (normalised) outside every recognised phrase, in order (owner rulings on the seventh run,
    point 1: they are sent too, OR'ed with the concepts)."""
    read, at, out = _read(text, letters=_NOT_A_LETTER), 0, []
    for start, end, _, _ in _matches(read):
        out.append(read[at:start])
        at = end
    return [w for w in " ".join([*out, read[at:]]).split() if w.strip("_")]


def uncarried(text: str) -> list[str]:
    """Each recognised phrase of *text*, as the question writes it (normalised), that has a word its concept's group
    does not send ("recurrent stroke", "acute ischemic stroke", "normal heart rhythm"): sent whole as well, so the
    word is not dropped and the phrase is not split (seventh run, point 1)."""
    found: list[str] = []
    read = _read(text)
    for start, end, _, concept in _matches(read):
        carried = concept.words
        phrase = read[start:end]
        if any(w not in carried and w.rstrip("s") not in carried for w in phrase.split()) and phrase not in found:
            found.append(phrase)
    return found
