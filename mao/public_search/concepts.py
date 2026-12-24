"""The conditions, non-drug interventions and key populations a question names (owner rulings on the sixth run,
2026-12-17, point 1).

The concepts are those of a frozen vocabulary, `mao/data/concept_vocabulary.json`, built once from MeSH (headings and
entry terms) and curated everyday phrases by `scripts/build_concept_vocabulary.py`, with its source recorded. A concept
is recognised only as a whole phrase ("heart failure", "normal heart rhythm"), the longest first; a word that is in no
phrase is not a concept and is not sent. Each concept is sent to PubMed as one group: its MeSH heading OR each of its
search phrases, whole, in the title or abstract.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

VOCABULARY_PATH = Path(__file__).resolve().parents[1] / "data" / "concept_vocabulary.json"

#: British spellings read as the American ones MeSH uses ("ischaemic" -> "ischemic").
_SPELLINGS = (("ischaemi", "ischemi"), ("haemorrhag", "hemorrhag"), ("anaemi", "anemi"), ("oedema", "edema"),
              ("apnoea", "apnea"), ("behaviour", "behavior"), ("tumour", "tumor"), ("paediatric", "pediatric"),
              ("haemophilia", "hemophilia"), ("oesophag", "esophag"))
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


def recognised(text: str) -> tuple[Concept, ...]:
    """Each concept *text* names, in the order named, once each (a phrase is read whole, never split)."""
    by_phrase = _by_phrase()
    found: list[Concept] = []
    for match in _phrase_regex().finditer(_read(text)):
        concept = by_phrase[match.group(1)]
        if concept not in found:
            found.append(concept)
    return tuple(found)


def leftover(text: str) -> list[str]:
    """The words of *text* (normalised) outside every recognised phrase, in order (owner rulings on the seventh run,
    point 1: they are sent too, OR'ed with the concepts)."""
    return [w for w in _phrase_regex().sub(" ", _read(text, letters=_NOT_A_LETTER)).split() if w.strip("_")]


def uncarried(text: str) -> list[str]:
    """Each recognised phrase of *text*, as the question writes it (normalised), that has a word its concept's group
    does not send ("recurrent stroke", "acute ischemic stroke", "normal heart rhythm"): sent whole as well, so the
    word is not dropped and the phrase is not split (seventh run, point 1)."""
    by_phrase = _by_phrase()
    found: list[str] = []
    for match in _phrase_regex().finditer(_read(text)):
        carried = by_phrase[match.group(1)].words
        phrase = match.group(0)
        if any(w not in carried and w.rstrip("s") not in carried for w in phrase.split()) and phrase not in found:
            found.append(phrase)
    return found
