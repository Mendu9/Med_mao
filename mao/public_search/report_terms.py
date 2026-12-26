"""The medical terms an uploaded report names (senior reviewer, 2026-12-25: "medical terms only").

Hiding what is personal in a letter must know every name there is; it left something visible on half of the unseen pages.
This is the other way round: only words of our own frozen lists can come out, as the list writes them, and nothing else
of the page does. `every_term` is the whole set; `found` returns members of it and nothing outside it.

A term is a word that stands in the report. It says nothing about the person: a report also names what someone does not
have, and the illnesses of a family. Who the report is about (children, pregnancy) is not a term. No figure comes out.
No model, no logging.
"""
from __future__ import annotations

import json
import re
import unicodedata
from functools import cache
from pathlib import Path

from mao.public_search import area, concepts, medicines

VOCABULARY_PATH = Path(__file__).resolve().parents[1] / "data" / "report_vocabulary.json"
_LONGEST = 6
#: The vitamins by name. Any other letter or figure beside the word is the page's own ("vitamin D 62 nmol/L").
_VITAMINS = frozenset(f"vitamin {v}" for v in ("a", "b1", "b2", "b3", "b6", "b9", "b12", "c", "d", "d2", "d3", "e", "k"))
_BRITISH = (("haem", "hem"), ("noea", "nea"), ("rrhoea", "rrhea"), ("leukaem", "leukem"), ("oestr", "estr"))

#: A surname or a building, unless an illness is written: "Parkinson's", "Parkinson disease", "Morbus Parkinson".
_BARE_NAME = re.compile(r"(?<!morbus )(?<!\bm\. )\b(?:parkinson|alzheimer)\b(?!['’´`]s\b|[\s-]+(?:disease|dis\b|dement|demenz|"
                        r"syndrom|type\b|patholog|plus\b))", re.IGNORECASE)
#: The state in an American address, or a code: "Laurel Bend, MS 39999" and "MS-54" are no multiple sclerosis.
_STATE = re.compile(r"\b[A-Z]{2}(?=,?\s+\d{5}(?:-\d{4})?\b)|\b[A-Z]{2,4}-\d+\b")

#: Whoever a title or a name's label stands before: "Mrs Lyrica Boone", "Surname | DELIX". Trade names are surnames too.
_A_WORD_OF_A_NAME = r"[^\W\d_a-zß-öø-ÿ][^\W\d_]*(?:[-'’][^\W\d_]+)*"
_PERSON = re.compile(
    r"(?:\b(?:Mr|Mrs|Ms|Miss|Mx|Dr|Prof|Professor|Sister|Nurse|MRS|MISS|DR|PROF|Herrn?|Frau|Familie|Mme|Mlle|Monsieur|Madame|Sr|Sra)\b\.?"
    r"|\b(?i:patient(?:'s)?(?: name)?|(?:sur|first |last |family |given |fore|full |nach|vor)name)\b\s*[:|=]"
    r"|(?:^|[|\n])[ \t]*(?i:name|nom|prenom)\s*[:|=])"
    rf"[ \t]*{_A_WORD_OF_A_NAME}(?:,?[ \t]+{_A_WORD_OF_A_NAME}){{0,2}}")
#: A line all in capitals: a short word there is as likely a word ("MI CHIAMO") as an abbreviation.
_CAPITAL_LINE = re.compile(r"^[^\na-zß-öø-ÿ]*$", re.MULTILINE)
#: A piece of the page that is read at once. The search for overlaps grows with the square of its length.
_PIECE = 4_000


def _own(name: str) -> bool:
    """Whether a listed name is a word, and no code that a number or two words of the page could equal ("33 74", "at 10")."""
    return not re.search(r"\d", name) or bool(re.search(r"[^\W\d_]{5,}", name))


def american(text: str) -> str:
    """Normalised *text* with the British spellings of medical words as MeSH writes them."""
    for british, us in _BRITISH:
        text = text.replace(british, us)
    return text


@cache
def _names() -> dict[str, str]:
    """Each name of the report list with its heading."""
    found: dict[str, str] = {}
    for heading, entry in json.loads(VOCABULARY_PATH.read_text(encoding="utf-8"))["terms"].items():
        for name in filter(_own, entry["names"]):
            found.setdefault(name, heading)
    return found


@cache
def every_term() -> frozenset[str]:
    """Everything that can come out of a report."""
    names = (frozenset(m.name for m in medicines._entries().values()) | frozenset(medicines._unlisted_names()) | _VITAMINS
             | frozenset(concepts._vocabulary()["concepts"]) | frozenset(area._names()) | frozenset(_names()))
    return frozenset(filter(_own, names))


def _medicines(text: str) -> list[str]:
    named = [m.name if m.kind != "vitamin" or m.name in _VITAMINS else re.sub(r"\d+$", "", m.name)
             for m in medicines.named(text)]
    return [name for name in named if name in every_term()]  # a word that only ends like a medicine is the page's own


def _listed(read: str) -> list[tuple[int, int, str, str]]:
    """Each name of the report list in *read*, the longest at each place: its place, the name and its heading."""
    names, words, at, found = _names(), [(m.start(), m.end()) for m in re.finditer(r"\S+", read)], 0, []
    while at < len(words):
        for size in range(min(_LONGEST, len(words) - at), 0, -1):
            start, end = words[at][0], words[at + size - 1][1]
            name = next((n for n in (read[start:end], read[start:end].removesuffix("s")) if n in names), None)
            if name:
                found.append((start, end, name, names[name]))
                at += size - 1
                break
        at += 1
    return found


def _without_people(text: str) -> str:
    """*text* without the names a title or a label announces, addresses, bare surnames, and short words in capital lines."""
    text = _PERSON.sub(lambda m: m[0] if concepts._matches(concepts._read(m[0])) else " . ", text)  # "Patient: Hypertension"
    text = _CAPITAL_LINE.sub(lambda line: _short_words_apart(line[0]), text)
    return _STATE.sub(" . ", _BARE_NAME.sub(" . ", text))


def _short_words_apart(line: str) -> str:
    if len(re.findall(r"[^\W\d_]{4,}", line)) < 2:
        return line
    return re.sub(r"\b[A-Z]{2,3}\b", lambda word: word[0].lower() if word[0].lower() in concepts.CAPS_ONLY else word[0], line)


def _pieces(text: str) -> list[str]:
    """*text* in pieces of whole lines, or of whole words where a line has no end."""
    pieces, at = [], 0
    while at < len(text):
        end = len(text) if len(text) - at <= _PIECE else (
            text.rfind("\n", at, at + _PIECE) + 1 or text.rfind(" ", at, at + _PIECE) + 1 or at + _PIECE)
        pieces.append(text[at:end])
        at = end
    return pieces


def _spans(piece: str) -> list[tuple[int, int, str, str, str]]:
    """Each listed name in *piece*, the longest where two overlap: its place, the term, its heading and its kind."""
    read = american(concepts._read(piece))
    curated = concepts._vocabulary()["concepts"]
    spans = [(start, end, concept.key if concept.key in curated else phrase, concept.key, concept.kind)
             for start, end, phrase, concept in concepts._matches(read)]
    spans += [(start, end, name, heading, "") for start, end, name, heading in _listed(read)]
    chosen: list[tuple[int, int, str, str, str]] = []
    for span in sorted(spans, key=lambda s: s[0] - s[1]):  # (stable: the public search's own list before this one)
        if all(span[1] <= start or span[0] >= end for start, end, *_ in chosen):
            chosen.append(span)
    return sorted(chosen)


def found(text: str) -> tuple[str, ...]:
    """The terms *text* names, once each: medicines first, then the rest in the order they stand there."""
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))  # "Barré", ligatures
    named: dict[str, None] = {}
    others: dict[str, None] = {}
    headings: set[str] = set()
    for piece in _pieces(_without_people(text)):
        named |= dict.fromkeys(_medicines(piece))
        for _, _, term, heading, kind in _spans(piece):
            if kind != "population" and heading not in headings:
                headings.add(heading)
                others.setdefault(term)
    return tuple(term for term in named | others if term in every_term())
