"""The area's wider vocabulary and the everyday words of a question (search 1.2, senior reviewer, 2026-12-24).

Two frozen lists in `mao/data/area_vocabulary.json`, built by `scripts/build_area_vocabulary.py` from MeSH, MedlinePlus and
a hand-written file, with their sources recorded:

- the area's conditions and procedures by every plain MeSH name (`matches`, `names_one`);
- everyday phrases with the medical words studies use (`medical`): "having the clot pulled out" after a stroke is
  "mechanical thrombectomy". A phrase with another meaning is read only beside a second sign.

The medical wording is what is searched and scored, and the page says so. It never decides a refusal, an emergency, or
which medicine, condition or people a study must name: those rules read the question as typed. No model, no logging.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterator
from functools import cache
from pathlib import Path

VOCABULARY_PATH = Path(__file__).resolve().parents[1] / "data" / "area_vocabulary.json"
#: No name of the list has more words.
_LONGEST = 6


@cache
def _vocabulary() -> dict:
    return json.loads(VOCABULARY_PATH.read_text(encoding="utf-8"))


@cache
def _names() -> dict[str, str]:
    """Each name with its MeSH heading; a heading's own name first."""
    found: dict[str, str] = {}
    for heading, entry in _vocabulary()["concepts"].items():
        for name in entry["names"]:
            found.setdefault(name, heading)
    return found


def kind(heading: str) -> str:
    return _vocabulary()["concepts"][heading]["kind"]


def matches(read: str) -> Iterator[tuple[int, int, str]]:
    """Each name in *read* (as `concepts.normalise` writes it), the longest at each place, with its heading."""
    names, words = _names(), [(m.start(), m.end()) for m in re.finditer(r"\S+", read)]
    at = 0
    while at < len(words):
        for size in range(min(_LONGEST, len(words) - at), 0, -1):
            start, end = words[at][0], words[at + size - 1][1]
            if heading := names.get(read[start:end]):
                yield start, end, heading
                at += size - 1
                break
        at += 1


def names_one(question: str) -> bool:
    """Whether *question* names a condition or procedure of the area."""
    from mao.public_search import concepts

    return next(matches(concepts._read(question)), None) is not None


@cache
def _everyday() -> tuple[tuple[re.Pattern[str], str, re.Pattern[str] | None], ...]:
    return tuple((re.compile(rf"(?<![\w-])(?:{e['say']})(?![\w-])", re.IGNORECASE), e["medical"],
                  re.compile(rf"(?<![\w-])(?:{e['sign']})(?![\w-])", re.IGNORECASE) if e["sign"] else None)
                 for e in _vocabulary()["everyday"])


def written_out(question: str) -> str:
    """*question* with a short form that the list knows ("ms") written out, and nothing else changed: what the rules on
    who a study is about read."""
    for phrase, words, sign in _everyday():
        if words == "multiple sclerosis" and (not sign or sign.search(phrase.sub(" ", question))):
            question = phrase.sub(words, question)
    return question


def medical(question: str) -> str:
    """*question* with each everyday phrase replaced by the medical words, the longest phrase first."""
    return read(question)[0]


def read(question: str) -> tuple[str, tuple[tuple[str, str], ...]]:
    """`medical`, and each phrase replaced with the words that stand for it."""
    from mao.public_search import medicines

    named = medicines.named(question)
    found: list[tuple[int, int, str]] = []
    for phrase, words, sign in _everyday():
        for m in phrase.finditer(question):
            if sign and not sign.search(f"{question[:m.start()]} | {question[m.end():]}"):
                continue
            words_here = m.expand(words)
            # A question that names its medicines gets no further one: every medicine named is required of a study.
            if named and any(new.name not in {n.name for n in named} for new in medicines.named(words_here)):
                continue
            found.append((m.start(), m.end(), words_here))
    out, at = [], 0
    chosen: list[tuple[int, int, str]] = []
    for start, end, words in sorted(found, key=lambda f: (f[0] - f[1], f[0])):
        if all(end <= a or start >= b for a, b, _ in chosen):
            chosen.append((start, end, words))
    for start, end, words in sorted(chosen):
        out += [question[at:start], words]
        at = end
    return "".join([*out, question[at:]]), tuple((question[a:b], words) for a, b, words in sorted(chosen))
