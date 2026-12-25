"""One typing error in a medicine or a condition, corrected before the question is read (ruling on C3, 2026-12-24).

A word is corrected only when all of these hold; otherwise it stays as typed:

- it has five letters or more, in lower case (the first word of the text may start with a capital when a word in lower
  case follows it), and nothing beside it says it is a person's name;
- it is unknown: in none of our vocabularies and on neither frozen list (`mao/data/spelling_words.json`);
- one error away (a letter missing, added or changed, or two swapped), with the same first letter, is one word of the
  medicine or concept vocabulary, and no other medicine, ours or listed, is as near;
- the corrected word is part of a medicine or a concept the search recognises.

Two errors in a word are out of scope, and can land one error from another medicine: "enaapril" is read as enalapril,
though benazapril may have been meant. A surname in lower case
with no title, given name or relation beside it cannot be told from a word; the page shows what was typed and what was
searched. Nothing here is logged.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from functools import cache
from pathlib import Path

from mao.core.deident.lexicon import GIVEN_NAMES, PARTICLES, TITLES
from mao.public_search import concepts, medicines, rules

WORDS_PATH = Path(__file__).resolve().parents[1] / "data" / "spelling_words.json"
GERMAN_PATH = WORDS_PATH.with_name("german_words.json")
#: A shorter word has too many neighbours.
SHORTEST = 5
#: No word of the vocabularies is longer; the strings one error from a word grow with the square of its length.
_LONGEST = 30
#: A text with more different errors than this is no question with a typing error; it stays as typed.
_MOST_ERRORS = 40
#: Nor is a text longer than this: reading its medicines and conditions takes seconds.
_LONGEST_TEXT = 2000
#: In the dosing refusal's reading, a listed name must have this many letters: "router" is no misspelt "Outer".
_LISTED_SHORTEST = 7
_LETTERS = "abcdefghijklmnopqrstuvwxyz"
_WORD = re.compile(r"[a-z]{2,}")
_TYPED = re.compile(r"[^\W\d_]+")
#: Words of the vocabularies that name no medicine or condition by themselves.
_GENERIC = frozenset(
    "acid sodium potassium calcium magnesium anhydrous hydrate trihydrate salt chloride sulfate acetate hydrochloride "
    "therapy treatment oral novel direct agent agents drug drugs blocker blockers inhibitor inhibitors agonist "
    "agonists antagonist antagonists receptor type low high dose weight fast release extended human recombinant plus "
    "with from".split())
#: Another condition than its neighbour in the vocabulary (hfref); added by hand (ruling on C3, point 5).
_KNOWN_BY_HAND = frozenset({"hfmref"})
#: What stands before a person's name.
_BEFORE_A_NAME = TITLES | GIVEN_NAMES | frozenset(
    "patient named called name surname husband wife partner spouse mum mom mother dad father son daughter brother sister "
    "uncle aunt cousin grandma grandpa grandmother grandfather friend neighbour neighbor nurse doctor boss colleague "
    "manager teacher client resident roommate flatmate".split())
#: "my name is ...", "surname was ..."
_IS = frozenset({"is", "was"})
_POSSESSIVE = re.compile(r"['’]s\s+\Z", re.IGNORECASE)
_NAME = frozenset({"name", "surname"})
#: What follows a person at the start of a text ("Strok takes warfarin").
_AFTER_A_NAME = frozenset("takes took has had is was aged suffers suffered needs s".split())


@cache
def _entries() -> tuple[dict[str, frozenset[str]], frozenset[str]]:
    """Every word of the two vocabularies with what it names, and which of them are medicines' words."""
    names: dict[str, set[str]] = defaultdict(set)
    vocabulary = medicines._vocabulary()
    for kind in ("medicines", "classes"):
        for key, entry in vocabulary[kind].items():
            for name in (*entry["names"], *entry["question_names"]):
                for word in _parts(name):
                    names[word].add(f"{kind}:{key}")
    for name in (*rules._DRUG_NAMES, *medicines._MORE_UNLISTED):
        for word in _parts(name):
            names.setdefault(word, {f"unlisted:{word}"})
    ours = frozenset(names)
    for entry in concepts._vocabulary()["concepts"].values():
        for name in entry["names"]:
            for word in concepts.normalise(name).split():
                if len(word) > 3 and word not in ours:
                    names[word].add(f"concept:{word}")
    return {word: frozenset(of) for word, of in names.items()}, ours


def _parts(name: str) -> list[str]:
    return [w for w in _WORD.findall(name.lower()) if len(w) > 3 and w not in _GENERIC]


def medicine_words() -> frozenset[str]:
    """The words that name a medicine or a class of the vocabulary."""
    return _entries()[1]


@cache
def _lists() -> tuple[frozenset[str], frozenset[str]]:
    """The listed medicines' names, and every known word."""
    lists = json.loads(WORDS_PATH.read_text(encoding="utf-8"))
    listed = frozenset(lists["medicines"].split())
    return listed, listed | frozenset(lists["english"].split()) | _entries()[0].keys() | _KNOWN_BY_HAND


@cache
def english_words() -> frozenset[str]:
    return frozenset(json.loads(WORDS_PATH.read_text(encoding="utf-8"))["english"].split())


@cache
def german_words() -> frozenset[str]:
    """The ordinary German words that equal or nearly equal a medicine's name (`scripts/build_german_words.py`)."""
    return frozenset(json.loads(GERMAN_PATH.read_text(encoding="utf-8"))["words"].split())


@cache
def _german_brands() -> frozenset[str]:
    return frozenset(word for word in german_words() if medicines.named(word))


def without_german_words(text: str) -> str:
    """German *text* without the ordinary words that are also a medicine's brand name ("rufen", to call)."""
    return _TYPED.sub(lambda m: " " if m.group(0).lower() in _german_brands() else m.group(0), text)


@cache
def any_medicine() -> frozenset[str]:
    """The words that name a medicine, ours or listed. A part of a name ("lich", "alter", "fish") does not count: a word
    of our vocabulary that names none by itself must be as long as a listed one, and no English word."""
    ours = {w for w in medicine_words()
            if medicines.named(w) or len(w) >= _LISTED_SHORTEST and w not in english_words()}
    return frozenset(ours | {w for w in _lists()[0] if len(w) >= _LISTED_SHORTEST})


def one_error_from(word: str) -> set[str]:
    """Every string one typing error away from *word*: a letter missing, added or changed, or two swapped."""
    halves = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    return ({a + b[1:] for a, b in halves if b} | {a + c + b for a, b in halves for c in _LETTERS}
            | {a + c + b[1:] for a, b in halves if b for c in _LETTERS}
            | {a + b[1] + b[0] + b[2:] for a, b in halves if len(b) > 1}) - {word}


def same(a: str, b: str) -> bool:
    """Whether two vocabulary words name the same medicine, or are two forms of one word."""
    names, ours = _entries()
    if names.get(a, frozenset()) & names.get(b, frozenset()) or a.rstrip("s") == b.rstrip("s"):
        return True
    stem = max(SHORTEST, len(a) - 3)
    return a not in ours and b not in ours and a[:stem] == b[:stem]


@cache
def _ours_by_letter() -> dict[str, tuple[str, ...]]:
    out: dict[str, list[str]] = defaultdict(list)
    for word in sorted(medicine_words()):
        out[word[0]].append(word)
    return {letter: tuple(words) for letter, words in out.items()}


def _within_two(word: str, near: set[str]) -> set[str]:
    """Our medicines' words with *word*'s first letter at most two errors away; *near* is `one_error_from(word)`."""
    return {w for w in _ours_by_letter().get(word[0], ()) if abs(len(w) - len(word)) <= 2
            and (w in near or not near.isdisjoint(one_error_from(w)))}


def _known(word: str) -> bool:
    return not SHORTEST <= len(word) <= _LONGEST or not word.isascii() or word in _lists()[1]


def target(word: str) -> str | None:
    """The one vocabulary word that *word*, in lower case, is a typing error of, or None."""
    if _known(word):
        return None
    names, ours = _entries()
    near = one_error_from(word)
    found = sorted(near & names.keys(), key=lambda w: (w not in ours, len(w), w))
    if not found or found[0][0] != word[0] or not all(same(found[0], w) for w in found):
        return None
    if any(not same(found[0], w) for w in (near & _lists()[0]) - names.keys()):
        return None  # as near to a medicine that is only listed
    if found[0] in ours and any(not same(found[0], w) for w in _within_two(word, near)):
        return None
    return found[0]


def _may_be_a_name(text: str, match: re.Match[str]) -> bool:
    """Whether a title, a given name, a relation or "name is" stands before the word, with at most initials and
    particles between ("mr j van ..."), or a given name after it."""
    lead = text[max(0, match.start() - 60):match.start()]
    before = [w.lower() for w in _TYPED.findall(lead)]
    if _POSSESSIVE.search(lead) and before[-2:-1] and before[-2] not in _NAME:
        before = []  # "my dad's stroke" is what he has; "my name's ..." is a name
    while before and (len(before[-1]) == 1 or before[-1] in PARTICLES):
        before.pop()
    after = _TYPED.match(text[match.end():].lstrip(" ,\t\n"))
    return bool(before and before[-1] in _BEFORE_A_NAME or len(before) > 1 and before[-1] in _IS and before[-2] in _NAME
                or after and after.group(0).lower() in GIVEN_NAMES)


def _case_allows(text: str, match: re.Match[str]) -> bool:
    """Whether the word is in lower case, or is the first word, as phones write it ("Asprin prevents stroke?"). Any
    other capital may start a name."""
    word = match.group(0)
    if word.islower():
        return True
    after = re.match(r"\s+([^\W\d_]+)", text[match.end():])
    return bool(word[1:].islower() and not _TYPED.search(text[:match.start()]) and after and after.group(1).islower()
                and after.group(1) not in _AFTER_A_NAME)


def _recognised(text: str) -> set[str]:
    """The words of the medicines and concepts the search reads in *text*."""
    found = {w for m in medicines._question_regex().finditer(text) for w in _WORD.findall(m.group(0).lower())}
    rest = concepts._read(medicines.without_medicines(text))
    return found.union(*(m.group(0).split() for m in concepts._phrase_regex().finditer(rest)))


def correct(text: str) -> str:
    """*text* with each typing error of the module docstring corrected."""
    if len(text) > _LONGEST_TEXT:
        return text
    targets: dict[str, str | None] = {}  # for this call only: no cache may hold a word of a question
    found = {}
    for m in _TYPED.finditer(text):
        typed = m.group(0).lower()
        if _known(typed) or not _case_allows(text, m) or _may_be_a_name(text, m):
            continue
        if typed not in targets:
            targets[typed] = target(typed)
            if sum(1 for word in targets.values() if word) > _MOST_ERRORS:
                return text
        if word := targets[typed]:
            found[m.start()] = (m, word)
    if not found:
        return text
    recognised = _recognised(_with(text, found.values()))
    return _with(text, [(m, word) for m, word in found.values()
                        if word in recognised or concepts.normalise(word) in recognised])


def _with(text: str, changes) -> str:
    out, at = [], 0
    for match, word in changes:
        out += [text[at:match.start()], word]
        at = match.end()
    return "".join([*out, text[at:]])


def as_medicines(text: str) -> str:
    """*text* with every unknown word one typing error from any medicine, ours or listed, read as a medicine. For the
    dosing refusal only: which medicine it is does not matter there. In a text with a German
    sentence an ordinary German word is never read as one, and a listed name counts as typed too
    ("Amitriptylin"), for the German names are not in our vocabulary."""
    from mao.public_search import refusals_german
    from mao.safety.emergency_german import is_german

    german = is_german(text) or any(is_german(part) for part in re.split(r"[.?!\n]", text))

    def read(match: re.Match[str]) -> str:
        word = match.group(0).lower()
        if german and (word in german_words() or refusals_german.names_a_class(word)):
            return match.group(0)  # (a class is read by the German rule itself)
        if german and word in any_medicine() and word not in english_words():
            return "warfarin"
        near = frozenset() if _known(word) else one_error_from(word)
        if any_medicine().isdisjoint(near):
            return match.group(0)
        # "colesterol" is a misspelt cholesterol: near a word of the area that names no medicine, and near none that does
        ours = near & (_entries()[0].keys())
        condition = any(w[0] == word[0] and rules._AREA.match(w) for w in ours) and not any(medicines.named(w) for w in ours)
        return match.group(0) if condition else "warfarin"
    return _TYPED.sub(read, text)
