"""Which medicines a question names, and whether a study or passage concerns them.

Owner rulings on the fifth run (2026-12-17), points 2 and 3:

- The medicines and classes are those of a frozen vocabulary, `mao/data/medicine_vocabulary.json`, built once from
  MeSH (headings, entry terms with brand names, pharmacologic actions) by `scripts/build_medicine_vocabulary.py`, with
  its source recorded. A class named in a question ("ACE inhibitors", "anticoagulants", "statins") is recognised; a
  phrase that only resembles one ("angiotensin-converting enzyme" alone) is not.
- A word that looks like a medicine but is not in the vocabulary (a medicine's ending, such as -pril, -sartan, -statin,
  -xaban, -gatran, -olol, -parin or -mab) is a named medicine too: required by name.
- Every medicine or class a question names must be concerned, whatever joins them ("or", "versus", "than", "plus";
  fourth run, point 3). A PubMed record concerns a medicine only when its TITLE names it; a class, when its title
  names the class or any member. A library passage must name it in its own text. Nothing else counts: not the
  abstract, not the record's MeSH topics or substances. Showing nothing is acceptable.

A vitamin with its letter ("vitamin D") is a named medicine as well (review round 9).
"""
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

VOCABULARY_PATH = Path(__file__).resolve().parents[1] / "data" / "medicine_vocabulary.json"

#: The endings of a word that looks like a medicine (owner ruling, fifth run, point 2), less the everyday words and
#: substances that end so ("April", "somatostatin", "nystatin").
_ENDINGS = ("pril", "sartan", "statin", "xaban", "gatran", "olol", "parin", "mab", "gliflozin", "glutide", "dipine",
            "triptan", "gepant", "teplase",
            # review of 1fcccb1..da9a564, HIGH-1: the other endings of the rules' lexicon
            "prazole", "coxib", "profen", "azepam", "zolam", "oxetine", "faxine", "triptyline", "semide", "thiazide",
            "gliptin", "floxacin", "cycline", "cillin", "mycin", "tidine", "racetam")
#: Review of 1fcccb1..da9a564, HIGH-1: medicines outside the vocabulary are named medicines too, required in the
#: title as a lookalike is: every name of the rules' lexicon (read from it, so the two cannot drift apart) and these.
_MORE_UNLISTED = ("omeprazole", "pantoprazole", "esomeprazole", "lansoprazole", "ranitidine", "famotidine",
                  "diclofenac", "celecoxib", "hydroxychloroquine", "allopurinol", "ivermectin", "pentoxifylline",
                  "estrogen", "oestrogen", "testosterone", "sertraline", "citalopram", "escitalopram", "fluoxetine",
                  "amitriptyline", "gabapentin", "pregabalin", "carbidopa", "ropinirole", "pramipexole", "rasagiline",
                  "selegiline", "amantadine", "semaglutide", "liraglutide", "empagliflozin", "dapagliflozin")
_NOT_A_MEDICINE = ("april", "somatostatin", "myostatin", "oncostatin", "follistatin", "cystatin", "nystatin",
                   "non-statin", "nonstatin")
#: A separator inside a name: nothing, a space or any hyphen ("beta-blockers", "beta blockers", "betablockers").
_SEP = r"[\s\-‐‑–]*"
_SPLIT = re.compile(r"[\s\-‐‑–]+")
#: A medicine's name right after "non" names what is not it ("non-statin therapy").
_NOT_AFTER_NON = r"(?<!non-)(?<!non )(?<!non)"
#: "vitamin D or K" names two vitamins: read as "vitamin D or vitamin K".
_VITAMIN_LIST = re.compile(r"\b(vitamins?|vit\.?)([\s-]+[a-k]\d{0,2}\s*(?:,|or|and|/)\s*)([a-k]\d{0,2})\b",
                           re.IGNORECASE)
_VITAMIN = re.compile(r"(?:vitamins?|vit\.?)[\s-]+([a-k])\s?(\d{0,2})", re.IGNORECASE)
#: Vitamin D's and K's own names in records.
_VITAMIN_NAMES = {"d": ("vitamin d", "cholecalciferol", "colecalciferol", "ergocalciferol", "calcifediol",
                        "calcitriol", "hydroxyvitamin d", "dihydroxyvitamin d"),
                  "k": ("vitamin k", "phytomenadione", "phytonadione")}


@dataclass(frozen=True)
class Medicine:
    """A medicine, class or vitamin a question names: what a title or passage must say to concern it, and the names
    sent to PubMed for it (one of them required in the title)."""

    name: str
    kind: str  # "medicine", "class", "unlisted" or "vitamin"
    pattern: re.Pattern[str]
    search_names: tuple[str, ...]


def _name_regex(name: str) -> str:
    return _SEP.join(re.escape(token) for token in _SPLIT.split(name) if token)


def _alternation(names: Sequence[str]) -> str:
    return "|".join(_name_regex(n) for n in sorted(set(names), key=len, reverse=True))


def _lookalike(ending: str) -> str:
    return rf"(?!(?:{'|'.join(_NOT_A_MEDICINE)})\b)[a-z][\w-]*{ending}"


def _pattern(names: Sequence[str], ending: str = "") -> re.Pattern[str]:
    words = _alternation(names) + (f"|{_lookalike(ending)}" if ending else "")
    return re.compile(rf"{_NOT_AFTER_NON}\b(?:{words})(?:s|es)?(?!\w)", re.IGNORECASE)


@cache
def _vocabulary() -> dict:
    return json.loads(VOCABULARY_PATH.read_text(encoding="utf-8"))


def _flat(name: str) -> str:
    return _SPLIT.sub("", name.lower())


@cache
def _entries() -> dict[str, Medicine]:
    """Every medicine and class of the vocabulary, by each name a question may use for it (spaces and hyphens
    removed)."""
    vocabulary = _vocabulary()
    meds = vocabulary["medicines"]
    by_name: dict[str, Medicine] = {}
    for name, medicine in meds.items():
        entry = Medicine(name, "medicine", _pattern(medicine["names"]), tuple(medicine["names"]))
        for word in (*medicine["names"], *medicine["question_names"]):
            by_name.setdefault(_flat(word), entry)
    for name, spec in vocabulary["classes"].items():
        members = [n for m in spec["members"] for n in meds[m]["names"]]
        # Sent to PubMed: the class's names and its members' own names (not every brand: the term stays short).
        sent = tuple(dict.fromkeys([*spec["names"], *(meds[m]["names"][0] for m in spec["members"])]))
        entry = Medicine(name, "class", _pattern([*spec["names"], *members], spec["ending"]), sent)
        for word in (*spec["names"], *spec["question_names"]):
            by_name.setdefault(_flat(word), entry)
    return by_name


@cache
def _unlisted_names() -> tuple[str, ...]:
    """The lexicon's and the common medicines the vocabulary does not hold (not the bare word "vitamin")."""
    from mao.public_search.rules import _DRUG_NAMES

    entries = _entries()
    return tuple(n for n in dict.fromkeys((*_DRUG_NAMES, *_MORE_UNLISTED))
                 if n != "vitamin" and _flat(n) not in entries)


@cache
def _names_in_questions() -> list[str]:
    vocabulary = _vocabulary()
    return [*(n for m in vocabulary["medicines"].values() for n in (*m["names"], *m["question_names"])),
            *(n for c in vocabulary["classes"].values() for n in (*c["names"], *c["question_names"])),
            *_unlisted_names()]


@cache
def _question_regex() -> re.Pattern[str]:
    """A medicine or class in a question: a vocabulary name, a vitamin with its letter, or a medicine lookalike."""
    return re.compile(
        rf"\b(?:vitamins?|vit\.?)[\s-]+[a-k]\s?\d{{0,2}}\b"
        rf"|{_NOT_AFTER_NON}\b(?:{_alternation(_names_in_questions())})(?:s|es)?(?!\w)"
        rf"|\b(?!(?:{'|'.join(_NOT_A_MEDICINE)})\b)[a-z][\w-]*(?:{'|'.join(_ENDINGS)})s?\b",
        re.IGNORECASE)


def _medicine(word: str) -> Medicine:
    vitamin = _VITAMIN.fullmatch(word)
    if vitamin:
        letter, number = vitamin.group(1).lower(), vitamin.group(2)
        names = _VITAMIN_NAMES.get(letter, (f"vitamin {letter}{number}",))
        digits = rf"\s?{number}" if number else r"\d?"
        pattern = re.compile(rf"\b(?:{_alternation(names[1:]) or '(?!)'}|vit(?:amin)?s?\.?{_SEP}{letter}{digits})(?!\w)",
                             re.IGNORECASE)
        return Medicine(f"vitamin {letter}{number}", "vitamin", pattern, names[:1])
    entries = _entries()
    flat = _flat(word)
    for key in (flat, flat[:-1] if flat.endswith("s") else "", flat[:-2] if flat.endswith("es") else ""):
        if key and key in entries:
            return entries[key]
    name = word.lower()
    if name.endswith("s") and any(name[:-1].endswith(e) for e in _ENDINGS):
        name = name[:-1]
    return Medicine(name, "unlisted", _pattern([name]), (name,))


#: A run of hyphenated words longer than any medicine's name. A lookalike may hold hyphens, so such a run is searched
#: from each of its words to its end: its hyphens are read as spaces, and every name in it is still found.
_LONG_RUN = re.compile(r"[\w-]{80,}")


def _vitamins_apart(question: str) -> str:
    question = _LONG_RUN.sub(lambda m: m.group(0).replace("-", " "), question)
    for _ in range(3):
        question = _VITAMIN_LIST.sub(lambda m: f"{m.group(1)}{m.group(2)}vitamin {m.group(3)}", question)
    return question


def without_medicines(question: str) -> str:
    """*question* with each medicine, class or vitamin it names taken out (the rest is searched as free text)."""
    return _question_regex().sub(" ", _vitamins_apart(question))


def named(question: str) -> tuple[Medicine, ...]:
    """Each medicine, class or vitamin *question* names, in the order named, once each."""
    found: list[Medicine] = []
    for match in _question_regex().finditer(_vitamins_apart(question)):
        medicine = _medicine(match.group(0))
        if all(medicine.name != m.name for m in found):
            found.append(medicine)
    return tuple(found)


def concerns(text: str, medicines: Sequence[Medicine]) -> bool:
    """Whether *text* names every medicine in *medicines* (a class: the class or any member); always, when none."""
    return all(m.pattern.search(text) for m in medicines)


def concerns_passage(text: str, medicines: Sequence[Medicine]) -> bool:
    """Whether a library passage's own text names every medicine in *medicines* (not its source line)."""
    return concerns(text, medicines)


def concerns_study(study, medicines: Sequence[Medicine]) -> bool:
    """Whether a PubMed record's TITLE names every medicine in *medicines* (fifth run, point 3): nothing else counts."""
    return concerns(study.title, medicines)
