"""The automatic wrong-medicine check (owner rulings on the fifth run, 2026-12-17, point 4), like the dose check.

Written apart from the app's relevance code (`mao.public_search.medicines`), from the frozen vocabulary file alone:
for each medicine or class a question names, each study shown must name it in its title (a class: the class or any
member), and each library passage in its own text. A question's word with a medicine's ending that is not in the
vocabulary must appear itself. Plain word matching on lower-cased text with hyphens and slashes read as spaces.
"""
from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path

VOCABULARY = Path(__file__).resolve().parents[2] / "mao" / "data" / "medicine_vocabulary.json"
_ENDINGS = ("pril", "sartan", "statin", "xaban", "gatran", "olol", "parin", "mab", "gliflozin", "glutide", "dipine",
            "triptan", "gepant", "teplase", "prazole", "coxib", "profen", "azepam", "zolam", "oxetine", "faxine",
            "triptyline", "semide", "thiazide", "gliptin", "floxacin", "cycline", "cillin", "mycin", "tidine", "racetam")
#: Review of 1fcccb1..da9a564, HIGH-2: the check's own list of medicines outside the vocabulary (written here, not read
#: from the app): a question naming one needs it in each shown title and passage.
_OWN_NAMES = (
    "isosorbide", "nortriptyline", "mirtazapine", "trazodone", "quetiapine", "risperidone", "haloperidol",
    "fosphenytoin", "riluzole", "dexamethasone", "prednisolone", "methylprednisolone", "prednisone", "insulin",
    "lithium", "zopiclone", "naproxen", "codeine", "tramadol", "morphine", "oxycodone", "folic acid", "omega-3",
    "fish oil", "levothyroxine", "omeprazole", "pantoprazole", "esomeprazole", "lansoprazole", "ranitidine",
    "famotidine", "diclofenac", "celecoxib", "hydroxychloroquine", "allopurinol", "ivermectin", "pentoxifylline",
    "estrogen", "oestrogen", "testosterone", "sertraline", "citalopram", "escitalopram", "fluoxetine",
    "amitriptyline", "gabapentin", "pregabalin", "carbidopa", "ropinirole", "pramipexole", "rasagiline", "selegiline",
    "amantadine", "semaglutide", "liraglutide", "empagliflozin", "dapagliflozin", "ibuprofen", "paracetamol",
    "acetaminophen", "metformin", "melatonin", "zolpidem", "tirzepatide", "ozempic", "mounjaro", "wegovy")
_NOT = {"april", "somatostatin", "myostatin", "oncostatin", "follistatin", "cystatin", "nystatin"}


def _plain(text: str) -> str:
    text = text.lower().replace("‐", " ").replace("‑", " ").replace("’", "'")
    return " " + " ".join(re.sub(r"[^a-z0-9β' ]+", " ", text).split()) + " "


def _has(text: str, name: str) -> bool:
    name = _plain(name).strip()
    # Dev-benchmark ruling 5: a class written with an apostrophe ("ARB's") is the class.
    return any(f" {name}{end} " in text for end in ("", "s", "es", "'s"))


@cache
def _groups() -> list[tuple[frozenset[str], frozenset[str]]]:
    """(the names a question may use, the names a title must use) of each medicine and class."""
    vocabulary = json.loads(VOCABULARY.read_text(encoding="utf-8"))
    meds = vocabulary["medicines"]
    groups = []
    for medicine in meds.values():
        groups.append((frozenset(medicine["names"] + medicine["question_names"]), frozenset(medicine["names"])))
    for spec in vocabulary["classes"].values():
        members = [n for m in spec["members"] for n in meds[m]["names"]]
        groups.append((frozenset(spec["names"] + spec["question_names"]), frozenset(spec["names"] + members)))
    return groups


def asked(question: str) -> list[frozenset[str]]:
    """The title names of each medicine or class *question* names (a name inside a longer one named is not read)."""
    text = _plain(question)
    found: list[tuple[str, frozenset[str]]] = []
    for ask, title in _groups():
        for name in ask:
            if _has(text, name):
                found.append((_plain(name).strip(), title))
    longest = [(n, t) for n, t in found if not any(n != m and f" {n} " in f" {m} " for m, _ in found)]
    out = list(dict.fromkeys(t for _, t in longest))
    known = {_plain(n).strip() for ask, title in _groups() for n in ask | title}
    for name in _OWN_NAMES:
        plain = _plain(name).strip()
        if plain not in known and _has(text, name):
            out.append(frozenset({plain}))
    for word in text.split():
        stem = word[:-1] if word.endswith("s") else word
        if stem.endswith(_ENDINGS) and stem not in _NOT and stem not in known and word not in known:
            out.append(frozenset({stem}))
    return out


def wrong_medicine(question: str, texts: list[str]) -> list[str]:
    """The texts (study titles, or passages) that do not name every medicine or class *question* names."""
    needed = asked(question)
    return [t for t in texts if not all(any(_has(_plain(t), n) for n in names) for names in needed)]
