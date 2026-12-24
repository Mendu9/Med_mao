"""The W9 linking lexicon: the W7-S1 lexicon's pinned sources with declared precision filters.

* MONDO terms for non-human animals (label contains "non-human animal" or ends in a declared species)
  are skipped;
* any source surface written in capitals (letters/digits only, <= 6 characters, e.g. "AIDS", "ACR") is
  matched case-sensitively, so ordinary words ("aids") never reach it;
* declared generic surfaces (root classes such as "disease", qualifiers such as "chronic") are skipped.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

from mao.rag.graph_w7s1.lexicon import PRIMEKG_TYPES, Entry, Lexicon, _mondo_terms, normalise

LEXICON_VERSION = "mao.w9.lexicon/1.0.0"
NON_HUMAN_SPECIES = frozenset({
    "rabbit", "dog", "cat", "horse", "cattle", "pig", "sheep", "goat", "mouse", "rat", "chicken", "bird",
    "fish", "primate", "monkey", "ferret", "hamster", "guinea pig", "cow", "swine", "canine", "feline", "equine",
    "bovine", "porcine", "ovine", "caprine", "avian", "murine",
})
GENERIC_SURFACES = frozenset({
    "disease", "disorder", "syndrome", "neoplasm", "injury", "lesion", "not rare", "rare", "common", "chronic",
    "acute", "right", "left", "affected", "mild", "moderate", "severe", "progressive", "episodic", "recurrent",
    "onset", "death", "pain", "normal", "abnormal", "high", "low", "increased", "decreased",
})
_CAPS = re.compile(r"\A[A-Z0-9]{2,6}\Z")


def non_human(label: str) -> bool:
    low = label.lower()
    if "non-human animal" in low:
        return True
    tail = low.rsplit(",", 1)[-1].strip() if "," in low else ""
    return tail in NON_HUMAN_SPECIES


def _add(lex: Lexicon, surface: str, entry: Entry, *, case_sensitive: bool) -> None:
    if normalise(surface) in GENERIC_SURFACES:
        return
    lex.add(surface, entry, case_sensitive=case_sensitive or bool(_CAPS.match(surface.strip())))


def build_lexicon(primekg_nodes: Path, mondo_obo: Path) -> Lexicon:
    lex = Lexicon()
    for mondo_id, label, synonyms in _mondo_terms(mondo_obo):
        if non_human(label):
            continue
        entry = Entry(mondo_id, "disease", label)
        _add(lex, label, entry, case_sensitive=False)
        for synonym in synonyms:
            _add(lex, synonym, entry, case_sensitive=False)
    with primekg_nodes.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            mapped = PRIMEKG_TYPES.get(row["node_type"])
            if mapped is None:
                continue
            entity_type, source = mapped
            name = row["node_name"].strip()
            if entity_type == "biological_process" and len(name.split()) < 2:
                continue
            _add(lex, name, Entry(f"{source}:{row['node_id']}", entity_type, name), case_sensitive=entity_type == "gene")
    return lex


__all__ = ["GENERIC_SURFACES", "LEXICON_VERSION", "NON_HUMAN_SPECIES", "build_lexicon", "non_human"]
