"""W7-S1 graph candidate: the linking lexicon from pinned, licence-checked sources (build-time only).

Canonical ids:

``disease``            ``MONDO:nnnnnnn`` - MONDO v2026-09-01 labels and EXACT synonyms (not DEPRECATED,
                       not AMBIGUOUS-typed; obsolete terms skipped). PrimeKG disease nodes are not used:
                       PrimeKG groups diseases (e.g. Parkinson disease is a grouped node), MONDO is the
                       canonical system.
``gene``               ``NCBI:<id>``     PrimeKG gene/protein symbols
``drug``               ``DrugBank:<id>`` PrimeKG drug names
``phenotype``          ``HPO:<id>``      PrimeKG effect/phenotype names
``pathway``            ``REACTOME:<id>`` PrimeKG pathway names
``biological_process`` ``GO:<id>``       PrimeKG biological_process names (multi-word only - single
                       words such as 'aging' or 'memory' are generic prose, not process mentions)

Matching rules (W7-S1 resolution GRAPH + amendment A1): surfaces are normalised (lower-case,
typographic apostrophes, "'s" dropped, hyphens/slashes to spaces, whitespace collapsed); gene
symbols and any surface of <= 3 characters match only CASE-SENSITIVELY as written in the source;
a surface whose candidates are exactly one disease and one phenotype resolves to the disease;
any other surface with more than one canonical id is AMBIGUOUS and refused.
"""
from __future__ import annotations

import csv
import hashlib
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

LEXICON_VERSION = "mao.w7s1.lexicon/1.0.0"
PRIMEKG_TYPES: Mapping[str, tuple[str, str]] = {
    "gene/protein": ("gene", "NCBI"),
    "drug": ("drug", "DrugBank"),
    "effect/phenotype": ("phenotype", "HPO"),
    "pathway": ("pathway", "REACTOME"),
    "biological_process": ("biological_process", "GO"),
}
CASE_SENSITIVE_MAX_LEN = 3
MAX_NGRAM = 10

_APOS = str.maketrans({"’": "'", "‘": "'", "ʼ": "'"})
_SPLIT = re.compile(r"[\s\-/]+")


def normalise(surface: str) -> str:
    text = surface.translate(_APOS).lower()
    text = re.sub(r"'s\b", "", text)
    text = text.replace("'", "")
    return " ".join(t for t in _SPLIT.split(text) if t)


@dataclass(frozen=True)
class Entry:
    canonical_id: str
    entity_type: str
    label: str


@dataclass
class Lexicon:
    """normalised surface -> candidate entries; exact-case surfaces -> entries (case-sensitive table)."""

    folded: dict[str, set[Entry]] = field(default_factory=lambda: defaultdict(set))
    exact: dict[str, set[Entry]] = field(default_factory=lambda: defaultdict(set))
    labels: dict[str, Entry] = field(default_factory=dict)

    def add(self, surface: str, entry: Entry, *, case_sensitive: bool) -> None:
        surface = " ".join(surface.split())
        if len(surface) < 2:
            return
        if case_sensitive or len(normalise(surface)) <= CASE_SENSITIVE_MAX_LEN:
            self.exact[surface].add(entry)
        else:
            self.folded[normalise(surface)].add(entry)
        self.labels.setdefault(entry.canonical_id, entry)

    def resolve(self, candidates: Iterable[Entry]) -> tuple[Entry | None, bool]:
        """(entry, ambiguous). Amendment A1: one disease + one phenotype -> the disease."""
        cands = sorted(set(candidates), key=lambda e: (e.entity_type, e.canonical_id))
        if not cands:
            return None, False
        if len({e.canonical_id for e in cands}) == 1:
            return cands[0], False
        types = sorted(e.entity_type for e in cands)
        if len(cands) == 2 and types == ["disease", "phenotype"]:
            return next(e for e in cands if e.entity_type == "disease"), False
        return None, True

    def lookup(self, surface_as_written: str) -> list[Entry]:
        found = set(self.exact.get(" ".join(surface_as_written.split()), set()))
        if len(normalise(surface_as_written)) > CASE_SENSITIVE_MAX_LEN:
            found |= self.folded.get(normalise(surface_as_written), set())
        return list(found)

    def digest(self) -> str:
        h = hashlib.sha256(LEXICON_VERSION.encode())
        for table in (self.folded, self.exact):
            for key in sorted(table):
                h.update(key.encode("utf-8"))
                for e in sorted(table[key], key=lambda x: x.canonical_id):
                    h.update(f"|{e.canonical_id}|{e.entity_type}".encode())
        return h.hexdigest()


def _mondo_terms(path: Path) -> Iterable[tuple[str, str, list[str]]]:
    """(MONDO id, label, EXACT synonyms) for every non-obsolete term."""
    term: dict[str, Any] = {}

    def flush() -> Iterable[tuple[str, str, list[str]]]:
        if term.get("id", "").startswith("MONDO:") and not term.get("obsolete") and term.get("name"):
            yield str(term["id"]), str(term["name"]), list(term.get("syn", []))

    for line in path.read_text(encoding="utf-8").splitlines():
        if line == "[Term]" or line.startswith("[Typedef]"):
            yield from flush()
            term = {} if line == "[Term]" else {"skip": True}
            continue
        if term.get("skip"):
            continue
        if line.startswith("id: "):
            term["id"] = line[4:].strip()
        elif line.startswith("name: "):
            term["name"] = line[6:].strip()
        elif line.startswith("is_obsolete: true"):
            term["obsolete"] = True
        elif line.startswith("synonym: "):
            match = re.match(r'synonym: "(.*)" (EXACT|RELATED|BROAD|NARROW)(.*)$', line)
            if match and match.group(2) == "EXACT" and "DEPRECATED" not in match.group(3) \
                    and "AMBIGUOUS" not in match.group(3):
                term.setdefault("syn", []).append(match.group(1).replace('\\"', '"'))
    yield from flush()


def build_lexicon(primekg_nodes: Path, mondo_obo: Path) -> Lexicon:
    lex = Lexicon()
    for mondo_id, label, synonyms in _mondo_terms(mondo_obo):
        entry = Entry(mondo_id, "disease", label)
        lex.add(label, entry, case_sensitive=False)
        for synonym in synonyms:
            lex.add(synonym, entry, case_sensitive=False)
    with primekg_nodes.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            mapped = PRIMEKG_TYPES.get(row["node_type"])
            if mapped is None:
                continue
            entity_type, source = mapped
            name = row["node_name"].strip()
            if entity_type == "biological_process" and len(name.split()) < 2:
                continue
            entry = Entry(f"{source}:{row['node_id']}", entity_type, name)
            lex.add(name, entry, case_sensitive=entity_type == "gene")
    return lex


__all__ = ["Entry", "Lexicon", "LEXICON_VERSION", "MAX_NGRAM", "build_lexicon", "normalise"]
