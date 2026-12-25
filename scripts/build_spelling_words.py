"""Build the frozen word lists of the public search's spelling step (ruling on C3, 2026-12-24).

Run once, by hand; the request path reads only the committed file `mao/data/spelling_words.json`. It reads files that
were downloaded before, and sends nothing.

- `medicines`: every word of a medicine's name. A word on it is never corrected, and a word one typing error away from
  one is left as typed. Sources: MeSH 2027, the names and entry terms of each substance with a pharmacologic action,
  and the heading of any substance one error away from a medicine we know (cytisine, near cytidine); and RxNorm's
  Current Prescribable Content, the names of ingredients and brands that RxNorm itself assigned. Left out: a word MeSH
  gives as another spelling of a medicine we know, and of nothing else ("asprin", in a record that also says aspirin).
- `english`: the whole words of two published tokenizers, one medical and one general. A word on it is never corrected.

Usage: python scripts/build_spelling_words.py SUPP_XML DESC_XML PRESCRIBE_ZIP MEDICAL_VOCAB GENERAL_VOCAB
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import zipfile
from collections.abc import Iterable, Iterator
from itertools import chain
from pathlib import Path
from xml.etree.ElementTree import iterparse  # the files are NLM's own, read by hand on the build path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mao.public_search import spelling  # noqa: E402

OUT = ROOT / "mao" / "data" / "spelling_words.json"
_WORD = re.compile(r"[a-z]{4,}")
_RXNORM_KINDS = {"IN", "PIN", "BN", "MIN"}  # ingredient, precise ingredient, brand, several ingredients


def _mesh(path: Path, record: str, name: str) -> Iterator[tuple[set[str], set[str], bool]]:
    """Each substance: the words of its heading, of all its names, and whether it has a pharmacologic action."""
    context = iterparse(path, events=("start", "end"))
    _, root = next(context)
    for event, node in context:
        if event == "end" and node.tag == record:
            if node.get("SCRClass") == "1" or any((t.text or "").startswith("D")  # tree D: chemicals and drugs
                                                  for t in node.iterfind("TreeNumberList/TreeNumber")):
                heading = node.findtext(f"{name}/String") or ""
                names = [s.text or "" for s in node.iterfind("ConceptList/Concept/TermList/Term/String")]
                yield (set(_words([heading])), set(_words([heading, *names])),
                       node.find("PharmacologicalActionList") is not None)
            root.clear()


def _from_mesh(records: Iterable[tuple[set[str], set[str], bool]]) -> tuple[set[str], set[str]]:
    """The words to keep, and the words that are only another spelling of a medicine we know."""
    ours = spelling.medicine_words()
    near: dict[str, frozenset[str]] = {}
    keep: set[str] = set()
    ours_misspelt: set[str] = set()
    another: set[str] = set()
    for heading, names, has_action in records:
        for word in names - ours:
            if word not in near:
                near[word] = frozenset(spelling.one_error_from(word) & ours)
            if near[word]:
                (ours_misspelt if near[word] & names else another).add(word)
        keep |= names if has_action else {w for w in heading if len(w) >= spelling.SHORTEST and near.get(w)}
    return keep, ours_misspelt - another


def _rxnorm(path: Path) -> Iterator[str]:
    with zipfile.ZipFile(path) as archive, archive.open("rrf/RXNCONSO.RRF") as lines:
        for line in lines:
            field = line.decode("utf-8").split("|")
            if field[11] == "RXNORM" and field[12] in _RXNORM_KINDS:
                yield field[14]


def _words(names: Iterable[str]) -> list[str]:
    return sorted({word for name in names for word in _WORD.findall(name.lower())})


def _whole_words(path: Path) -> set[str]:
    return {w for w in path.read_text(encoding="utf-8").split() if _WORD.fullmatch(w)}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(supp: Path, desc: Path, prescribe: Path, medical: Path, general: Path) -> None:
    kept, misspelt = _from_mesh(chain(_mesh(supp, "SupplementalRecord", "SupplementalRecordName"),
                                      _mesh(desc, "DescriptorRecord", "DescriptorName")))
    medicines = sorted((kept | set(_words(_rxnorm(prescribe)))) - misspelt)
    english = sorted(_whole_words(medical) | _whole_words(general))
    OUT.write_text(json.dumps({
        "purpose": "Words the public search's spelling step never corrects. Frozen: built once by "
                   "scripts/build_spelling_words.py; not the most current data available from NLM.",
        "credit": "This product uses publicly available data from the U.S. National Library of Medicine (NLM), "
                  "National Institutes of Health, Department of Health and Human Services; NLM is not responsible for "
                  "the product and does not endorse or recommend this or any other product.",
        "sources": [
            {"list": "medicines", "name": "Medical Subject Headings (MeSH), 2027", "files": {
                "https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/xmlmesh/supp2027.xml": _sha256(supp),
                "https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/xmlmesh/desc2027.xml": _sha256(desc)},
             "read": "2026-12-24", "terms": "NLM Terms and Conditions for MeSH: free to use and redistribute with "
                                            "credit to NLM and the version named"},
            {"list": "medicines", "name": "RxNorm Current Prescribable Content, 2026-12-07 (source RXNORM only)",
             "files": {"https://download.nlm.nih.gov/rxnorm/RxNorm_full_prescribe_12072026.zip": _sha256(prescribe)},
             "read": "2026-12-24", "terms": "public domain, no licence required (NLM)"},
            {"list": "english", "name": "Whole words of the tokenizer of ncbi/MedCPT-Cross-Encoder",
             "files": {"vocab.txt": _sha256(medical)}, "read": "2026-12-24", "terms": "public domain (NCBI)"},
            {"list": "english", "name": "Whole words of the tokenizer of cross-encoder/ms-marco-MiniLM-L-6-v2",
             "files": {"vocab.txt": _sha256(general)}, "read": "2026-12-24", "terms": "Apache-2.0"},
        ],
        "medicines": " ".join(medicines), "english": " ".join(english)}, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8", newline="\n")
    print(len(medicines), "medicine words,", len(english), "English words,", OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:6]))
