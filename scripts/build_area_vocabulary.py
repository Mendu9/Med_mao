"""Build the frozen area vocabulary of search 1.2 (senior reviewer, 2026-12-24): the area's conditions and procedures by
their MeSH names, and the everyday phrases with the medical words studies use.

Run once, by hand; the request path reads only `mao/data/area_vocabulary.json`. It reads files that were downloaded
before, and sends nothing.

- `concepts`: every MeSH 2027 heading under the trees below, with its entry terms: diseases of the nervous system and of
  the heart and vessels, neurocognitive disorders, and the operations and treatments for them. Cancer is left out. A name
  of one everyday English word is left out.
- `everyday`: the phrases of `scripts/everyday_words_by_hand.py` (marked "hand"), and MedlinePlus's "also called" names of
  its topics whose MeSH heading is one of the concepts.

Usage: python scripts/build_area_vocabulary.py DESC_XML MEDLINEPLUS_TOPICS_XML
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from xml.etree.ElementTree import iterparse  # NLM's own files, read by hand on the build path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mao.public_search import concepts, spelling  # noqa: E402
from scripts.everyday_words_by_hand import ENTRIES  # noqa: E402

OUT = ROOT / "mao" / "data" / "area_vocabulary.json"
CONDITIONS = ("C10", "C14", "F03.615", "C23.888.592")
#: Operations on the heart, vessels and brain; electric and magnetic stimulation; clot and blood pressure treatment.
TREATMENTS = ("E04.100", "E04.525", "E04.928.220", "E02.331", "E02.621", "E02.319.913")
CANCER = "C04"
#: Pain of any part of the body and the eye are filed under the nervous system; they are not the demo's area.
NOT_AREA = ("C10.597.617", "C23.888.592.612", "C10.292.562", "C10.597.751.941", "C10.597.606.150.500.300")
BRAIN = ("C10.228", "C14")
_PLAIN = re.compile(r"[a-z0-9][a-z0-9 ]*")
#: Names that are everyday words, or mean something outside the area.
_NOT_NAMES = frozenset(
    "shock pain sleep coma dreams fatigue snoring falls thirst nausea vomiting itching sneezing hiccup chorea ties strokes "
    "back pain neck pain low back pain sciatica bites tics tic habits pica stuttering weakness numbness reflex "
    "carpal tunnel syndrome restless legs heat stroke heatstroke sunstroke sciatic neuralgia hearing loss deafness "
    "eye pain labor pain burning mouth syndrome renal colic flank pain".split()) | {
    "back pain", "neck pain", "low back pain", "heat stroke", "hearing loss", "eye pain", "labor pain", "renal colic",
    "flank pain", "shoulder pain", "pelvic pain", "nasal obstruction", "sun stroke", "varicose veins", "hemorrhoids"}

#: MedlinePlus names that are wider or other than the heading they are filed with.
_NOT_THE_SAME = {"acquired brain injury", "hypercoagulability", "cephalic disorders", "learning differences", "me cfs",
                 "parkinson disease dementia", "charley horse", "factor ix deficiency", "christmas disease"}

#: Short names and headings that the rules above leave out, though people ask about them (2026-12-27, the questions the
#: fourth fresh set found turned away). The headings are filed under cancer or metabolism too.
MORE_NAMES = {
    "Guillain-Barre Syndrome": ("guillain barre", "guillain barr"),  # ("Barré" is read without its last letter)
    "Myasthenia Gravis": ("myasthenia gravis", "myasthenia"),
    "Raynaud Disease": ("raynaud", "raynauds", "raynaud syndrome", "raynauds syndrome", "raynauds phenomenon"),
    "Hemangioma, Cavernous, Central Nervous System": (
        "cavernoma", "cavernomas", "cerebral cavernoma", "cerebral cavernomas", "cavernous malformation", "cavernous malformations",
        "cerebral cavernous malformation", "cerebral cavernous malformations", "cavernous angioma", "cavernous angiomas"),
    "Carpal Tunnel Syndrome": ("carpal tunnel",),
    "Varicose Veins": ("varicose veins",),
    "Hypercholesterolemia": ("hypercholesterolemia",),
    "Hyperlipoproteinemia Type II": ("familial hypercholesterolemia",),
    "Moyamoya Disease": ("moyamoya", "moya moya"),
}


def _name(term: str) -> str | None:
    """A heading or entry term as people write it, or None: "Stroke, Lacunar" is "lacunar stroke"."""
    first, comma, last = term.partition(", ")
    text = concepts.normalise(f"{last} {first}" if comma and "," not in last else term)
    if "," in last or not _PLAIN.fullmatch(text) or text in _NOT_NAMES or len(text) < 4:
        return None
    if " " not in text and (len(text) < 6 or text in spelling.english_words() and not _medical(text)):
        return None
    return text if len(text.split()) <= 6 else None


def _medical(word: str) -> bool:
    return bool(re.search(r"(?:itis|osis|emia|opathy|algia|plegia|paresis|ectomy|plasty|oma|esthesia|rrhage|rrhythmia|cardia)$", word))


def _headings(path: Path):
    context = iterparse(path, events=("start", "end"))
    _, root = next(context)
    for event, node in context:
        if event == "end" and node.tag == "DescriptorRecord":
            trees = [t.text or "" for t in node.iterfind("TreeNumberList/TreeNumber")]
            names = [t.text or "" for t in node.iterfind("ConceptList/Concept/TermList/Term/String")]
            yield node.findtext("DescriptorUI"), node.findtext("DescriptorName/String") or "", trees, names
            root.clear()


def _under(trees: list[str], roots: tuple[str, ...]) -> bool:
    return any(t == r or t.startswith(r + ".") for t in trees for r in roots)


def main(desc: Path, topics: Path) -> None:
    found: dict[str, dict] = {}
    for ui, heading, trees, terms in _headings(desc):
        more = MORE_NAMES.get(heading, ())
        kind = "condition" if _under(trees, CONDITIONS) or more else "intervention" if _under(trees, TREATMENTS) else ""
        if not kind or not more and (any(t.startswith(CANCER) for t in trees) or _under(trees, NOT_AREA) and not _under(trees, BRAIN)):
            continue
        names = sorted({n for n in map(_name, terms) if n} | ({concepts.normalise(heading)} if _name(heading) else set()) | set(more))
        if names:
            found[heading] = {"ui": ui, "kind": kind, "names": names}
    taken = {n for entry in found.values() for n in entry["names"]} | set(concepts._by_phrase())
    everyday = [{"say": say, "medical": medical, "sign": sign, "for": why, "from": "hand"} for say, medical, sign, why in ENTRIES]
    known = {concepts.normalise(h): h for h, entry in found.items() if entry["kind"] == "condition"}
    context = iterparse(topics, events=("start", "end"))
    _, root = next(context)
    for event, node in context:
        if event == "end" and node.tag == "health-topic":
            mesh = [concepts.normalise(d.text or "") for d in node.iterfind("mesh-heading/descriptor")]
            if node.get("language") == "English" and len(mesh) == 1 and mesh[0] in known:
                for other in node.iterfind("also-called"):
                    name = _name(other.text or "")
                    if name and name not in taken and name not in _NOT_THE_SAME:
                        everyday.append({"say": re.escape(name), "medical": known[mesh[0]].lower(), "sign": "",
                                         "for": node.get("title"), "from": "MedlinePlus"})
            root.clear()
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    OUT.write_text(json.dumps({
        "purpose": "The area's conditions and procedures, and everyday phrases with the medical words studies use, for "
                   "the public search. Frozen: built once by scripts/build_area_vocabulary.py; not the most current data "
                   "available from NLM.",
        "credit": "MeSH and MedlinePlus are products of the U.S. National Library of Medicine; the \"also called\" names "
                  "are from MedlinePlus.gov. NLM does not endorse this product.",
        "sources": [
            {"name": "Medical Subject Headings (MeSH), 2027", "terms": "NLM Terms and Conditions: free to use with credit",
             "file": "https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/xmlmesh/desc2027.xml", "sha256": sha(desc),
             "read": "2026-12-24"},
            {"name": "MedlinePlus Health Topics", "terms": "free to download and use with credit to MedlinePlus.gov",
             "file": "https://medlineplus.gov/xml/mplus_topics_2026-12-24.xml", "sha256": sha(topics), "read": "2026-12-25"},
            {"name": "scripts/everyday_words_by_hand.py", "terms": "written for this project", "read": "2026-12-25"}],
        "concepts": found, "everyday": everyday}, indent=0, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(len(found), "concepts,", sum(len(e["names"]) for e in found.values()), "names,", len(everyday), "everyday phrases,",
          sum(e["from"] != "hand" for e in everyday), "of them MedlinePlus,", OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:3]))
