"""Build the frozen word list for terms in an uploaded report (senior reviewer, 2026-12-25: "medical terms only").

Run once, by hand; the request path reads only `mao/data/report_vocabulary.json`. It reads a file that was downloaded
before, and sends nothing. A report uses words a visitor's question rarely does, so this list adds, by whole MeSH classes:

- `sign`: signs and symptoms, bleeding, changes of shape such as narrowing or enlargement, drooping lids, eye movements;
- `medicine`: every substance MeSH lists with a pharmacologic action.

What the other lists of `mao/public_search` hold is left out here. A name of one everyday English word is left out, but
for a medicine's own heading ("Midazolam"; not the trade name "Marble"). A name with a figure
and no word of five letters is left out ("33 74", "at 10"): a number or a sentence of the page could be written the same.

Usage: python scripts/build_report_vocabulary.py DESC_XML
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from xml.etree.ElementTree import iterparse  # NLM's own file, read by hand on the build path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mao.public_search import area, concepts, medicines, report_terms  # noqa: E402
from scripts.build_area_vocabulary import _name, _under  # noqa: E402

OUT = ROOT / "mao" / "data" / "report_vocabulary.json"
SIGNS = ("C23.888", "C23.550.414", "C23.300", "C11.338.204", "C11.590", "C10.292.562")
PHARMACOLOGIC_ACTIONS = "D27.505"
_ACTIONS = "PharmacologicalActionList/PharmacologicalAction/DescriptorReferredTo/DescriptorUI"


def _records(path: Path):
    context = iterparse(path, events=("start", "end"))
    _, root = next(context)
    for event, node in context:
        if event == "end" and node.tag == "DescriptorRecord":
            yield (node.findtext("DescriptorUI") or "", node.findtext("DescriptorName/String") or "",
                   [t.text or "" for t in node.iterfind("TreeNumberList/TreeNumber")],
                   [t.text or "" for t in node.iterfind("ConceptList/Concept/TermList/Term/String")],
                   {a.text for a in node.iterfind(_ACTIONS)})
            root.clear()


def main(desc: Path) -> None:
    uses = {ui for ui, _, trees, _, _ in _records(desc) if _under(trees, (PHARMACOLOGIC_ACTIONS,))}
    known = set(concepts._by_phrase()) | set(area._names())
    found: dict[str, dict] = {}
    for ui, heading, trees, terms, actions in _records(desc):
        medicine = any(t.startswith("D") for t in trees) and bool(actions & uses)
        if not (medicine or _under(trees, SIGNS)) or medicine and medicines._flat(heading) in medicines._entries():
            continue
        plain = {n for n in map(_name, terms) if n}
        if medicine and re.fullmatch(r"[A-Za-z]{7,}", heading):
            plain.add(concepts.normalise(heading))
        names = sorted({report_terms.american(n) for n in plain if report_terms._own(n) and not re.search(r"\d{3}", n)} - known)
        if names:
            found[heading] = {"ui": ui, "kind": "medicine" if medicine else "sign", "names": names}
    OUT.write_text(json.dumps({
        "purpose": "Signs and medicines looked for in an uploaded report, beside the vocabularies of the public search. "
                   "Frozen: built once by scripts/build_report_vocabulary.py; not the most current data available from NLM.",
        "credit": "MeSH is a product of the U.S. National Library of Medicine. NLM does not endorse this product.",
        "sources": [{"name": "Medical Subject Headings (MeSH), 2027",
                     "terms": "NLM Terms and Conditions: free to use with credit",
                     "file": "https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/xmlmesh/desc2027.xml",
                     "sha256": hashlib.sha256(desc.read_bytes()).hexdigest(), "read": "2026-12-25"}],
        "terms": found}, indent=0, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(len(found), "headings,", sum(len(e["names"]) for e in found.values()), "names,", OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
