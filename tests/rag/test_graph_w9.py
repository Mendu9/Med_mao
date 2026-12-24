"""R_GRAPH rebuild (mao.rag.graph_w9): extraction, linking and relation rules are deterministic and as declared."""
from __future__ import annotations

from mao.rag.graph_w7s1.extract import Mention
from mao.rag.graph_w7s1.lexicon import Entry, Lexicon
from mao.rag.graph_w9 import build, extract, lexicon

STROKE = Entry("MONDO:0005098", "disease", "stroke disorder")
AIS_GENE = Entry("NCBI:367", "gene", "AR")
ANDROGEN = Entry("MONDO:0019154", "disease", "androgen insensitivity syndrome")
STATIN = Entry("DrugBank:DB1", "drug", "atorvastatin")
TAU_A = Entry("NCBI:1", "gene", "tau-a")
TAU_B = Entry("NCBI:2", "gene", "tau-b")


def _lex() -> Lexicon:
    lex = Lexicon()
    lex.add("acute ischemic stroke", STROKE, case_sensitive=False)
    lex.add("AIS", ANDROGEN, case_sensitive=True)
    lex.add("atorvastatin", STATIN, case_sensitive=False)
    lex.add("taupathy", TAU_A, case_sensitive=False)
    lex.add("taupathy", TAU_B, case_sensitive=False)
    lex.add("tau alpha", TAU_A, case_sensitive=False)
    return lex


def test_abbreviation_definitions_from_text_and_lists() -> None:
    defs = extract.definitions(["Patients with acute ischemic stroke (AIS) were enrolled.",
                                "Abbreviations: LC locus coeruleus, ROI = region of interest"])  # corpus formats
    assert defs == {"AIS": "acute ischemic stroke", "LC": "locus coeruleus", "ROI": "region of interest"}
    assert extract.definitions(["values in the cohort (CC) were"]) == {}  # letters do not match: no definition


def test_defined_acronym_links_only_through_its_long_form() -> None:
    cands, rule = extract.candidates_for("AIS", {"AIS": "acute ischemic stroke"}, _lex(), None)
    assert (rule, [c.canonical_id for c in cands]) == ("abbreviation", ["MONDO:0005098"])
    assert extract.candidates_for("AIS", {}, _lex(), None) == ([], "short_undefined")
    assert extract.candidates_for("Chronic", {}, _lex(), None) == ([], "generic")


def test_document_extraction_resolves_ambiguity_from_context() -> None:
    passages = [{"chunk_id": "c1", "text": "Acute ischemic stroke (AIS) was treated with atorvastatin.", "section": "x"},
                {"chunk_id": "c2", "text": "In AIS the tau alpha level and taupathy differ.", "section": "x"}]
    out = extract.extract_document(passages, _lex(), {})
    linked = {(m.chunk_id if hasattr(m, "chunk_id") else c, m.surface): m.canonical_id
              for c, ms in out.items() for m in ms}
    assert linked[("c2", "AIS")] == "MONDO:0005098"  # never the androgen-insensitivity entry
    assert linked[("c1", "atorvastatin")] == "DrugBank:DB1"
    assert linked[("c2", "taupathy")] == "NCBI:1"  # ambiguous, resolved by the unambiguous 'tau alpha' in-document
    assert out == extract.extract_document(passages, _lex(), {})  # deterministic


def _m(start: int, end: int, cid: str) -> Mention:
    return Mention(start, end, "x", "dict", None, cid, "disease", False, 0)


def test_edges_need_a_trigger_between_and_a_body_sentence() -> None:
    text = "Atorvastatin reduces the risk of stroke."
    ms = [_m(0, 12, "DrugBank:DB1"), _m(33, 39, "MONDO:0005098")]
    edges = build.passage_edges("c", "d", text, "results", ms)
    assert [k for k, _ in edges] == [("DrugBank:DB1", "MONDO:0005098")] and edges[0][1].triggers == ("reduces_risk",)
    assert build.passage_edges("c", "d", text, "materials-and-methods", ms) == []
    plain = "Atorvastatin and stroke were recorded."
    assert build.passage_edges("c", "d", plain, "results", [_m(0, 12, "A:1"), _m(17, 23, "B:2")]) == []
    assert not build.edge_sentence_ok("12.5 (3.1) 44 0.03 17 [9-22] 31")
    assert not build.edge_sentence_ok("Abbreviations: AD Alzheimer disease, treated")


def test_lexicon_filters() -> None:
    assert lexicon.non_human("X-linked paralytic tremor, PLP1-related, rabbit")
    assert lexicon.non_human("androgen insensitivity syndrome, non-human animal")
    assert not lexicon.non_human("Alzheimer disease")
    lex = Lexicon()
    lexicon._add(lex, "AIDS", Entry("MONDO:1", "disease", "AIDS"), case_sensitive=False)
    lexicon._add(lex, "disease", Entry("MONDO:2", "disease", "disease"), case_sensitive=False)
    assert lex.lookup("AIDS") and not lex.lookup("aids") and not lex.lookup("disease")
