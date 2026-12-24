"""W7-S1 S1G: the graph candidate's linking rules, provenance and bounded deterministic expansion."""
from __future__ import annotations

import ast
from pathlib import Path

from mao.rag.graph_w7s1.build import build_graph, passage_edges
from mao.rag.graph_w7s1.expand import GraphIndex, expand, rrf_fuse
from mao.rag.graph_w7s1.extract import extract
from mao.rag.graph_w7s1.lexicon import Entry, Lexicon, normalise

REPO = Path(__file__).resolve().parents[2]


def _lexicon() -> Lexicon:
    lex = Lexicon()
    lex.add("donepezil", Entry("DrugBank:DB00843", "drug", "Donepezil"), case_sensitive=False)
    lex.add("Alzheimer disease", Entry("MONDO:0004975", "disease", "Alzheimer disease"), case_sensitive=False)
    lex.add("Alzheimer's disease", Entry("MONDO:0004975", "disease", "Alzheimer disease"), case_sensitive=False)
    lex.add("dementia", Entry("MONDO:0001627", "disease", "dementia"), case_sensitive=False)
    lex.add("Dementia", Entry("HPO:0000726", "phenotype", "Dementia"), case_sensitive=False)
    lex.add("APOE", Entry("NCBI:348", "gene", "APOE"), case_sensitive=True)
    lex.add("APP", Entry("NCBI:351", "gene", "APP"), case_sensitive=True)
    lex.add("bradycardia", Entry("HPO:0001662", "phenotype", "Bradycardia"), case_sensitive=False)
    lex.add("PD", Entry("MONDO:0005180", "disease", "Parkinson disease"), case_sensitive=False)
    lex.add("PD", Entry("MONDO:0000001", "disease", "other disease"), case_sensitive=False)
    return lex


class TestLinking:
    def test_normalisation(self) -> None:
        assert normalise("Alzheimer’s  Disease") == normalise("alzheimer disease") == "alzheimer disease"

    def test_disease_beats_phenotype_and_other_collisions_are_refused(self) -> None:
        lex = _lexicon()
        entry, ambiguous = lex.resolve(lex.lookup("dementia"))
        assert entry is not None and entry.canonical_id == "MONDO:0001627" and not ambiguous
        entry, ambiguous = lex.resolve(lex.lookup("PD"))
        assert entry is None and ambiguous

    def test_gene_symbols_and_short_surfaces_are_case_sensitive(self) -> None:
        lex = _lexicon()
        assert lex.lookup("APP") and not lex.lookup("app") and not lex.lookup("App")

    def test_extraction_prefers_the_longest_span_and_refuses_ambiguity(self) -> None:
        text = "Donepezil is used in Alzheimer's disease. PD patients may develop dementia."
        mentions = extract(text, _lexicon(), [])
        by_surface = {m.surface: m for m in mentions}
        assert by_surface["Alzheimer's disease"].canonical_id == "MONDO:0004975"
        assert by_surface["PD"].canonical_id is None and by_surface["PD"].ambiguous
        assert [m.sentence for m in mentions] == sorted(m.sentence for m in mentions)

    def test_ner_spans_are_type_filtered(self) -> None:
        text = "Bradycardia occurred."
        mention = extract(text, _lexicon(), [(0, 11, "CHEMICAL")])[0]
        assert mention.canonical_id == "HPO:0001662"  # the dictionary span wins the tie; NER label is recorded
        assert mention.ner_label == "CHEMICAL"


class TestEdgesCarryProvenance:
    TEXT = "Donepezil treats Alzheimer disease. APOE is studied. Donepezil can cause bradycardia."

    def test_edges_only_within_a_sentence_with_their_sentence_span(self) -> None:
        mentions = extract(self.TEXT, _lexicon(), [])
        edges = passage_edges("c1", "PMC1", self.TEXT, mentions)
        keys = {k for k, _ in edges}
        assert keys == {("DrugBank:DB00843", "MONDO:0004975"), ("DrugBank:DB00843", "HPO:0001662")}
        for _, evidence in edges:
            sentence = self.TEXT[evidence.sentence_start:evidence.sentence_end]
            assert sentence.startswith("Donepezil") and evidence.chunk_id == "c1" and evidence.doc_id == "PMC1"
        treat = next(e for k, e in edges if "MONDO:0004975" in k)
        assert treat.triggers == ("treats",)

    def test_identity_is_reproducible_and_sensitive(self) -> None:
        passages = [{"chunk_id": "c1", "doc_id": "PMC1", "text": self.TEXT}]
        mentions = {"c1": extract(self.TEXT, _lexicon(), [])}
        one = build_graph(passages, mentions).identity({"p": 1})
        assert one == build_graph(passages, mentions).identity({"p": 1})
        assert one != build_graph(passages, mentions).identity({"p": 2})


class TestExpansion:
    def _index(self) -> GraphIndex:
        passages = [
            {"chunk_id": "a", "doc_id": "D1", "text": "Donepezil treats Alzheimer disease."},
            {"chunk_id": "b", "doc_id": "D2", "text": "APOE is associated with Alzheimer disease."},
            {"chunk_id": "c", "doc_id": "D3", "text": "APOE and APP were measured."},
            {"chunk_id": "d", "doc_id": "D4", "text": "Donepezil alone."},
        ]
        lex = _lexicon()
        mentions = {p["chunk_id"]: extract(p["text"], lex, []) for p in passages}
        return GraphIndex(build_graph(passages, mentions))

    def test_hops_are_bounded_ordered_and_carry_why(self) -> None:
        index = self._index()
        c = expand(index, ["DrugBank:DB00843"], "entity")
        assert c.documents == ("D1", "D4") and c.hop1 == ()
        d = expand(index, ["DrugBank:DB00843"], "hop1")
        assert d.hop1 == ("MONDO:0004975",) and "D1" in d.documents
        e = expand(index, ["DrugBank:DB00843"], "hop2")
        assert e.hop2 == ("NCBI:348",) and "D2" in e.documents
        assert any(r.startswith("edge:") for r in e.provenance["D2"])
        assert expand(index, ["DrugBank:DB00843"], "hop2", max_neighbours=0).hop1 == ()

    def test_rrf_is_deterministic(self) -> None:
        assert rrf_fuse(["D1", "D2"], ["D3", "D1"], weight=0.5) == rrf_fuse(["D1", "D2"], ["D3", "D1"], weight=0.5)
        assert rrf_fuse(["D1", "D2"], ["D3", "D1"], weight=0.5)[0] == "D1"


def test_no_request_path_module_imports_the_graph_candidate() -> None:
    offenders = []
    for path in (REPO / "mao").rglob("*.py"):
        # graph_w9 (W9 R_GRAPH, ESC-W9-3) is the offline rebuild of this candidate: off the request path itself,
        # so it may reuse graph_w7s1; nothing else may import either (tests/evallab/test_off_request_path.py).
        # mao/benchmarks (W8, Group D) is offline too: nothing outside the offline packages imports it
        # (tests/evallab/test_off_request_path.py), so its reuse of the graph_w7s1 extractor cannot reach a request.
        if "graph_w7s1" in path.parts or "graph_w9" in path.parts or path.parts[-3:-1] == ("benchmarks", "static_router"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            name = node.module if isinstance(node, ast.ImportFrom) else None
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
            if any(mod in (name or "") or any(mod in n for n in names) for mod in ("graph_w7s1", "graph_w9")):
                offenders.append(str(path.relative_to(REPO)))
    assert offenders == []
