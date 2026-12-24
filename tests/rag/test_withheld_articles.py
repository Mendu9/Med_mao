"""P11 2.1: a committed list of articles never used as evidence, applied after retrieval on both tiers, with reasons."""
from __future__ import annotations

import json

import pytest

from mao.rag import withheld
from mao.rag.retrieval import serving
from mao.rag.retrieval.hybrid import PackageUnavailable

LISTED = "PMC9022811"


def _chunk(doc_id: str, n: int = 0) -> dict:
    return {"doc_id": doc_id, "chunk_id": f"{doc_id}:{n}", "text": "a passage", "source": f"{doc_id}.txt"}


def test_the_list_names_the_expression_of_concern_with_its_reason() -> None:
    entries = withheld.entries()
    assert LISTED in entries
    assert "Expression of Concern" in entries[LISTED].reason and entries[LISTED].checked == "2026-12-11"
    for article, entry in entries.items():
        assert withheld.ARTICLE_ID.fullmatch(article) and entry.reason and entry.source


@pytest.mark.parametrize("tier", ["cloud", "replica"])
def test_a_listed_article_is_dropped_after_retrieval_on_either_tier(monkeypatch, tier) -> None:
    served = [_chunk("PMC1"), _chunk(LISTED), _chunk(LISTED, 1), _chunk("PMC2")]

    def cloud(query, package, depth):
        if tier == "replica":
            raise ConnectionError("cloud down")
        return list(served)

    monkeypatch.setattr(serving, "native_hybrid_search", cloud)
    monkeypatch.setattr(serving.replica, "replica_search", lambda q, p, d: list(served))
    candidates, got_tier, _ = serving.serve_candidates("q", object(), 10)
    assert [c["doc_id"] for c in candidates] == ["PMC1", "PMC2"] and got_tier == tier


def test_an_article_is_recognised_by_its_source_when_it_has_no_doc_id() -> None:
    kept = withheld.drop([{"chunk_id": "x", "source": f"pmc/{LISTED}.txt", "text": "t"}, _chunk("PMC3")])
    assert [c.get("doc_id") for c in kept] == ["PMC3"]


@pytest.mark.parametrize("bad", ['{"schema": "other", "articles": []}', "not json",
                                 '{"schema": "mao.rag.withheld/1.0.0", "articles": [{"id": "PMC1"}]}'])
def test_a_list_that_cannot_be_read_refuses_retrieval_rather_than_serving_unfiltered(monkeypatch, tmp_path, bad) -> None:
    path = tmp_path / "withheld.json"
    path.write_text(bad, encoding="utf-8")
    monkeypatch.setattr(withheld, "LIST_PATH", path)
    withheld.clear_cache()
    monkeypatch.setattr(serving, "native_hybrid_search", lambda q, p, d: [_chunk("PMC1")])
    try:
        with pytest.raises(PackageUnavailable):
            serving.serve_candidates("q", object(), 10)
    finally:
        withheld.clear_cache()


def test_the_committed_list_parses_as_its_declared_schema() -> None:
    data = json.loads(withheld.LIST_PATH.read_text(encoding="utf-8"))
    assert data["schema"] == withheld.SCHEMA


@pytest.mark.parametrize("article", [LISTED, "35446890", "PMID:35446890", " pmc9022811 "])
def test_one_lookup_answers_for_a_pmcid_or_a_pmid(article) -> None:
    """P04J's PubMed results carry PMIDs; the library carries PMCIDs. One call answers both."""
    assert "Expression of Concern" in withheld.reason_for(article)


@pytest.mark.parametrize("article", ["PMC1", "12345", "", None, "not an id"])
def test_an_article_not_on_the_list_has_no_reason(article) -> None:
    assert withheld.reason_for(article) is None


def test_a_pubmed_result_is_dropped_by_its_pmid() -> None:
    kept = withheld.drop([{"pmid": "35446890", "text": "t"}, {"pmid": "1", "text": "u"}])
    assert [c["pmid"] for c in kept] == ["1"]


def test_a_result_is_dropped_when_any_of_its_ids_is_withheld() -> None:
    kept = withheld.drop([{"pmid": "1", "doc_id": "PMC9022811", "text": "t"},
                          {"pmid": "", "source": "https://pmc.ncbi.nlm.nih.gov/articles/PMC9022811/", "text": "u"},
                          {"pmid": "2", "doc_id": "PMC2", "text": "v"}])
    assert [c["text"] for c in kept] == ["v"]


@pytest.mark.parametrize("chunk", [{"doc_id": "pmc9022811"}, {"source": "pubmed:35446890"},
                                   {"source": "PMID: 35446890"}, {"doc_id": "PMC9022811_chunk_3"}])
def test_every_written_form_of_a_withheld_id_is_caught(chunk) -> None:
    assert withheld.drop([chunk]) == []


def test_a_pmc_number_is_not_mistaken_for_a_pmid() -> None:
    assert withheld.drop([{"doc_id": "PMC35446890"}]) == [{"doc_id": "PMC35446890"}]


def test_the_congress_supplement_naming_a_child_is_withheld_with_its_reason() -> None:
    """Owner ruling A17 (2026-12-16): PMC13111897 names a 12-year-old patient by initials and is one 854,560-character
    chunk. It is withheld now; splitting it is Phase 3 work."""
    reason = withheld.reason_for("PMC13111897")
    assert reason is not None and "initials" in reason
    assert withheld.is_withheld({"doc_id": "PMC13111897", "source": "PMC13111897"})
    assert withheld.reason_for("PMC9022811") is not None
