"""P11 2.2: beside each source, its year and kind, from the library's own data or PubMed's publication types.

Never a guess: a library "research-article" may or may not be a trial, so it is "kind unknown".
"""
from __future__ import annotations

import json

import pytest

from mao.rag import source_labels as labels


def test_the_label_file_covers_the_served_library() -> None:
    data = json.loads(labels.LABELS_PATH.read_text(encoding="utf-8"))
    assert data["schema"] == labels.SCHEMA and len(data["articles"]) == 584
    assert all(set(row) == {"year", "type", "pmid"} for row in data["articles"].values())


@pytest.mark.parametrize("article, expected", [
    ("PMC13145179", "2026 · conference abstract"),     # an ESOC 2026 abstract, no PubMed id
    ("PMC10141044", None),                              # checked below against the file
])
def test_a_library_article_is_labelled_from_the_library(article, expected) -> None:
    label = labels.source_label(article)
    if expected:
        assert label == expected
    else:
        assert label.endswith(("review", "case report", "conference abstract", "kind unknown"))


def test_a_research_article_is_kind_unknown_rather_than_a_guessed_trial() -> None:
    data = json.loads(labels.LABELS_PATH.read_text(encoding="utf-8"))["articles"]
    article = next(a for a, row in data.items() if row["type"] == "research-article")
    assert labels.source_label(article) == f"{data[article]['year']} · kind unknown"


@pytest.mark.parametrize("types, kind", [
    (["Journal Article", "Randomized Controlled Trial"], "trial"),
    (["Clinical Trial, Phase III"], "trial"),
    (["Systematic Review", "Meta-Analysis"], "review"),
    (["Review"], "review"),
    (["Case Reports"], "case report"),
    (["Congress"], "conference abstract"),
    (["Journal Article"], "kind unknown"),
    (["Review", "Randomized Controlled Trial"], "review"),   # two kinds: the fixed precedence (P11 review LOW-2)
    ([], "kind unknown"),
])
def test_a_pubmed_result_is_labelled_from_its_publication_types(types, kind) -> None:
    assert labels.source_label("12345678", year="2021", publication_types=types) == f"2021 · {kind}"


def test_a_pmid_in_the_library_without_types_uses_the_library() -> None:
    data = json.loads(labels.LABELS_PATH.read_text(encoding="utf-8"))["articles"]
    article, row = next((a, r) for a, r in data.items() if r["pmid"] and r["type"] == "case-report")
    assert labels.source_label(row["pmid"]) == labels.source_label(article) == f"{row['year']} · case report"


@pytest.mark.parametrize("article", ["PMC1", "999999999", "", None, "x"])
def test_an_unknown_article_says_so(article) -> None:
    assert labels.source_label(article) == "year unknown · kind unknown"


@pytest.mark.parametrize("year", ["2021a", "<b>", "21", 2021.5])
def test_a_year_that_is_not_four_digits_is_not_shown(year) -> None:
    assert labels.source_label("1", year=year, publication_types=["Review"]) == "year unknown · review"


def test_the_writer_keeps_served_articles_only_and_invents_nothing() -> None:
    from scripts.write_source_labels import labels as write

    provenance = {"documents": {
        "PMC1": {"year": "2020", "article_type": "case-report", "pmid": "11"},
        "PMC2": {"year": "2021", "article_type": "research-article", "pmid": "22"},
        "PMC3": {"year": "", "article_type": "", "pmid": ""}}}
    out = write(provenance, [{"pmcid": "PMC2", "reason": "license"}])
    assert out["schema"] == labels.SCHEMA
    assert out["articles"] == {"PMC1": {"year": "2020", "type": "case-report", "pmid": "11"},
                               "PMC3": {"year": "", "type": "", "pmid": ""}}
