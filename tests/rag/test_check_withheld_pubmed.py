"""P11 2.1: the hand-run recheck of the library against PubMed. No request leaves: the fetch is a fake."""
from __future__ import annotations

import pytest

from scripts import check_withheld_pubmed as check

_RECORD = """<PubmedArticle><MedlineCitation><PMID Version="1">{pmid}</PMID>{comments}</MedlineCitation>
<PubmedData><PublicationTypeList>{types}</PublicationTypeList></PubmedData></PubmedArticle>"""


def _xml(records: dict[str, tuple[str, str]]) -> bytes:
    body = "".join(_RECORD.format(pmid=pmid, comments=c, types=t) for pmid, (c, t) in records.items())
    return f"<PubmedArticleSet>{body}</PubmedArticleSet>".encode()


def _comment(ref_type: str) -> str:
    return f'<CommentsCorrectionsList><CommentsCorrections RefType="{ref_type}"/></CommentsCorrectionsList>'


def test_it_flags_retractions_and_concerns_and_sends_ids_only() -> None:
    sent: list[list[str]] = []

    def fetch(pmids):
        sent.append(list(pmids))
        return _xml({"1": (_comment("RetractionIn"), ""), "2": (_comment("ExpressionOfConcernIn"), ""),
                     "3": ("", "<PublicationType>Retracted Publication</PublicationType>"),
                     "4": (_comment("ErratumIn"), "<PublicationType>Review</PublicationType>")})

    found = check.flagged(["1", "2", "3", "4"], fetch=fetch, batch=2)
    assert found == {"1": ["retraction"], "2": ["expression of concern"], "3": ["retraction"]}
    assert sent == [["1", "2"], ["3", "4"]] and all(p.isdigit() for batch in sent for p in batch)


def test_a_pmid_pubmed_did_not_return_is_reported_not_passed() -> None:
    found = check.flagged(["1", "9"], fetch=lambda ids: _xml({"1": ("", "")}))
    assert found == {"9": ["not returned by PubMed"]}


def test_the_report_names_what_is_new_and_what_needs_a_hand_check() -> None:
    rows = {"PMC1": {"pmid": "1"}, "PMC2": {"pmid": "2"}, "PMC3": {"pmid": ""}}
    report = check.report(rows, {"1": ["retraction"], "2": ["expression of concern"]}, withheld_pmids={"2"})
    assert report["new"] == {"PMC1": ["retraction"]}
    assert report["already_withheld"] == ["PMC2"]
    assert report["no_pmid_check_by_hand"] == ["PMC3"]


def test_a_non_numeric_pmid_is_never_sent() -> None:
    with pytest.raises(ValueError):
        check.flagged(["1", "x;drop"], fetch=lambda ids: _xml({}))
