"""Recorded NCBI responses, and records derived from them that NCBI must never get shown.

`aspirin_*` and `guideline_*` were recorded from E-utilities on 2026-12-13 (esearch as JSON, efetch as XML) for the
questions "Does aspirin prevent recurrent stroke?" and "guideline for the prevention of stroke in patients with stroke
and transient ischemic attack". Only `ReferenceList`, `InvestigatorList`, `AffiliationInfo` and `AuthorList` were removed, to keep
the files small and free of contact details; nothing that is shown was touched.
"""
from __future__ import annotations

import re
from pathlib import Path

DATA = Path(__file__).parent / "data"


def raw(name: str) -> bytes:
    return (DATA / name).read_bytes()


def articles(name: str) -> list[str]:
    """The `<PubmedArticle>` elements of a recorded efetch response, as text."""
    return re.findall(r"<PubmedArticle>.*?</PubmedArticle>", raw(name).decode("utf-8"), flags=re.S)


def article_set(*items: str) -> bytes:
    """An efetch response holding *items*, with the DOCTYPE line NCBI sends."""
    head = ('<?xml version="1.0" ?>\n<!DOCTYPE PubmedArticleSet PUBLIC "-//NLM//DTD PubMedArticle, 1st January '
            '2025//EN" "https://dtd.nlm.nih.gov/ncbi/pubmed/out/pubmed_250101.dtd">\n<PubmedArticleSet>\n')
    return (head + "".join(items) + "</PubmedArticleSet>").encode("utf-8")


def pmid(item: str) -> str:
    return re.search(r'<PMID Version="\d+">(\d+)</PMID>', item)[1]


def with_pmid(item: str, new: str) -> str:
    return re.sub(r'(<MedlineCitation[^>]*><PMID Version="\d+">)\d+(</PMID>)', rf"\g<1>{new}\g<2>", item, count=1)


def with_type(item: str, publication_type: str) -> str:
    """*item* with one more publication type."""
    return item.replace("</PublicationTypeList>",
                        f'<PublicationType UI="D000000">{publication_type}</PublicationType></PublicationTypeList>', 1)


def with_only_type(item: str, publication_type: str) -> str:
    """*item* whose publication types are only *publication_type*."""
    return re.sub(r"<PublicationTypeList>.*?</PublicationTypeList>",
                  f'<PublicationTypeList><PublicationType UI="D000000">{publication_type}</PublicationType>'
                  "</PublicationTypeList>", item, count=1, flags=re.S)


def with_link(item: str, ref_type: str) -> str:
    """*item* with a CommentsCorrections link of *ref_type* (a retraction notice, an expression of concern)."""
    link = (f'<CommentsCorrections RefType="{ref_type}"><RefSource>J X. 2026;1:1</RefSource>'
            '<PMID Version="1">99999999</PMID></CommentsCorrections>')
    if "<CommentsCorrectionsList>" in item:
        return item.replace("<CommentsCorrectionsList>", f"<CommentsCorrectionsList>{link}", 1)
    return item.replace("</MedlineCitation>", f"<CommentsCorrectionsList>{link}</CommentsCorrectionsList></MedlineCitation>", 1)


def with_abstract(item: str, abstract: str) -> str:
    return re.sub(r"<Abstract>.*?</Abstract>", f"<Abstract>{abstract}</Abstract>", item, count=1, flags=re.S)


ENTITY_EXPANSION = b"""<?xml version="1.0"?>
<!DOCTYPE PubmedArticleSet [
 <!ENTITY a "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa">
 <!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">
 <!ENTITY c "&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;">
]>
<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID Version="1">1</PMID><Article><ArticleTitle>&c;</ArticleTitle>
<PublicationTypeList><PublicationType>Meta-Analysis</PublicationType></PublicationTypeList>
<Abstract><AbstractText Label="CONCLUSIONS">&c;</AbstractText></Abstract></Article></MedlineCitation></PubmedArticle>
</PubmedArticleSet>"""

EXTERNAL_ENTITY = b"""<?xml version="1.0"?>
<!DOCTYPE PubmedArticleSet [<!ENTITY secret SYSTEM "file:///etc/passwd">]>
<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID Version="1">2</PMID><Article><ArticleTitle>T</ArticleTitle>
<PublicationTypeList><PublicationType>Meta-Analysis</PublicationType></PublicationTypeList>
<Abstract><AbstractText Label="CONCLUSIONS">&secret;</AbstractText></Abstract></Article></MedlineCitation>
</PubmedArticle></PubmedArticleSet>"""
