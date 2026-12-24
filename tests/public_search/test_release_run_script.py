"""P11 section 3: the release run keeps NCBI's records whole and removes only the contact-detail elements."""
from __future__ import annotations

from pathlib import Path

from mao.public_search import pubmed
from tests.public_search.records import raw

from scripts.run_release_test import kept_chunks, strip_contacts  # noqa: E402


def test_nested_reference_lists_are_removed_whole() -> None:
    body = (b"<A><ReferenceList><Title>R</Title><ReferenceList><Reference>x</Reference></ReferenceList>"
            b"<Reference>y</Reference></ReferenceList><B>kept</B></A>")
    assert strip_contacts(body) == b"<A><B>kept</B></A>"


def test_authors_affiliations_and_investigators_are_removed() -> None:
    body = (b'<A><AuthorList CompleteYN="Y"><Author><AffiliationInfo><Affiliation>x@example.org</Affiliation>'
            b"</AffiliationInfo></Author></AuthorList><InvestigatorList><Investigator/></InvestigatorList><B/></A>")
    assert strip_contacts(body) == b"<A><B/></A>"


def test_copyright_lines_with_a_publishers_address_are_removed() -> None:
    body = (b"<Abstract><AbstractText>Kept.</AbstractText><CopyrightInformation>\xc2\xa9 OUP. "
            b"journals.permissions@example.org</CopyrightInformation></Abstract>")
    assert strip_contacts(body) == b"<Abstract><AbstractText>Kept.</AbstractText></Abstract>"


def test_the_records_parse_the_same_after_stripping() -> None:
    for name in ("aspirin_efetch.xml", "guideline_efetch.xml"):
        body = raw(name)
        assert pubmed.parse_records(strip_contacts(body)) == pubmed.parse_records(body)


def test_each_shown_passage_is_kept_in_a_window_of_its_chunk_with_the_chunks_hash() -> None:
    import hashlib

    long = "x" * 2000 + "Gamma is here." + "y" * 2000
    chunks = [{"text": long, "metadata": {"doc_id": "PMC1"}}, {"text": "Write to a@example.org.", "metadata": {}},
              {"text": "Delta.", "metadata": {"doc_id": "PMC2"}}]
    kept = kept_chunks(chunks, [{"text": "Gamma is here."}, {"text": "Delta."}])
    assert [k["metadata"] for k in kept] == [{"doc_id": "PMC1"}, {"doc_id": "PMC2"}]
    assert kept[0]["chunk_sha256"] == hashlib.sha256(long.encode("utf-8")).hexdigest()
    assert long[kept[0]["offset"]:].startswith(kept[0]["text"]) and "Gamma is here." in kept[0]["text"]
    assert len(kept[0]["text"]) == 500 + len("Gamma is here.") + 500
    assert kept[1] == {"text": "Delta.", "metadata": {"doc_id": "PMC2"}, "offset": 0,
                       "chunk_sha256": hashlib.sha256(b"Delta.").hexdigest()}
    assert kept_chunks(chunks, []) == []

