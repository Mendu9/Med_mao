"""The passage selector: sentence-aligned, ranked against the question, deterministic, bounded."""
from __future__ import annotations

from types import SimpleNamespace

from mao.rag import evidence_bundle as eb
from mao.rag.chunking import sentence_spans


def _chunk(name: str, text: str) -> SimpleNamespace:
    return SimpleNamespace(text=text, score=0.5, metadata={"source": name, "chunk_id": name, "title": f"About {name}"})


FILLER = "Unrelated material sits here. " * 300
ANSWER = "Zorvexin halved stroke recurrence (RR 0.50; 95% CI 0.4-0.6)."
QUESTION = "Does zorvexin change stroke recurrence?"


def test_the_passage_that_answers_is_found_wherever_it_sits() -> None:
    bundle = eb.build_bundle(QUESTION, [_chunk("A", FILLER), _chunk("B", f"{FILLER}{ANSWER} {FILLER}")])
    assert bundle[0].text == ANSWER and bundle[0].source_id == "B"


def test_every_passage_is_whole_sentences_of_its_paper() -> None:
    text = " ".join(f"Zorvexin study number {i} measured stroke at 1.{i} percent." for i in range(80))
    starts_ends = sentence_spans(text)
    for item in eb.build_bundle(QUESTION, [_chunk("A", text)]):
        a = text.index(item.text)
        assert a in {s for s, _ in starts_ends} and a + len(item.text) in {e for _, e in starts_ends}


def test_the_same_request_gives_the_same_bundle() -> None:
    chunks = [_chunk(n, f"{FILLER}{ANSWER} Stroke recurrence in {n} fell.") for n in "ABC"]
    assert eb.build_bundle(QUESTION, chunks) == eb.build_bundle(QUESTION, chunks)


def test_the_budget_holds_whatever_is_retrieved() -> None:
    chunks = [_chunk(f"P{i}", f"Zorvexin and stroke recurrence, take {i}. " * 2_000) for i in range(30)]
    snippets = [{"title": "t", "href": f"https://e.org/{i}", "body": "zorvexin stroke " * 500} for i in range(9)]
    bundle = eb.build_bundle(QUESTION, chunks, web=snippets)
    corpus = sum(len(e.text) for e in bundle if e.trust_tier == eb.CORPUS)
    assert corpus <= eb.MAX_CORPUS_CHARS
    assert sum(len(e.text) for e in bundle if e.trust_tier == eb.EXTERNAL) <= eb.MAX_EXTERNAL_CHARS


def test_one_paper_cannot_fill_the_bundle() -> None:
    chunks = [_chunk("LONG", "Zorvexin stroke recurrence fell again. " * 500), _chunk("B", ANSWER)]
    assert {e.source_id for e in eb.build_bundle(QUESTION, chunks)} == {"LONG", "B"}


def test_a_question_that_shares_no_word_still_has_evidence() -> None:
    assert eb.build_bundle("Qwxyz?", [_chunk("A", "First sentence. Second sentence. Third.")])


def test_a_paper_is_one_entry_with_its_title_and_passages() -> None:
    text = f"{ANSWER} {FILLER}Zorvexin was safe in stroke."
    out = eb.render_bundle(eb.build_bundle(QUESTION, [_chunk("A", text)]))
    assert out.count("[RAG 1]") == 1 and "source: A | title: About A" in out
    assert ANSWER in out and "Zorvexin was safe in stroke." in out


def test_a_plain_document_is_rendered_as_its_text() -> None:
    assert eb.render_bundle(["alpha", {"text": "beta"}, None]) == "alpha\n\nbeta"


def test_no_evidence_is_no_bundle() -> None:
    assert eb.build_bundle(QUESTION, []) == [] and eb.render_bundle([]) == ""


def test_a_finding_is_never_shown_without_the_sentence_that_qualifies_it() -> None:
    text = f"{FILLER}{ANSWER} However, this was not replicated in later work. {FILLER}"
    assert "not replicated" in eb.build_bundle(QUESTION, [_chunk("A", text)])[0].text


def test_a_sentence_that_leans_on_the_one_before_brings_it() -> None:
    text = f"{FILLER}The trial was stopped early. These results show zorvexin halved stroke recurrence. {FILLER}"
    assert "stopped early" in eb.build_bundle(QUESTION, [_chunk("A", text)])[0].text


def test_a_paper_with_no_sentences_still_gives_evidence() -> None:
    """An empty bundle reads as "nothing to check", so the answer would go out unchecked."""
    assert eb.build_bundle(QUESTION, [_chunk("A", "no terminator here " * 600)])


def test_a_chain_of_qualifiers_stays_whole() -> None:
    text = f"{FILLER}{ANSWER} This was in mice. However, humans showed harm. {FILLER}"
    assert "humans showed harm" in eb.build_bundle(QUESTION, [_chunk("A", text)])[0].text
