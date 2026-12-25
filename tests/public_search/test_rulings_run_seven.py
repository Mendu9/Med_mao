"""Owner rulings on the seventh run (2026-12-17), point 1: retrieve broadly, then rerank.

The term: each medicine or class named (or a word that looks like one) required in the title, as before; every other
content word sent OR'ed, never AND'ed, so no word can empty the results and none is dropped (review HIGH-1). A
recognised concept is still sent whole, as one item of the OR group. The vocabulary no longer decides what is sent.
About forty candidates in PubMed's Best Match order; the reranker chooses what is shown.
"""
from __future__ import annotations

import json
import re
from urllib.parse import parse_qs, urlsplit

import pytest

from mao.public_search import concepts, pubmed

E07 = "Is dabigatran safer than warfarin for people with a mechanical heart valve?"
E08 = "Do ACE inhibitors slow memory decline in people with high blood pressure?"
RUN6_E03 = "Do beta-blockers help people with heart failure live longer?"
RUN6_E08 = "Do anticoagulants reduce strokes in people with heart failure who have a normal heart rhythm?"


def _top_level(term: str) -> list[str]:
    """The term's AND'ed parts, before the fixed limits."""
    body = term.split(f" AND ({pubmed._ALLOWED})")[0]
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(body):
        depth += ch == "("
        depth -= ch == ")"
        if depth == 0 and body.startswith(" AND ", i):
            parts.append(body[start:i])
            start = i + 5
    parts.append(body[start:])
    return [p.strip() for p in parts if p.strip()]


def _optional(term: str) -> list[str]:
    return [p for p in _top_level(term) if "[ti]" not in p]


@pytest.mark.parametrize("question", [E07, E08, RUN6_E03, RUN6_E08,
                                      "Does losing weight reduce episodes of atrial fibrillation?",
                                      "Does regular walking lower the chance of a stroke in older women?"])
def test_only_medicines_are_required_and_everything_else_is_one_or_group(question) -> None:
    term = pubmed.search_term(question)
    parts = _top_level(term)
    required = [p for p in parts if "[ti]" in p]
    assert all(re.fullmatch(r'\((?:"[^"]+"\[ti\](?: OR )?)+\)', p) for p in required), required
    assert len(parts) - len(required) <= 1


def test_words_outside_the_vocabulary_are_sent_not_dropped() -> None:
    e07 = " ".join(_optional(pubmed.search_term(E07)))
    assert {"mechanical", "valve"} <= set(re.findall(r"\b[a-z]+\b", e07))
    e08 = " ".join(_optional(pubmed.search_term(E08)))
    assert {"memory", "decline"} <= set(re.findall(r"\b[a-z]+\b", e08))


def test_outcome_words_are_never_required() -> None:
    term = pubmed.search_term(RUN6_E03)
    (optional,) = _optional(term)
    assert '"live"' not in term or optional.count("live") >= 1
    for part in _top_level(term):
        if "[ti]" in part:
            assert "live" not in part and "longer" not in part


def test_a_recognised_concept_is_one_whole_item_of_the_or_group() -> None:
    (optional,) = _optional(pubmed.search_term(RUN6_E08))
    groups = [c.group for c in concepts.recognised(RUN6_E08)]
    assert groups and all(g in optional for g in groups)
    assert " OR heart OR " not in f" {optional[1:-1]} " and " OR failure OR " not in f" {optional[1:-1]} "


def test_an_unlisted_lookalike_is_title_required_and_an_unknown_drug_word_is_sent() -> None:
    term = pubmed.search_term("Does fooxaban reduce strokes?")
    assert '"fooxaban"[ti]' in term
    (optional,) = _optional(pubmed.search_term("Does indobufen prevent strokes after a heart attack?"))
    assert "indobufen" in optional


def test_question_and_filler_words_are_not_sent() -> None:
    (optional,) = _optional(pubmed.search_term(E07))
    words = set(re.findall(r"(?<![\"\w])([a-z]+)(?![\"\w])", optional))
    assert not words & {"is", "than", "for", "with", "safer", "people"}
    assert pubmed._concepts("Is it better or worse?") == []


def test_about_forty_candidates_are_asked_for_in_best_match_order() -> None:
    sent: list[str] = []

    def get(url: str) -> bytes:
        sent.append(url)
        return b'{"esearchresult": {"idlist": []}}'

    assert pubmed.search(E07, get=get) == []
    query = parse_qs(urlsplit(sent[0]).query)
    assert query["retmax"] == [str(pubmed.MAX_CANDIDATES)] and 30 <= pubmed.MAX_CANDIDATES <= 40
    assert query["sort"] == ["relevance"]


def test_concepts_leftover_keeps_the_words_outside_recognised_phrases() -> None:
    assert concepts.leftover("people with heart failure who have a normal heart rhythm") == ["people", "with", "who",
                                                                                              "have"]
    assert concepts.leftover("a mechanical heart valve") == ["mechanical", "heart", "valve"]


def test_a_recognised_phrase_whose_group_lacks_a_word_is_sent_whole_too() -> None:
    assert concepts.uncarried("a recurrent stroke") == ["recurrent stroke"]
    assert concepts.uncarried("normal heart rhythm") == ["normal heart rhythm"]
    assert concepts.uncarried("heart failure") == []
    (optional,) = _optional(pubmed.search_term("Does aspirin prevent a recurrent stroke?"))
    assert '"recurrent stroke"[tiab]' in optional and " recurrent " not in f" {optional} "


# --- the reranker: chosen above a floor, up to five (point 1) ---------------------------------------------------------

from mao.public_search import rerank, respond  # noqa: E402
from mao.public_search.pubmed import Study  # noqa: E402


def _study(pmid: str, title: str, conclusion: str = "It helped.") -> Study:
    return Study(pmid, title, "J", "2020", ("Randomized Controlled Trial",), (("CONCLUSIONS", conclusion),), ())


def test_the_text_scored_is_the_title_with_the_conclusion_or_else_the_abstract() -> None:
    """The first reading. Owner ruling, 2026-12-23: a discussed study's second reading may score its abstract, for
    ranking only (test_discussed_studies.py)."""
    assert rerank.text_of(_study("1", "A trial.", "It worked.")) == "A trial. It worked."
    bare = Study("2", "B trial.", "J", "2020", ("Meta-Analysis",), (), (("", "Background."), ("", "Results.")))
    assert rerank.text_of(bare) == "B trial. Background. Results."


def test_only_candidates_above_the_floor_are_shown_best_first_and_at_most_five(monkeypatch) -> None:
    scores = {"a": 0.5, "b": 9.0, "c": -3.0, "d": 4.0, "e": 7.0, "f": 6.0, "g": 5.0, "h": 8.0}
    monkeypatch.setattr(rerank, "_score", lambda question, texts: [scores[t.split()[0]] for t in texts])
    studies = [_study(str(i), f"{k} study.") for i, k in enumerate(scores)]
    # Dev-benchmark ruling 2: two floors; with both at one value the rule is the single floor this test was written for.
    monkeypatch.setattr(rerank, "LOW_FLOOR", 4.5)
    monkeypatch.setattr(rerank, "HIGH_FLOOR", 4.5)
    shown = rerank.chosen("q", studies)
    assert [s.title[0] for s in shown] == ["b", "h", "e", "f", "g"]
    monkeypatch.setattr(rerank, "LOW_FLOOR", 10.0)
    assert rerank.chosen("q", studies) == []
    assert rerank.chosen("q", []) == []


def test_the_question_is_scored_whole_against_each_candidate(monkeypatch) -> None:
    seen = []
    monkeypatch.setattr(rerank, "_score", lambda question, texts: seen.append((question, list(texts))) or [1.0] * len(texts))
    rerank.chosen("Is dabigatran safer than warfarin for a mechanical valve?", [_study("1", "T.", "C.")])
    assert seen == [("Is dabigatran safer than warfarin for a mechanical valve?", ["T. C."])]


def test_the_scorer_is_the_registered_pinned_model() -> None:
    from mao.rag import reranker_registry

    spec = reranker_registry.get_spec(rerank.SPEC_ID)
    assert spec.pin.revision and len(spec.pin.weights_sha256) == 64


def _answer_with(monkeypatch, studies, score):
    monkeypatch.setattr(respond, "_search_pubmed", lambda q: studies)
    monkeypatch.setattr(respond, "_library_section", lambda q: ([], "empty"))
    monkeypatch.setattr(rerank, "_score", score)
    monkeypatch.setattr(rerank, "LOW_FLOOR", 0.0)
    monkeypatch.setattr(rerank, "HIGH_FLOOR", 0.0)
    return respond.answer("Is dabigatran better than warfarin in atrial fibrillation?")


def test_the_medicine_rule_applies_before_ranking_and_ranking_decides_the_order(monkeypatch) -> None:
    # (owner rulings, eighth run, point 2: each study names the atrial fibrillation the question names)
    studies = [_study("1", "Dabigatran versus warfarin in atrial fibrillation, low."), _study("2", "Apixaban in AF."),
               _study("3", "Dabigatran versus warfarin in atrial fibrillation, high.")]
    ranked = []
    result = _answer_with(monkeypatch, studies,
                          lambda q, texts: ranked.append(list(texts)) or [1.0 if "low" in t else 2.0 for t in texts])
    assert all("Apixaban" not in t for t in ranked[0])
    assert [s["pmid"] for s in result["metadata"]["evidence_search"]["studies"]] == ["3", "1"]


def test_nothing_above_the_floor_shows_nothing(monkeypatch) -> None:
    result = _answer_with(monkeypatch, [_study("1", "Dabigatran versus warfarin in atrial fibrillation.")],
                          lambda q, texts: [-1.0] * len(texts))
    assert result["metadata"]["evidence_search"]["studies"] == []
    assert result["metadata"]["evidence_search"]["pubmed"] == "empty"


def test_a_reranker_that_cannot_load_fails_closed(monkeypatch) -> None:
    def broken(question, texts):
        raise rerank.RerankUnavailable("no model")

    result = _answer_with(monkeypatch, [_study("1", "Dabigatran versus warfarin in atrial fibrillation.")], broken)
    assert result["metadata"]["evidence_search"]["studies"] == []
    assert result["metadata"]["evidence_search"]["pubmed"] == "unavailable"


def test_all_forty_ids_are_fetched_as_candidates() -> None:
    ids = [str(10_000 + i) for i in range(45)]
    sent: list[str] = []

    def get(url: str) -> bytes:
        sent.append(url)
        if "esearch" in url:
            return json.dumps({"esearchresult": {"idlist": ids}}).encode()
        return b"<PubmedArticleSet></PubmedArticleSet>"

    pubmed.search(E07, get=get)
    fetched = parse_qs(urlsplit(sent[-1]).query)["id"][0].split(",")  # (after the discussed search)
    assert fetched == ids[:pubmed.MAX_CANDIDATES]


def test_the_text_ranked_is_the_text_shown_with_doses_hidden(monkeypatch) -> None:
    ranked = []
    study = _study("1", "Dabigatran versus warfarin in atrial fibrillation.", "Dabigatran 150 mg twice daily reduced stroke.")
    _answer_with(monkeypatch, [study], lambda q, texts: ranked.extend(texts) or [1.0] * len(texts))
    assert "150 mg" not in ranked[0] and "[dose hidden on this demo]" in ranked[0]
