"""Search 1.3: a study titled as one of another stage than the question asks about is not shown.

Two causes, each found in several questions by the blind readers: prevention before a first event for a question about
people who have had one (and the reverse), and an early stage for a question about a severe one (and the reverse). Only the
study's title decides; a title that names both, or neither, is no conflict.
"""
import pytest

from mao.public_search import populations, respond
from mao.public_search.pubmed import Study


def _study(title: str) -> Study:
    said = (("CONCLUSIONS", "It helped."),)
    return Study("1", title, "J", "2024", ("Randomized Controlled Trial",), said, said)


@pytest.mark.parametrize("question,title", (
    ("Does aspirin prevent a second stroke?", "Aspirin for primary prevention of stroke: a meta-analysis"),
    ("do statins help people who have had a heart attack", "Statins for the primary prevention of cardiovascular disease"),
    ("does exercise after a TIA lower the risk", "Exercise for primary prevention of stroke in adults without cardiovascular disease"),
    ("Do statins prevent a first heart attack?", "Statins for secondary prevention after myocardial infarction"),
    ("aspirin for healthy people who never had a stroke", "Aspirin for the prevention of recurrent stroke"),
    ("Does donepezil still help once Alzheimer's has reached the severe stage?", "Donepezil in early-stage Alzheimer disease: a trial"),
    ("exercise in advanced Parkinson's disease", "Exercise in early Parkinson's disease"),
    ("does exercise help in early Parkinson's disease", "Rehabilitation in advanced Parkinson's disease"),
))
def test_a_title_of_the_other_stage_is_not_shown(question, title):
    assert not populations.stage_admits(populations.stage_asked(question), title)


@pytest.mark.parametrize("question,title", (
    ("Does aspirin prevent a second stroke?", "Aspirin for primary and secondary prevention of stroke"),
    ("Does aspirin prevent a second stroke?", "Aspirin and the risk of recurrent stroke"),
    ("Does aspirin prevent stroke?", "Aspirin for primary prevention of stroke"),
    ("Does aspirin prevent stroke?", "Aspirin for secondary prevention of stroke"),
    ("Do statins prevent a first heart attack?", "Statins and cardiovascular events in adults"),
    ("What are the chances of recovery after a stroke?", "Recovery after first-ever stroke"),
    ("Does donepezil help in severe Alzheimer's disease?", "Donepezil in early and severe Alzheimer disease"),
    ("Does donepezil help in Alzheimer's disease?", "Donepezil in early Alzheimer disease"),
    ("Is early treatment better in severe stroke?", "Early treatment of severe stroke"),
))
def test_a_title_of_both_or_no_stage_may_be_shown(question, title):
    assert populations.stage_admits(populations.stage_asked(question), title)


def test_the_route_asks_the_rule():
    studies = [_study("Aspirin for primary prevention of stroke"), _study("Aspirin after stroke")]
    stage = populations.stage_asked("Does aspirin prevent a second stroke?")
    assert [s.title for s in respond._admitted(studies, (), (), (), stage)] == ["Aspirin after stroke"]


@pytest.mark.parametrize("question", [
    "Do statins lower the risk of having a heart attack?", "Does aspirin lower the chance of having a stroke?",
    "Does aspirin stop people having a stroke?", "What keeps me from having a heart attack?"])
def test_the_risk_of_having_one_is_not_having_had_one(question) -> None:
    """Release 1.3 review, finding 2: every title with "primary prevention" was dropped."""
    from mao.public_search import populations

    assert "after" not in populations.stage_asked(question)
    assert populations.stage_admits(populations.stage_asked(question), "Statins for the primary prevention of cardiovascular disease.")


@pytest.mark.parametrize("question", ["What helps after having a heart attack?", "I had a heart attack. Do statins help?",
                                      "Does aspirin help after a stroke?", "Can people having had a stroke drive?"])
def test_having_had_one_is_still_after(question) -> None:
    from mao.public_search import populations

    assert "after" in populations.stage_asked(question)


def test_both_wordings_show_the_same_study(monkeypatch) -> None:
    from mao.public_search import pubmed, rerank, respond

    def study(n: int, title: str) -> pubmed.Study:
        c = (("CONCLUSIONS", "Statins reduced heart attack."),)
        return pubmed.Study(str(n), title, "J", "2013", ("Systematic Review",), c, c)

    found = [study(1, "Statins for the primary prevention of cardiovascular disease."), study(2, "Statins after myocardial infarction.")]
    monkeypatch.setattr(respond, "_search_pubmed", lambda q: pubmed.Candidates(found, complete=True))
    monkeypatch.setattr(respond, "_library_section", lambda q: ([], "empty"))
    monkeypatch.setattr(rerank, "_score", lambda q, texts: [20.0] * len(texts))
    shown = [[s["title"] for s in respond.answer(q)["metadata"]["evidence_search"]["studies"]] for q in
             ("Do statins lower the risk of having a heart attack?", "Do statins lower the risk of a heart attack?")]
    assert shown[0] == shown[1] and found[0].title in shown[0]
