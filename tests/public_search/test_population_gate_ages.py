"""Clause 5 and age (senior reviewer's ruling, 2026-12-24): a study of adults only is not shown for a question about
children, nor the reverse, when the shown text gives no age.

Found on run 9:E28: a trial "in adults with partial seizures" was shown for "children with epilepsy"; only its methods
and its MeSH headings gave the age. The shown text is read first, then the whole abstract, then the headings. "Adult"
alone never counts against older people.
"""
from __future__ import annotations

import pytest

from mao.public_search import populations, pubmed, respond

CHILDREN = "Which has fewer side effects in children with epilepsy, levetiracetam or lamotrigine?"
OLDER = "Does edoxaban cause less bleeding than warfarin in elderly people with atrial fibrillation?"
ADULTS = "Does cognitive behavioural therapy help adults with insomnia?"
TEENS = "Does topiramate prevent migraine in teenagers?"


def _study(methods: str = "A randomised trial.", ages: tuple[str, ...] = (), title: str = "A trial.",
           conclusion: str = "It helped.") -> pubmed.Study:
    return pubmed.Study(pmid="1", title=title, journal="", year="2020", shown_types=("Randomized Controlled Trial",),
                        conclusions=(("CONCLUSIONS", conclusion),),
                        abstract=(("METHODS", methods), ("CONCLUSIONS", conclusion)), ages=ages)


def _admits(question: str, study: pubmed.Study) -> bool:
    return populations.age_admits(populations.asked(question), study)


@pytest.mark.parametrize("question, methods, ages, shown", [
    # the whole abstract
    (CHILDREN, "This study in adults with partial seizures was double-blind.", (), False),
    (CHILDREN, "Children and adults with partial seizures took part.", (), True),
    (OLDER, "Children with atrial fibrillation took part.", (), False),
    (ADULTS, "Adolescents with insomnia took part.", (), False),
    (OLDER, "Adults with atrial fibrillation took part.", (), True),
    # it is read before the headings
    (CHILDREN, "Children with epilepsy took part.", ("Adult",), True),
    # the headings
    (CHILDREN, "A trial.", ("Adult", "Middle Aged"), False),
    (CHILDREN, "A trial.", ("Young Adult",), False),
    (CHILDREN, "A trial.", ("Adolescent", "Adult"), True),
    (CHILDREN, "A trial.", ("Child", "Adult"), True),
    (OLDER, "A trial.", ("Child", "Adolescent"), False),
    (OLDER, "A trial.", ("Adult",), True),
    (OLDER, "A trial.", ("Middle Aged",), True),
    (ADULTS, "A trial.", ("Infant, Newborn",), False),
    (TEENS, "A trial.", ("Young Adult",), True),
    (TEENS, "A trial.", ("Aged",), False),
    # an abstract that says adults outranks a heading; one that says children may mean the babies of the women studied
    (CHILDREN, "Adults with migraine took part.", ("Adolescent", "Adult"), False),
    (ADULTS, "The birth weight of their children was recorded.", ("Adult",), True),
    # a liver score is not a child
    (ADULTS, "Patients with cirrhosis of Child-Pugh class A took part.", (), True),
    (ADULTS, "Cirrhosis, Child-Turcotte-Pugh B.", (), True),
    # nothing known, or no age asked
    (CHILDREN, "A trial.", (), True),
    ("Which has fewer side effects in epilepsy, levetiracetam or lamotrigine?", "In adults.", ("Adult",), True),
    ("Does melatonin help sleep in children or adults?", "In adults.", ("Adult",), True),
])
def test_only_a_study_of_the_other_side_is_dropped(question, methods, ages, shown) -> None:
    assert _admits(question, _study(methods, ages)) is shown


def test_an_age_in_the_shown_text_is_left_to_the_gate_that_reads_it() -> None:
    assert _admits(CHILDREN, _study("In adults.", ("Adult",), conclusion="Children tolerated both."))


@pytest.mark.parametrize("question, admitted", [(ADULTS, True), (OLDER, True), (CHILDREN, True)])
def test_a_liver_score_in_the_shown_text_is_not_a_child(question, admitted) -> None:
    topic = {ADULTS: "insomnia", OLDER: "atrial fibrillation", CHILDREN: "epilepsy"}[question]
    text = f"In {topic}, edoxaban, warfarin, levetiracetam and lamotrigine were safe in Child-Pugh class A."
    assert populations.admits(populations.asked(question), text, [], []) is admitted


def test_a_liver_score_does_not_meet_a_question_about_children() -> None:
    asked = populations.asked(CHILDREN)
    assert not populations.admits(asked, "Epilepsy in older people of Child-Pugh class A.", [], [])


def test_the_age_headings_are_read_from_the_record() -> None:
    body = b"""<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>7</PMID><Article><ArticleTitle>T</ArticleTitle>
    <PublicationTypeList><PublicationType>Randomized Controlled Trial</PublicationType></PublicationTypeList></Article>
    <MeshHeadingList><MeshHeading><DescriptorName>Humans</DescriptorName></MeshHeading><MeshHeading><DescriptorName
    >Aged, 80 and over</DescriptorName></MeshHeading><MeshHeading><DescriptorName>Child</DescriptorName></MeshHeading>
    </MeshHeadingList></MedlineCitation></PubmedArticle></PubmedArticleSet>"""
    (study,) = pubmed.parse_records(body)
    assert set(study.ages) == {"Aged, 80 and over", "Child"}


def test_the_route_applies_it_to_both_searches() -> None:
    kept, dropped = _study(ages=("Child",)), _study(ages=("Adult",))
    title = "Levetiracetam and lamotrigine in epilepsy."
    kept, dropped = (pubmed.Study(**{**vars(s), "title": title}) for s in (kept, dropped))
    assert [s.ages for s in respond._admitted([kept, dropped], (), populations.asked(CHILDREN))] == [("Child",)]
