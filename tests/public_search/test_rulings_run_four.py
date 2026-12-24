"""Owner rulings on the fourth run (2026-12-16), points 2 and 3, on the third- and fourth-run records.

2. A study concerns a medicine only when the medicine (or its class) is in its title, or is a major MeSH topic or a
   substance of the record; a library passage must name it itself. A mention elsewhere does not count.
3. Every medicine named must be concerned, for "or", "versus", "than" and "plus" alike.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from mao.public_search import medicines, pubmed

REPORTS = Path(__file__).resolve().parents[2] / "reports"


def _records(run: str, question: str) -> dict[str, pubmed.Study]:
    body = (REPORTS / run / "raw" / f"{question}_efetch.xml").read_bytes()
    return {s.pmid: s for s in pubmed.parse_records(body)}


E02 = "Do statins lower the risk of having a second stroke?"


@pytest.mark.parametrize(("pmid", "kept"), [
    ("38587241", False),  # beta-blockers after myocardial infarction
    ("38157499", False),  # dual antiplatelet treatment after ischaemic stroke
    ("35508320", False),  # PCSK9 inhibitors and ezetimibe (statins only as background therapy)
    ("39681285", True),   # statin adverse reactions: a statin study
])
def test_fourth_run_e02_only_statin_studies_stay(pmid, kept) -> None:
    study = _records("p11_release4", "E02")[pmid]
    assert medicines.concerns_study(study, medicines.named(E02)) is kept


def test_e02_pitavastatin_title_stays() -> None:
    """29735587 (not a showable publication type, so not parsed): its title alone concerns statins."""
    study = pubmed.Study(pmid="29735587", journal="", year="2018", shown_types=("Review",), conclusions=(),
                         abstract=(), title="High-Dose Versus Low-Dose Pitavastatin in Japanese Patients With Stable "
                                         "Coronary Artery Disease (REAL-CAD)")
    assert medicines.concerns_study(study, medicines.named(E02))


def test_a_parsed_record_carries_its_major_topics_and_substances() -> None:
    study = _records("p11_release4", "E02")["35508320"]
    assert "Hydroxymethylglutaryl-CoA Reductase Inhibitors" in study.topics
    assert "Ezetimibe" in study.topics


E03 = "Is clopidogrel better than aspirin for preventing another ischaemic stroke?"


@pytest.mark.parametrize(("pmid", "kept"), [
    ("32668111", False),  # ticagrelor and aspirin (THALES): no clopidogrel
    ("25468508", True),   # clopidogrel versus aspirin after breakthrough strokes
])
def test_fourth_run_e03_needs_both_medicines(pmid, kept) -> None:
    study = _records("p11_release4", "E03")[pmid]
    assert medicines.concerns_study(study, medicines.named(E03)) is kept


K05 = "Does ticagrelor plus aspirin reduce recurrent stroke after a minor stroke or TIA?"


@pytest.mark.parametrize("pmid", ["38752755", "25023152", "33682440", "2949396"])
def test_third_run_k05_studies_without_ticagrelor_drop(pmid) -> None:
    records = _records("p11_release3", "K05")
    if pmid not in records:
        pytest.skip("not a showable record")
    assert not medicines.concerns_study(records[pmid], medicines.named(K05))


@pytest.mark.parametrize("question", [
    "aspirin or clopidogrel after a stroke?",
    "apixaban versus warfarin for bleeding",
    "Is clopidogrel better than aspirin?",
    "ticagrelor plus aspirin after a TIA",
])
def test_every_medicine_named_must_be_concerned(question) -> None:
    named = medicines.named(question)
    assert len(named) == 2
    only_one = pubmed.Study(pmid="1", title=f"{named[0].name.title()} after stroke", journal="", year="2020",
                            shown_types=("Review",), conclusions=(), abstract=())
    both = pubmed.Study(pmid="2", title=f"{named[0].name} and {named[1].name} after stroke", journal="",
                        year="2020", shown_types=("Review",), conclusions=(), abstract=())
    assert not medicines.concerns_study(only_one, named)
    assert medicines.concerns_study(both, named)


def test_a_mention_in_the_abstract_alone_does_not_count() -> None:
    named = medicines.named("Do statins prevent stroke?")
    study = pubmed.Study(pmid="3", title="Exercise after stroke", journal="", year="2020", shown_types=("Review",),
                         conclusions=(("CONCLUSIONS", "Benefits were seen on top of statins."),),
                         abstract=(("", "Benefits were seen on top of statins."),))
    assert not medicines.concerns_study(study, named)


def test_a_title_naming_no_medicine_no_longer_falls_back_to_the_major_topics() -> None:
    """Fifth-run ruling 3: the MeSH clause is dropped; only the title counts."""
    named = medicines.named("Do statins prevent stroke?")
    study = pubmed.Study(pmid="4", title="Intensive lipid lowering after stroke", journal="", year="2020",
                         shown_types=("Review",), conclusions=(), abstract=(),
                         topics=("Stroke", "Hydroxymethylglutaryl-CoA Reductase Inhibitors"))
    assert not medicines.concerns_study(study, named)


def test_a_passage_must_name_the_medicine_itself() -> None:
    named = medicines.named("Does ticagrelor help after a TIA?")
    assert medicines.concerns_passage("Ticagrelor with aspirin reduced stroke.", named)
    assert not medicines.concerns_passage("Dual antiplatelet therapy reduced stroke.", named)


def test_third_run_k03_a_fibrinolysis_title_names_its_own_medicine() -> None:
    """24716681 (tenecteplase in pulmonary embolism): "Fibrinolysis" in the title names a treatment, so the record's
    topics (tissue plasminogen activator) do not make it concern alteplase."""
    question = "Is tenecteplase as effective as alteplase for acute ischaemic stroke?"
    study = _records("p11_release3", "K03")["24716681"]
    assert not medicines.concerns_study(study, medicines.named(question))
    assert medicines.concerns_study(_records("p11_release3", "K03")["29694815"], medicines.named(question))


def test_the_check_reads_ace2_as_a_name_as_the_masking_does() -> None:
    """Fifth run, E01 (PMID 32984892): "Angiotensin-converting enzyme 2 (ACE2) levels ... dabigatran" names a protein;
    the masking keeps "ACE2" as a named marker, and the check now reads it the same way. A dose glued to letters
    is still found."""
    from tests.public_search.no_dose import amounts

    marker = "\\[dose hidden on this demo\\]"
    assert amounts(f"Angiotensin-converting enzyme {marker} \\(ACE2\\) levels with dabigatran or warfarin.") == []
    assert amounts("ACE2 levels in warfarin users") == []
    # owner rulings, fifth run, point 6: a name of two or more letters glued to digits ("ACE5") is now read as a name;
    # one letter, or a medicine's shorthand, glued to digits is still a dose
    assert amounts("warfarin W5 levels") != []
    assert amounts("warfarin ASA81 levels") != []
    assert amounts("warfarin 5 mg daily") != []
