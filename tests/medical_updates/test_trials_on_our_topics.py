"""Release 1.3.1: the registry adds "Parkinson Disease 4" to cancer trials with the keyword "PD-1"; such a trial is not listed.
A trial whose title or own condition is an illness of the brain, the heart or the blood vessels is."""
from __future__ import annotations

import json

import pytest

from mao import medical_updates as updates
from tests.medical_updates.test_feeds import FEEDS, Web, web  # noqa: F401 - web is a fixture


def _trial(number: int, title: str, *conditions: str) -> dict:
    return {"protocolSection": {"identificationModule": {"nctId": f"NCT{number:08}", "briefTitle": title},
                                "conditionsModule": {"conditions": list(conditions)},
                                "statusModule": {"overallStatus": "RECRUITING", "lastUpdatePostDateStruct": {"date": "2026-12-20"}},
                                "contactsLocationsModule": {"locations": [{"country": "Argentina"}]}}}


def _shown(web: Web, *trials: dict) -> set[str]:  # noqa: F811
    web.answers[FEEDS["trials"].url] = json.dumps({"studies": list(trials)}).encode()
    updates.refresh(FEEDS["trials"])
    return {item.id for item in updates.items()}


@pytest.mark.parametrize(("title", "condition"), [  # as the registry has them, 2026-12-27
    ("A Study of Sacituzumab Tirumotecan (MK-2870) as a Single Agent and in Combination With Pembrolizumab", "Breast Neoplasms"),
    ("A Clinical Study of Sacituzumab Tirumotecan (Sac-TMT, MK-2870) in People With Breast Cancer", "Triple Negative Breast Neoplasms"),
    ("Lutathera in Therapy of Inoperable Paraganglioma", "Neuroendocrine Tumors"),
    ("Intraocular Pressure Measured by a Sensing Contact Lens", "Ocular Hypertension"),
    ("PET Imaging in the Baltimore Longitudinal Study of Aging (BLSA)", "Aging")])
def test_a_trial_on_another_illness_is_not_listed(web: Web, title: str, condition: str) -> None:  # noqa: F811
    ours = _trial(2, "Exercise in Parkinson's Disease", "Parkinson Disease")
    assert _shown(web, _trial(1, title, condition), ours) == {"NCT00000002"}


@pytest.mark.parametrize(("title", "condition"), [
    ("A Study Comparing Kesimpta Versus Ocrevus", "Multiple Sclerosis"), ("Statins after STEMI", "Myocardial Infarction"),
    ("AMT-130", "Huntington's Disease"), ("Zorevunersen in Adults", "Dravet Syndrome (DS)"), ("Stenting", "Carotid Stenosis"),
    ("NIO752", "Progressive Supranuclear Palsy"), ("Pulsed Field Ablation System", "Paroxysmal AF"), ("Blood Flow", "HFpEF"),
    ("Apixaban in Lung Cancer Patients", "Venous Thromboembolism"), ("Nicardipine in ICH", "Intracerebral Haemorrhage"),
    ("Tumor Related Epilepsy", "Cancer"), ("Acupuncture", "Angina, Stable"), ("DASH Diet", "Preeclampsia (PE)")])
def test_a_trial_on_our_topics_stays(web: Web, title: str, condition: str) -> None:  # noqa: F811
    assert _shown(web, _trial(1, title, condition)) == {"NCT00000001"}


def test_an_older_file_is_read_whole_and_its_other_trials_are_not_shown(web: Web) -> None:  # noqa: F811
    row = {"id": "NCT00000001", "title": "MK-2870 in Breast Cancer", "url": "https://clinicaltrials.gov/study/NCT00000001",
           "source": "ClinicalTrials.gov", "kind": "Changed trial", "changed": "2026-12-20T00:00:00Z", "topics": ["Cancer"],
           "first_seen": "2026-12-20", "last_seen": "2026-12-21"}
    ours = row | {"id": "NCT00000002", "url": "https://clinicaltrials.gov/study/NCT00000002", "topics": ["Brain and nerves"]}
    web.answers[updates.HISTORY.url] = json.dumps({"format": 1, "entries": [row, ours]}).encode()
    updates.refresh(updates.HISTORY)
    assert len(updates.state(updates.HISTORY).items) == 2 and [item.id for item in updates.items()] == ["NCT00000002"]
