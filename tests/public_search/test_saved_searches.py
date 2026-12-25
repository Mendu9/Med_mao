"""P11 M-5: the saved example searches, stored from the final code and shown at once on the public Space.

They are shown with no network call, so they still work when PubMed and Qdrant are down. Each is labelled
"Saved search" with its date. What is stored is exactly what the search code produced; these tests check that the
stored text is the one layout `display.compose` gives for the stored records (with doses hidden, ruling A14 layer 2),
that the automatic dose check finds no dose amount in it, that nothing withheld is in it, and that it holds no e-mail
address.
"""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

import pytest

from mao.public_search import display, saved
from mao.public_search.library import Passage
from mao.public_search.pubmed import Study
from mao.rag import withheld
from tests.public_search.no_dose import amounts

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "mao" / "data" / "saved_searches.json"
QUESTIONS = ROOT / "scripts" / "p11_saved_questions.json"
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


@pytest.fixture(scope="module")
def store() -> dict:
    return json.loads(STORE.read_text(encoding="utf-8"))


def _study(record: dict) -> Study:
    return Study(pmid=record["pmid"], title=record["title"], journal=record["journal"], year=record["year"],
                 shown_types=tuple(record["types"]),
                 conclusions=tuple((c["label"], c["text"]) for c in record["conclusions"]),
                 abstract=tuple((a["label"], a["text"]) for a in record["abstract"]))


def test_eight_to_ten_searches_of_the_committed_questions_with_their_date(store) -> None:
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))["questions"]
    assert 8 <= len(store["searches"]) <= 10
    assert [s["question"] for s in store["searches"]] == questions
    date.fromisoformat(store["stored"])
    assert re.fullmatch(r"[0-9a-f]{40}", store["code"])


#: What these texts said of an abstract without a conclusion before search 1.2; the stored runs are not changed.
_SAID_BEFORE = "in the app it is also below the answer, collapsed."


def _as_then(shown: str) -> str:
    return shown.replace("in the app it is also shown below the answer.", _SAID_BEFORE)


def test_each_stored_text_is_the_layout_compose_gives_for_its_stored_records(store) -> None:
    for entry in store["searches"]:
        search = entry["evidence_search"]
        studies = [_study(r) for r in search["studies"]]
        passages = [Passage(**p) for p in search["passages"]]
        assert search["doses_hidden"] is True
        assert entry["response"] == _as_then(display.compose(studies, search["pubmed"], passages, search["library"],
                                                             doses_hidden=True, treatment_first=True))
        assert search["pubmed"] == display.SHOWN and search["library"] in (display.SHOWN, display.EMPTY)


def test_nothing_withheld_is_stored(store) -> None:
    text = STORE.read_text(encoding="utf-8")
    for entry in store["searches"]:
        for record in entry["evidence_search"]["studies"]:
            assert withheld.reason_for(record["pmid"]) is None
        for passage in entry["evidence_search"]["passages"]:
            for article in re.findall(r"PMC\d+", passage["source_line"]):
                assert withheld.reason_for(article) is None
    listed = withheld._by_any_id().keys()
    assert {"PMC9022811", "35446890"} <= set(listed)
    for identifier in listed:
        assert identifier not in text


def test_the_automatic_dose_check_finds_no_dose_amount_in_the_store(store) -> None:
    for entry in store["searches"]:
        search = entry["evidence_search"]
        assert amounts(entry["response"]) == [], entry["question"]
        for record in search["studies"]:
            for text in [record["title"], *(c["text"] for c in record["conclusions"]),
                         *(a["text"] for a in record["abstract"])]:
                assert amounts(text) == [], entry["question"]
        for passage in search["passages"]:
            assert amounts(passage["text"]) == [] and amounts(passage["source_line"]) == [], entry["question"]


def test_no_email_address_is_stored() -> None:
    assert _EMAIL.findall(STORE.read_text(encoding="utf-8")) == []


def test_the_loader_gives_the_label_with_the_date(store) -> None:
    loaded = saved.load()
    assert loaded is not None and loaded.stored == store["stored"]
    assert saved.heading(loaded, loaded.searches[0]) == f"Saved search ({store['stored']}): {store['searches'][0]['question']}"


@pytest.mark.parametrize("content", [None, "{not json", '{"stored": "2026-12-14"}', '{"stored": "x", "searches": []}'])
def test_a_missing_or_broken_store_shows_nothing(tmp_path, content) -> None:
    path = tmp_path / "saved.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    assert saved.load(path) is None
