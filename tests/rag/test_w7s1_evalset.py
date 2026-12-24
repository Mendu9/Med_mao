"""W7-S1 (S1E): the evaluation set's mechanical checks, deterministic split and frozen digest."""
from __future__ import annotations

import json

import pytest

from scripts import w7s1_evalset as E

PASSAGES = {
    "c1": {"doc_id": "D1", "text": "Metformin activates AMPK in hepatocytes."},
    "c2": {"doc_id": "D2", "text": "AMPK activation is associated with lower tau phosphorylation."},
    "c3": {"doc_id": "D2", "text": "A definition of AMPK."},
}
TITLES = {"D1": E.content_tokens("An unrelated title about kidney stones")}


def _question(**changes):
    q = {"question_id": "DPD-X-01", "category": "C-DPD", "question": "Which kinase links metformin to tau?",
         "hops": [{"hop": 1, "gold": [{"chunk_id": "c1", "doc_id": "D1", "quote": "Metformin activates AMPK"}]},
                  {"hop": 2, "gold": [{"chunk_id": "c2", "doc_id": "D2", "quote": "lower tau phosphorylation"},
                                      {"chunk_id": "c3", "doc_id": "D2", "quote": "A definition of AMPK."}]}]}
    return {**q, **changes}


def test_a_well_formed_two_document_chain_passes() -> None:
    assert E.check_question(_question(), PASSAGES, TITLES) == []


def test_a_quote_that_is_not_verbatim_is_refused() -> None:
    q = _question()
    q["hops"][0]["gold"][0]["quote"] = "Metformin strongly activates AMPK"
    assert any("exact substring" in p for p in E.check_question(q, PASSAGES, TITLES))


def test_one_document_answering_every_hop_is_refused() -> None:
    q = _question()
    q["hops"][0]["gold"].append({"chunk_id": "c2", "doc_id": "D2", "quote": "AMPK activation"})
    assert any("single document" in p for p in E.check_question(q, PASSAGES, TITLES))


def test_a_copied_title_is_refused() -> None:
    q = _question(question="An unrelated title about kidney stones")
    assert any("Jaccard" in p for p in E.check_question(q, PASSAGES, TITLES))


def test_the_split_is_a_fixed_function_of_the_id() -> None:
    ids = [f"MH-X-{i:02d}" for i in range(40)]
    assert [E.split_of(i) for i in ids] == [E.split_of(i) for i in ids]
    assert {E.split_of(i) for i in ids} == {"tuning", "held_out"}


@pytest.fixture
def drafts(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "EVALSET_DIR", tmp_path)
    monkeypatch.setattr(E, "DRAFTS", tmp_path / "drafts")
    monkeypatch.setattr(E, "load_passages", lambda: PASSAGES)
    monkeypatch.setattr(E, "load_titles", lambda: {"D1": "An unrelated title about kidney stones"})
    manifest = tmp_path / "manifests" / "candidates"
    manifest.mkdir(parents=True)
    (manifest / "w7s1.inputs.manifest.json").write_text(json.dumps({"exports": {"passages": {"sha256": "p" * 64}}}))
    monkeypatch.setattr(E, "_REPO_ROOT", tmp_path)
    (tmp_path / "drafts").mkdir()
    return tmp_path


def _write(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


@pytest.mark.parametrize("drop", [["c3"], [{"hop": 2, "chunk_id": "c3"}]])
def test_freeze_keeps_accepted_questions_applies_drops_and_hashes_its_content(drafts, drop) -> None:
    _write(drafts / "drafts" / "author_X.jsonl", [_question(), _question(question_id="DPD-X-02")])
    _write(drafts / "drafts" / "verifier_X.jsonl", [
        {"question_id": "DPD-X-01", "verdict": "accept", "drop_gold": drop},
        {"question_id": "DPD-X-02", "verdict": "reject", "reasons": "no bridge"}])
    summary = E.freeze()
    assert summary["accepted"] == 1 and summary["rejected"] == 1
    frozen = E.load_frozen(drafts / "evalset.json")
    assert [g["chunk_id"] for g in frozen["questions"][0]["hops"][1]["gold"]] == ["c2"]
    assert frozen["questions"][0]["split"] == E.split_of("DPD-X-01")


def test_a_tampered_frozen_set_is_refused(drafts) -> None:
    _write(drafts / "drafts" / "author_X.jsonl", [_question()])
    _write(drafts / "drafts" / "verifier_X.jsonl", [{"question_id": "DPD-X-01", "verdict": "accept"}])
    E.freeze()
    data = json.loads((drafts / "evalset.json").read_text(encoding="utf-8"))
    data["questions"][0]["answer"] = "edited after freezing"
    (drafts / "evalset.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SystemExit):
        E.load_frozen(drafts / "evalset.json")
