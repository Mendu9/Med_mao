"""L9E: the W9 set freezes only when fully verified; mechanical checks, disjointness and split are mechanical."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from mao.evallab.arenas import datasets as ds
from scripts import w9_evalset as w9

TEXT = "Donepezil inhibits acetylcholinesterase in the brain. Memory improved over twelve weeks."
PASSAGES = {
    "c2_a": {"chunk_id": "c2_a", "doc_id": "D1", "text": TEXT},
    "c2_b": {"chunk_id": "c2_b", "doc_id": "D2", "text": "Acetylcholinesterase activity rises in Alzheimer disease."},
}
TITLES = {"D1": "A trial of something unrelated", "D2": "Enzymes in neurodegeneration"}


def _q(qid: str, question: str, category: str = "C-AB", quote: str = "Donepezil inhibits acetylcholinesterase "
       "in the brain.") -> dict:
    return {"question_id": qid, "category": category, "question": question, "answer": "x",
            "hops": [{"hop": 1, "claim": "c", "gold": [{"chunk_id": "c2_a", "doc_id": "D1", "quote": quote}]}],
            "_source": "author_T.jsonl"}


def _v(qid: str, verdict: str = "accept", **extra: object) -> list[dict]:
    return [{"question_id": qid, "verdict": verdict, "reasons": "r", "_source": "verifier_T.jsonl", **extra}]


def test_accepted_questions_pass_and_split_by_id_parity() -> None:
    qs = {"AB-T-01": _q("AB-T-01", "Which enzyme does a cholinesterase drug block in dementia care?")}
    kept, rejected = w9.select(qs, {"AB-T-01": _v("AB-T-01")}, PASSAGES, TITLES, [])
    assert rejected == [] and kept[0]["split"] == w9.split_of("AB-T-01")
    expected = "tuning" if int(hashlib.sha256(b"AB-T-01").hexdigest(), 16) % 2 == 0 else "held_out"
    assert kept[0]["split"] == expected and "_source" not in kept[0]


def test_verifier_reject_and_bad_quote_are_rejected_with_reasons() -> None:
    qs = {"AB-T-01": _q("AB-T-01", "Which enzyme does a cholinesterase drug block in dementia care?"),
          "AB-T-02": _q("AB-T-02", "What happened to recall after three months of treatment exactly?",
                        quote="not in the passage")}
    verdicts = {"AB-T-01": _v("AB-T-01", "reject"), "AB-T-02": _v("AB-T-02")}
    kept, rejected = w9.select(qs, verdicts, PASSAGES, TITLES, [])
    assert kept == [] and [r["stage"] for r in rejected] == ["verifier", "mechanical"]


def test_trivial_quote_fix_is_applied_before_the_check() -> None:
    q = _q("AB-T-01", "Which enzyme does a cholinesterase drug block in dementia care?", quote="Donepezil inhibts")
    fix = {"chunk_id": "c2_a", "old": "Donepezil inhibts", "new": "Donepezil inhibits acetylcholinesterase in the brain."}
    kept, rejected = w9.select({"AB-T-01": q}, {"AB-T-01": _v("AB-T-01", quote_fixes=[fix])}, PASSAGES, TITLES, [])
    assert rejected == [] and kept[0]["hops"][0]["gold"][0]["quote"] == fix["new"]


def test_w7s1_overlap_and_near_duplicates_are_rejected() -> None:
    text = "Which enzyme does a cholinesterase drug block in dementia care?"
    qs = {"AB-T-01": _q("AB-T-01", text), "AB-T-02": _q("AB-T-02", text + " now")}
    verdicts = {k: _v(k) for k in qs}
    kept, rejected = w9.select(qs, verdicts, PASSAGES, TITLES, [])
    assert [k["question_id"] for k in kept] == ["AB-T-01"]  # the lexicographically later id is rejected
    assert "near-duplicate of AB-T-01" in rejected[0]["reason"][0]
    kept, rejected = w9.select(qs, verdicts, PASSAGES, TITLES, [text])
    assert kept == [] and all("W7-S1" in r["reason"][0] for r in rejected)


def test_relation_category_needs_two_documents() -> None:
    q = _q("DPD-T-01", "Through which enzyme could a cholinesterase drug matter in Alzheimer disease?", "C-DPD")
    q["hops"].append({"hop": 2, "claim": "c", "gold": [{"chunk_id": "c2_a", "doc_id": "D1",
                                                         "quote": "Memory improved over twelve weeks."}]})
    q["bridge_entity"] = "acetylcholinesterase"
    _, rejected = w9.select({"DPD-T-01": q}, {"DPD-T-01": _v("DPD-T-01")}, PASSAGES, TITLES, [])
    assert any("2 distinct documents" in p for p in rejected[0]["reason"])
    q["hops"][1]["gold"] = [{"chunk_id": "c2_b", "doc_id": "D2",
                             "quote": "Acetylcholinesterase activity rises in Alzheimer disease."}]
    kept, _ = w9.select({"DPD-T-01": q}, {"DPD-T-01": _v("DPD-T-01")}, PASSAGES, TITLES, [])
    assert [k["question_id"] for k in kept] == ["DPD-T-01"]


def _annot(tmp_path: Path, questions: list[dict], verdicts: list[dict]) -> Path:
    out = tmp_path / "out"
    out.mkdir(parents=True)
    (out / "author_T.jsonl").write_text("\n".join(json.dumps({k: v for k, v in q.items() if k != "_source"})
                                                  for q in questions) + "\n", encoding="utf-8")
    (out / "verifier_T.jsonl").write_text("".join(json.dumps(v) + "\n" for v in verdicts), encoding="utf-8")
    return tmp_path


def test_freeze_refuses_while_any_question_is_unverified(tmp_path: Path) -> None:
    annot = _annot(tmp_path, [_q("AB-T-01", "q one?"), _q("AB-T-02", "q two?")],
                   [{"question_id": "AB-T-01", "verdict": "accept"}])
    with pytest.raises(SystemExit, match="refusing to freeze: 1 questions"):
        w9.freeze(annot, tmp_path / "evalset")
    assert not (tmp_path / "evalset").exists()


def test_freeze_refuses_a_double_verdict(tmp_path: Path) -> None:
    annot = _annot(tmp_path, [_q("AB-T-01", "q one?")], [{"question_id": "AB-T-01", "verdict": "accept"},
                                                          {"question_id": "AB-T-01", "verdict": "reject"}])
    with pytest.raises(SystemExit, match="refusing to freeze"):
        w9.freeze(annot, tmp_path / "evalset")


def test_frozen_digest_is_the_one_the_lab_registry_re_derives(tmp_path: Path) -> None:
    body = {"schema": w9.SCHEMA, "frozen": True, "questions": [{"question_id": "AB-T-01", "category": "C-AB",
                                                                 "split": "tuning"}]}
    canonical = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    doc = {**body, "evalset_sha256": hashlib.sha256(canonical.encode()).hexdigest()}
    path = tmp_path / "evalset.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    assert w9.load_frozen(path)["evalset_sha256"] == ds._self_digest(dict(doc), "w9") == doc["evalset_sha256"]
    doc["questions"][0]["split"] = "held_out"
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(SystemExit):
        w9.load_frozen(path)


def test_a_category_below_trigger_needs_its_single_declared_round() -> None:
    full = dict(w9.TARGETS)
    assert w9.owed_rounds(full, {}) == []
    short = {**full, "C-GPT": 5}  # 5 < 0.8 * 10
    assert w9.owed_rounds(short, {}) == ["C-GPT"]
    assert w9.owed_rounds(short, {"replacement_round": {"category": "C-GPT"}}) == []  # run once: whatever survives
    assert w9.owed_rounds({**full, "C-SYN": 32}, {}) == []  # exactly 80 % is not below the trigger


def test_targets_are_the_declared_guideline_targets() -> None:
    guidelines = (w9._REPO_ROOT / "reports" / "w9" / "evalset" / "GUIDELINES.md").read_text(encoding="utf-8")
    for category, target in w9.TARGETS.items():
        assert f"| {category} |" in guidelines and f"| {target} |" in guidelines
    assert sum(w9.TARGETS.values()) == 240 and sum(w9.TARGETS[c] for c in w9.MULTIHOP) == w9.MULTIHOP_TARGET
