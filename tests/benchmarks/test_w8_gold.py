"""W8 / M8G: the gold sets are frozen, split as declared, cover the roles and carry no identifier."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from scripts import w8_gold as G

_REPO = Path(__file__).resolve().parents[2]
GOLD = _REPO / "reports" / "w8" / "gold"
ROLES = ("ROUTE", "EXTRACT", "EVIDENCE", "VERIFY")


def _items(role: str) -> list[dict]:
    return json.loads((GOLD / f"{role.lower()}.json").read_text(encoding="utf-8"))["items"]


@pytest.fixture(scope="module")
def digests() -> dict:
    return json.loads((GOLD / "DIGESTS.json").read_text(encoding="utf-8"))["sets"]


@pytest.mark.parametrize("role", ROLES)
def test_each_gold_set_matches_its_frozen_digest(role: str, digests: dict) -> None:
    sha = G.canonical_sha256(_items(role))
    assert sha == digests[role]["canonical_sha256"]
    assert digests[role]["dataset_identity"] == f"dataset:w8-{role.lower()}-gold@{G.VERSION}#{sha}"


@pytest.mark.parametrize("role", ROLES)
def test_splits_are_sha256_parity_and_disjoint(role: str) -> None:
    items = _items(role)
    assert G.validate(role, items) == []
    tuning = {i["item_id"] for i in items if i["split"] == "tuning"}
    held = {i["item_id"] for i in items if i["split"] == "held_out"}
    assert tuning and held and not tuning & held and len(tuning) + len(held) == len(items)


def test_route_covers_every_intent_with_at_least_twenty() -> None:
    counts = Counter(i["gold"] for i in _items("ROUTE"))
    assert set(counts) == set(G.ROUTE_LABELS)
    assert min(counts.values()) >= G.ROUTE_MIN_PER_INTENT


def test_evidence_and_verify_have_positives_and_negatives_in_both_splits() -> None:
    for split in ("tuning", "held_out"):
        ev = [i for i in _items("EVIDENCE") if i["split"] == split]
        assert any(i["gold"] for i in ev) and any(not i["gold"] for i in ev)
        vf = Counter(i["gold"] for i in _items("VERIFY") if i["split"] == split)
        assert vf["yes"] > 0 and vf["no"] > 0


@pytest.mark.parametrize("role", ROLES)
def test_no_gold_item_carries_an_identifier(role: str) -> None:
    fields = {"ROUTE": ("query",), "EXTRACT": ("text",), "EVIDENCE": ("question", "passage"),
              "VERIFY": ("claim", "sentence")}[role]
    found = {i["item_id"]: G.identifier_kinds(*(i[f] for f in fields)) for i in _items(role)}
    assert {k: v for k, v in found.items() if v} == {}


def test_route_construction_was_independent_and_recorded() -> None:
    drafts = GOLD / "drafts"
    for author in G.ROUTE_AUTHORS:
        assert len((drafts / f"route_author_{author}.jsonl").read_text(encoding="utf-8").splitlines()) == 80
    blind = [json.loads(line) for line in (drafts / "route_verifier_input.jsonl").read_text(encoding="utf-8")
             .splitlines()]
    assert all(set(row) == {"item_id", "query"} for row in blind), "the verifier saw no label"
    for item in _items("ROUTE"):
        assert item["agreement"] in ("author_verifier_agree", "adjudicated")
        labels = (item["author_label"], item["verifier_label"], item["verifier_2_label"])
        if item["agreement"] == "author_verifier_agree":
            assert len(set(labels)) == 1 and item["gold"] == labels[0]
        else:
            assert len(set(labels)) > 1 and item["gold"] in labels


def test_evidence_gold_sentences_cover_the_w7s1_quotes() -> None:
    for item in _items("EVIDENCE"):
        if item["kind"] != "positive":
            continue
        spans = item["sentences"]
        assert all(0 <= s < e <= len(item["passage"]) for s, e in spans)
        assert item["gold"] and all(0 <= g < len(spans) for g in item["gold"])


@pytest.mark.parametrize("role", (*ROLES, "REWRITE"))
def test_the_loader_serves_frozen_gold_with_split_identities(role: str) -> None:
    from mao.benchmarks.static_router import gold

    items, dataset = gold.load(role)
    assert items and set(dataset) == {"tuning", "held_out"}
    assert all(d.startswith("dataset:") and d.endswith(f"/{s}") for s, d in dataset.items())
    assert len(gold.frozen_commit(role)) == 40


def test_the_loader_refuses_a_gold_set_that_does_not_match_its_digest(monkeypatch) -> None:
    from mao.benchmarks.static_router import gold

    monkeypatch.setattr(gold, "canonical_sha256", lambda items: "0" * 64)
    with pytest.raises(gold.GoldNotFrozen):
        gold.load("VERIFY")


def test_the_declared_sentence_splitter() -> None:
    text = "Tau spreads (Fig. 2). Amyloid e.g. Aβ42 aggregates. J. Doe et al. found more! 3 cases remained."
    spans = G.sentence_spans(text)
    assert [text[s:e] for s, e in spans] == [
        "Tau spreads (Fig. 2).", "Amyloid e.g. Aβ42 aggregates.", "J. Doe et al. found more!",
        "3 cases remained.",
    ]
    assert G.covering(spans, 0, 3) == [0]
