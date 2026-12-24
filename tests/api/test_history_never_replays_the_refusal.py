"""D-03 HA s.4.4 (B-1, C-9; T-15): our own system notices never come back as something the assistant said.

A chat client resends what it displayed. The refusal and the evidence-tier notice are code constants,
so a later prompt that carried one would be quoting the system at the model as if it were an answer.
"""
from __future__ import annotations

import pytest

from mao.agents.evidence_refusal import REFUSAL_MESSAGE
from mao.api.protected_input import EVIDENCE_TIER_NOTICE, _without_our_notices
from mao.rag.retrieval import replica
from tests.api.ha_app import ROUTES, ha_app

ORDINARY = "Memantine is an NMDA receptor antagonist, as I said earlier."
#: The router prompt cuts each turn at 200 characters, so a whole-message search would miss a leak.
REFUSAL_START, NOTICE_START = REFUSAL_MESSAGE[:50], EVIDENCE_TIER_NOTICE[:50]


@pytest.fixture
def app(tmp_path):
    with ha_app(tmp_path) as a:
        yield a


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("label", ["graphrag", "critic"])
def test_a_refused_turn_is_not_replayed_into_any_prompt(label: str, route: str, app) -> None:
    body = app.route("graphrag")
    app.mp.setattr(replica, "_latched", True)  # both tiers down: turn 1 refuses
    refused, meta, _ = app.ask(route, body)
    assert refused.split() == REFUSAL_MESSAGE.split() and meta["refusal"]
    app.mp.setattr(replica, "_latched", False)

    app.provider.sent.clear()
    app.provider.replies["router.classify"] = label
    history = [{"role": "user", "content": "what is memantine?"}, {"role": "assistant", "content": ORDINARY},
               {"role": "user", "content": body["query"]}, {"role": "assistant", "content": refused}]
    app.ask(route, {**body, "query": "and what about rivastigmine?", "chat_history": history})
    prompts = app.provider.text()
    assert REFUSAL_START not in prompts and REFUSAL_START not in " ".join(prompts.split())
    assert ORDINARY in prompts  # the same history, the same prompts


@pytest.mark.parametrize("route", ROUTES)
def test_the_tier_notice_is_cut_from_a_replayed_turn_and_the_answer_kept(route: str, app) -> None:
    body = app.route("graphrag")
    history = [{"role": "user", "content": "q"}, {"role": "assistant", "content": f"{EVIDENCE_TIER_NOTICE}\n\n{ORDINARY}"}]
    app.ask(route, {**body, "chat_history": history})
    prompts = app.provider.text()
    assert NOTICE_START not in prompts and ORDINARY in prompts


SPACED = "\n".join(EVIDENCE_TIER_NOTICE.split(" ")[:4]) + "  " + " ".join(EVIDENCE_TIER_NOTICE.split(" ")[4:])


@pytest.mark.parametrize("turn, expected", [
    pytest.param(REFUSAL_MESSAGE, None, id="refusal"),
    pytest.param(f"_[Stream timed out]_\n\n{REFUSAL_MESSAGE}\n", None, id="refusal-prefixed"),
    pytest.param(REFUSAL_MESSAGE.replace(" ", "\n  "), None, id="refusal-respaced"),
    pytest.param(EVIDENCE_TIER_NOTICE, None, id="notice-alone"),
    pytest.param(f"Notice: {EVIDENCE_TIER_NOTICE} {ORDINARY}", f"Notice:  {ORDINARY}", id="notice-prefixed"),
    pytest.param(f"{ORDINARY}\n{SPACED}", ORDINARY, id="notice-respaced"),
    pytest.param(ORDINARY, ORDINARY, id="ordinary"),
    pytest.param("The evidence service is unavailable in rural clinics.", "The evidence service is unavailable in rural clinics.",
                 id="looks-similar"),
])
def test_what_is_dropped_cut_and_kept(turn: str, expected: str | None) -> None:
    out = _without_our_notices([{"role": "user", "content": "q"}, {"role": "assistant", "content": turn}])
    assert [t["content"] for t in out] == ["q"] + ([expected] if expected is not None else [])


def test_the_users_own_words_are_never_touched() -> None:
    turns = [{"role": "user", "content": f"It said: {REFUSAL_MESSAGE} {EVIDENCE_TIER_NOTICE}"},
             {"role": "system", "content": REFUSAL_MESSAGE}]
    assert _without_our_notices(turns) == turns


def test_the_cache_key_is_built_from_the_filtered_history(app) -> None:
    keys: list[list] = []
    import mao.api.main as main

    real = main.build_chat_cache_key
    app.mp.setattr(main, "build_chat_cache_key", lambda inputs: keys.append(inputs.chat_history) or real(inputs))
    body = app.route("graphrag")
    app.ask("/chat", {**body, "chat_history": [{"role": "assistant", "content": REFUSAL_MESSAGE}]})
    assert keys == [[]]
