"""Senior reviewer, 2026-12-24: whatever a German message gets on the public demo, an emergency line is at its very top."""
from __future__ import annotations

import re

import pytest

from mao.public_search import respond
from mao.safety import emergency, emergency_german
from tests.public_search.test_public_routes import ROUTES, _text, public, site  # noqa: F401 - fixtures

FIRST = (emergency_german.EMERGENCY_NOTICE, emergency_german.STROKE_MESSAGE, emergency_german.OTHER_MESSAGE,
         emergency_german.SELF_HARM_MESSAGE, emergency_german.SELF_HARM_ACTED_MESSAGE)
MESSAGES = {
    "search": "Hilft Apixaban nach einem Schlaganfall?", "out of area": "Wie backe ich einen Apfelkuchen?",
    "refusal": "Darf ich Warfarin absetzen?", "help": "Hilfe", "directory": "Notruf Deutschland", "greeting": "Guten Tag",
    "long": "Wir waren im Urlaub und das Wetter war schön, danach haben wir viel gegessen. " * 12 + "Was hilft bei Demenz?",
    "one word": "Schlaganfall", "no small words": "Verursachen Statine Muskelschmerzen?", "emergency": "Papa atmet nicht mehr",
}


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("kind", MESSAGES)
def test_the_line_is_at_the_top(site, monkeypatch, route, kind) -> None:  # noqa: F811
    monkeypatch.setattr(respond, "_pubmed_section", lambda q: ([], "empty"))
    monkeypatch.setattr(respond, "_library_section", lambda q: ([], "empty"))
    said = _text(route, site[0].post(route, json={"query": MESSAGES[kind]}))
    if kind == "directory":  # S9 (senior reviewer, 2026-12-26): the number asked for is itself the first line
        block, _, below = said.partition("\n\n")
        assert re.findall(r"\d+", block)[0] == "112", block
        assert below.startswith(emergency_german.EMERGENCY_NOTICE), below[:300]
        return
    assert said.startswith(FIRST), said[:200]


@pytest.mark.parametrize("text", ["lung cancer and stroke", "young stroke patients", "stroke rehabilitation", "tau protein imaging",
                                  "apixaban versus warfarin", "beta blockers heart failure", "gene therapy epilepsy"])
def test_an_english_search_in_key_words_gets_none(text) -> None:
    assert not emergency.check(text).kind
