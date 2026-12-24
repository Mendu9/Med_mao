"""Neither the router nor the web search logs the visitor's question."""
from __future__ import annotations

import logging

import pytest

QUESTION = "does donepezil help zebrafish"


@pytest.mark.parametrize("label", ["clinical", "zebrafish nonsense"])
def test_the_router_logs_no_question(label, monkeypatch, caplog) -> None:
    from mao.agents import router
    from mao.core.state import make_initial_state

    class _Answer:
        text = label

    monkeypatch.setattr(router.gateway, "complete", lambda **kwargs: _Answer())
    with caplog.at_level(logging.DEBUG):
        router.router_node(make_initial_state(QUESTION, "u"))
    assert "Router" in caplog.text and "zebrafish" not in caplog.text


def test_a_greeting_is_not_logged(caplog) -> None:
    from mao.agents.chitchat_agent import chitchat_node

    with caplog.at_level(logging.DEBUG):
        chitchat_node({"user_query": "zebrafish"})
    assert "chitchat" in caplog.text and "zebrafish" not in caplog.text


@pytest.mark.parametrize("outcome", ["found", "empty", "failed"])
def test_the_web_search_logs_no_question(outcome, monkeypatch, caplog) -> None:
    import mao.core.web_search as ws
    import mao.trust.egress.sinks as sinks

    def provider(query, n):
        if outcome == "failed":
            raise RuntimeError(f"500 for https://search.example/?q={query}")
        return [{"title": "t", "href": "h", "body": "b"}] if outcome == "found" else []

    monkeypatch.setattr(sinks, "authorise_web_search", lambda query: None)
    for name in ("_brave_search", "_serpapi_search", "_ddg_search"):
        monkeypatch.setattr(ws, name, provider)
    with caplog.at_level(logging.DEBUG):
        ws.web_search(QUESTION)
    assert "web_search" in caplog.text and "zebrafish" not in caplog.text


def test_http_clients_do_not_log_the_url_they_fetch() -> None:
    from mao.core.logging_config import configure_logging

    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    names = ("httpx", "httpcore", "urllib3", "primp", "ddgs", "duckduckgo_search")
    levels = {name: logging.getLogger(name).level for name in names}
    try:
        configure_logging("DEBUG")
        assert all(logging.getLogger(name).getEffectiveLevel() >= logging.WARNING for name in names)
    finally:
        root.handlers, root.level = handlers, level
        for name, value in levels.items():
            logging.getLogger(name).setLevel(value)
