import json
import pytest
from pathlib import Path
from unittest.mock import patch

from mao.domains import UNSCOPED

_GOLDEN_PATH = Path(__file__).parent / "golden" / "dataset.json"
_CHUNKS_PATH = Path(__file__).parent / "fixtures" / "chunks.json"


def load_golden(filter_agent: bool = False) -> list[dict]:
    entries = json.loads(_GOLDEN_PATH.read_text())
    if filter_agent:
        return [e for e in entries if e.get("expected_agent") and e.get("query")]
    return entries


def _all_chunks() -> dict:
    return json.loads(_CHUNKS_PATH.read_text())


@pytest.fixture(params=load_golden())
def golden_entry(request):
    return request.param


def fixture_chunks_for(query_id: str) -> list[dict]:
    return _all_chunks().get(query_id, [])


@pytest.fixture
def mock_retrieve():
    chunks_by_id = _all_chunks()

    def _fake_retrieve(query: str, domain: str = UNSCOPED, top_k: int = 5) -> list[dict]:
        for entry in load_golden():
            if entry["query"] == query:
                return chunks_by_id.get(entry["id"], [])
        return []

    with patch("mao.rag.retriever.retrieve", side_effect=_fake_retrieve) as m:
        yield m


@pytest.fixture
def mock_llm():
    """Patch mao.core.llm.chat (Ollama backend) to return deterministic text.
    Also patches domain_classifier._llm_classify so routing tests don't need Ollama.
    """
    # R5: the stand-in for the model must speak the vocabulary the real
    # classifier validates against, or every routing assertion below is about
    # a label `classify_domain` would reject. An unlabelled query is UNSCOPED
    # — "no domain was decided" — not a domain.
    _golden = {e["query"]: e.get("domain", UNSCOPED) for e in load_golden()}

    def _fake_classify(query: str) -> str:
        return _golden.get(query, UNSCOPED)

    with patch("mao.core.llm.chat", return_value="VERDICT: PASS. Deterministic mock response for testing.") as m, \
         patch("mao.agents.domain_classifier._llm_classify", side_effect=_fake_classify):
        yield m
