"""P11 section 3: run the 40 release questions once through the public `/chat` route, as the public Space runs it.

Live NCBI; the library read from Qdrant Cloud with a read-only key (refused otherwise); any model call or a call to
the graph fails the run. Writes ``reports/p11_release/run.json`` and, per question, NCBI's efetch records
(``raw/<id>_efetch.xml``, with the five contact-detail elements removed and checked to parse to the same records)
and each shown library passage in a window of the chunk it came from, with the chunk's hash (``raw/<id>_chunks.json``). See ``reports/p11_release/PROTOCOL.md``.

Usage: ``python scripts/run_release_test.py [--questions FILE --out DIR]`` with QDRANT_API_KEY and
QDRANT_CLUSTER_ENDPOINT set. The two options are for a smoke test on other questions, written elsewhere.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.store_saved_searches import SPACE_ENV, _code_commit, _RefusesModels, key_access  # noqa: E402

QUESTIONS = ROOT / "scripts" / "p11_release_questions.json"
OUT = ROOT / "reports" / "p11_release"
#: An element with no element of the same name inside it; removed innermost first, since NCBI nests ReferenceList.
_CONTACT = re.compile(r"<(ReferenceList|InvestigatorList|AffiliationInfo|AuthorList|CopyrightInformation)\b[^>]*>(?:(?!<\1\b).)*?</\1>", re.S)


def strip_contacts(body: bytes) -> bytes:
    """NCBI's efetch XML without reference lists, investigators, affiliations, authors and copyright lines (none shown)."""
    text, previous = body.decode("utf-8"), None
    while text != previous:
        previous, text = text, _CONTACT.sub("", text)
    return text.encode("utf-8")


#: Characters kept on each side of a shown passage. A chunk can be a whole article (one is 854,560 characters).
WINDOW = 500


def kept_chunks(chunks: list[dict], passages: list[dict]) -> list[dict]:
    """Where each shown passage came from, and no more: the passage in a window of its retrieved chunk, with the
    window's offset and the whole chunk's SHA-256, so the window can be checked against the library."""
    kept = []
    for passage in passages:
        for chunk in chunks:
            at = chunk["text"].find(passage["text"])
            if at < 0:
                continue
            start = max(0, at - WINDOW)
            kept.append({"text": chunk["text"][start:at + len(passage["text"]) + WINDOW],
                         "metadata": chunk["metadata"], "offset": start,
                         "chunk_sha256": hashlib.sha256(chunk["text"].encode("utf-8")).hexdigest()})
            break
    return kept


class _Capture:
    """What NCBI and retrieval returned for the current question."""

    def __init__(self) -> None:
        self.efetch: list[bytes] = []
        self.chunks: list[dict] = []
        #: The library passages as found, before their dose amounts are hidden (ruling A14, layer 2).
        self.passages: list[dict] = []


def _install(capture: _Capture) -> None:
    from mao.api import main
    from mao.core import llm
    from mao.core.workspace import collection_suffix
    from mao.providers import gateway
    from mao.public_search import library, pubmed
    from mao.rag.retrieval import hybrid

    if collection_suffix():
        # A worktree qualifies collection names with its suffix; the Space reads the primary name.
        hybrid.qualify_collection = lambda base: base
    gateway.set_provider(_RefusesModels())

    def no_model(*_a, **_k):
        raise AssertionError("a model client was requested on the public search path")

    llm._get_groq_client = no_model
    llm._get_async_groq_client = no_model

    async def no_graph(*_a, **_k):
        raise AssertionError("the graph was reached on the public Space")

    main.run_graph = no_graph

    fetch = pubmed._fetch

    def recording_fetch(url: str) -> bytes:
        body = fetch(url)
        if "/efetch.fcgi" in url:
            capture.efetch.append(body)
        return body

    pubmed._fetch = recording_fetch
    retrieve = library._retrieve

    def recording_retrieve(query: str):
        chunks = retrieve(query)
        capture.chunks = [{"text": c.text, "metadata": {k: (c.metadata or {}).get(k) for k in ("doc_id", "source", "pmid")}}
                          for c in chunks]
        return chunks

    library._retrieve = recording_retrieve
    found = library.passages

    def recording_passages(query: str, **kwargs):
        shown = found(query, **kwargs)
        capture.passages = [{"text": p.text, "source_line": p.source_line} for p in shown]
        return shown

    library.passages = recording_passages


def _ask(client, question: str) -> tuple[int, dict, int]:
    retries = 0
    while True:
        response = client.post("/chat", json={"query": question})
        if response.status_code != 429 or retries == 3:
            return response.status_code, response.json(), retries
        retries += 1
        time.sleep(61)


def main() -> None:
    import argparse

    from fastapi.testclient import TestClient

    from mao.public_search import pubmed

    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out
    if key_access(os.environ.get("QDRANT_API_KEY", "")) != "r":
        sys.exit("QDRANT_API_KEY must be a read-only key (access claim 'r')")
    os.environ.update(SPACE_ENV)
    commit = _code_commit()
    capture = _Capture()
    _install(capture)
    from mao.api import main as api

    client = TestClient(api.app)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    results = []
    for item in json.loads(args.questions.read_text(encoding="utf-8"))["questions"]:
        capture.efetch, capture.chunks, capture.passages = [], [], []
        status, body, retries = _ask(client, item["question"])
        if len(capture.efetch) > 1:
            sys.exit(f"{item['id']}: more than one efetch response")
        if capture.efetch:
            stripped = strip_contacts(capture.efetch[0])
            if pubmed.parse_records(stripped) != pubmed.parse_records(capture.efetch[0]):
                sys.exit(f"{item['id']}: removing contact details changed the parsed records")
            (out / "raw" / f"{item['id']}_efetch.xml").write_bytes(stripped)
        search = (body.get("metadata") or {}).get("evidence_search") or {}
        # The passages as found (before dose amounts are hidden), and where each came from in its chunk.
        (out / "raw" / f"{item['id']}_passages.json").write_text(
            json.dumps(capture.passages, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        (out / "raw" / f"{item['id']}_chunks.json").write_text(
            json.dumps(kept_chunks(capture.chunks, capture.passages), indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8", newline="\n")
        results.append({**item, "status": status, "rate_limit_retries": retries,
                        "response": body.get("response"), "agent_used": body.get("agent_used"),
                        "evidence_search": search, "efetch_recorded": bool(capture.efetch)})
        print(f"{item['id']} {status} {body.get('agent_used')} pubmed={search.get('pubmed')} "
              f"{len(search.get('studies', []))} library={search.get('library')} {len(search.get('passages', []))}",
              flush=True)
    run = {"purpose": "P11 section 3: the 40 release questions, run once through /chat on the public Space path.",
           "started": started, "code": commit, "results": results}
    (out / "run.json").write_text(json.dumps(run, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"ran {len(results)} questions at {commit[:7]}")


if __name__ == "__main__":
    main()
