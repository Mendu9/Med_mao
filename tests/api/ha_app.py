"""The real FastAPI app over HTTP with the cloud down and a REAL local replica behind it (D-03 HA).

What is faked is what is outside the process: the cluster (its client raises), the provider (a
scripted recorder at ``gateway.set_provider``), the memory store, Redis, the audit table, and the live
web/PubMed leaves. Every node, the seam, the replica's verification and its query are production code.
"""
from __future__ import annotations

import base64
import contextlib
import io
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from mao.memory import interface as memory_interface
from mao.providers import gateway
from tests.conftest import ScriptedProvider, _apply_hermetic
from tests.rag.local_replica import replica_env
from tests.trust.recorders import RecordingMemory

REPORT_LINES = ["MEMORY CLINIC REVIEW", "Complete heart block, permanent pacemaker in situ.",
                "Donepezil 10mg od commenced.", "MMSE 21/30 at review.", "Aged 84."]


def report_pdf_b64(lines: list[str] = REPORT_LINES) -> str:
    from reportlab.pdfgen import canvas

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)
    for i, line in enumerate(lines):
        pdf.drawString(58, 780 - 20 * i, line)
    pdf.save()
    return base64.b64encode(buffer.getvalue()).decode()


#: site -> (router label, decomposer reply, request body). The five places an agent retrieves.
SITES: dict[str, tuple[str, str, dict[str, Any]]] = {
    "graphrag": ("graphrag", '["what does donepezil do?"]', {"query": "what does donepezil do?"}),
    "graphrag-decomposed": ("graphrag", '["donepezil dosing", "bradycardia risk"]',
                            {"query": "donepezil dosing and bradycardia risk"}),
    "clinical-text": ("clinical", '["is donepezil safe?"]', {"query": "is donepezil safe?"}),
    "clinical-pdf": ("clinical", '["is donepezil safe?"]',
                     {"query": "Is donepezil safe for this patient?", "metadata": {"report_b64": report_pdf_b64()}}),
    "summarizer": ("summarize", '["summarise donepezil"]', {"query": "Summarise what is known about donepezil."}),
}


class Provider(ScriptedProvider):
    """The scripted provider, also keeping every message verbatim."""

    def __init__(self) -> None:
        super().__init__()
        self.sent: list[list[dict]] = []

    def complete(self, *, messages: list[dict], **kwargs: Any) -> Any:
        self.sent.append(messages)
        return super().complete(messages=messages, **kwargs)

    def stream(self, *, messages: list[dict], **kwargs: Any) -> Iterator[str]:
        yield self.complete(messages=messages, **kwargs).text

    def text(self) -> str:
        return "\n".join(str(m.get("content", "")) for messages in self.sent for m in messages)


class _Inline:
    """Runs fire-and-forget work at once, so nothing asserts on a race."""

    def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        from concurrent.futures import Future

        future: Future = Future()
        future.set_result(fn(*args, **kwargs))
        return future


@dataclass
class App:
    http: TestClient
    provider: Provider
    memory: RecordingMemory
    replica: Any
    mp: pytest.MonkeyPatch
    redis: dict[str, str] = field(default_factory=dict)
    audit: list[Any] = field(default_factory=list)
    traces: list[Any] = field(default_factory=list)
    evidence_calls: list[Any] = field(default_factory=list)

    def route(self, site: str) -> dict[str, Any]:
        """Make the router and decomposer pick *site*; returns its request body."""
        label, parts, body = SITES[site]
        self.provider.replies.update({"router.classify": label, "decomposer.split": parts})
        return {"user_id": "u-ha", **body}

    def ask(self, path: str, body: dict[str, Any]) -> tuple[str, dict[str, Any], Any]:
        """``(text, metadata, response)`` from either chat route; the stream's metadata is its trailing frame."""
        response = self.http.post(path, json=body)
        assert response.status_code == 200, response.text
        if path == "/chat":
            return response.json()["response"], response.json()["metadata"], response
        text, meta = "", {}
        for line in response.text.splitlines():
            data = line.removeprefix("data: ")
            if data.startswith("__meta__:"):
                meta = json.loads(data[len("__meta__:"):])
            elif line.startswith("data: ") and data != "[DONE]":
                text += json.loads(data)
        return text, meta, response


@contextlib.contextmanager
def ha_app(tmp_path: Path, **env: Any) -> Iterator[App]:
    """*env* goes to :func:`tests.rag.local_replica.replica_env` (``client=``, ``pin=``, ``stage=``)."""
    import mao.api.chat_support as chat_support
    import mao.api.main as main
    from mao.safety import verification

    provider, memory = Provider(), RecordingMemory()
    with pytest.MonkeyPatch.context() as outer:
        hermetic = _apply_hermetic(outer)  # before replica_env, which puts the real QdrantClient back
        with replica_env(tmp_path, **env) as replica:
            mp = replica.mp
            app = App(TestClient(main.app), provider, memory, replica, mp, evidence_calls=hermetic["evidence_calls"])
            gateway.set_provider(provider)
            memory_interface.set_memory_store(memory)
            mp.setattr(verification, "check_all_claims", lambda claims, premise: [])
            mp.setattr(main, "get_executor", _Inline)
            mp.setattr(main, "get_redis", lambda: object())
            mp.setattr(main, "safe_get", lambda client, key: app.redis.get(key))
            mp.setattr(main, "safe_set", lambda client, key, value, **kw: app.redis.__setitem__(key, value))
            mp.setattr(chat_support, "save_chat_session", lambda *a, **kw: app.audit.append((a, kw)))
            real_trace = main.emit_trace

            def emit(**kwargs: Any) -> Any:
                app.traces.append(kwargs)
                return real_trace(**kwargs)

            mp.setattr(main, "emit_trace", emit)
            try:
                yield app
            finally:
                gateway.reset_provider()
                memory_interface.reset_memory_store()


ROUTES = ("/chat", "/chat/stream")
