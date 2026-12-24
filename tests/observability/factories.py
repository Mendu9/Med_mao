"""Small builders for valid RE-1 headers and runs, shared by the observability tests."""
from __future__ import annotations

from typing import Any

from mao.observability.run_event import RunHeader

GIT_SHA = "e653825035e5190fff950d3f82e276ac207753d5"
PACKAGE = "component:package/mao-retrieval@1.0.0#b00a8ef71ab0"
MODEL = "model:groq/llama-3.3-70b-versatile@snap-2026-09:verified=2026-09-27"
RERANKER = "model:hf/BAAI/bge-reranker-v2-m3@953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
BENCHMARK = "benchmark:mao-retrieval-benchmark-v1#" + "ed84ace6d0b51cb599713520d093ba980069fa4dc36f5a5425ca6a4aeca72c6c"


def environment(**overrides: Any) -> dict[str, Any]:
    env: dict[str, Any] = {
        "device": "cpu", "omp_num_threads": "4", "torch_num_threads": 4, "python": "3.10.10",
        "platform": "Windows-10-10.0.26200-SP0", "host_class": "workstation",
    }
    env.update(overrides)
    return env


def header_dict(run_id: str = "run_" + "a" * 32, kind: str = "request", **overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "schema": "mao.observability.run_event/1.0.0",
        "run_id": run_id,
        "kind": kind,
        "workflow": "graphrag",
        "started_at": "2026-09-27T10:00:00.000000Z",
        "code": {"git_sha": GIT_SHA, "dirty": False},
        "environment": environment(),
        "identities": {"package": PACKAGE, "models": [MODEL]},
    }
    data.update(overrides)
    return data


def header(run_id: str = "run_" + "a" * 32, kind: str = "request", **overrides: Any) -> RunHeader:
    return RunHeader.from_dict(header_dict(run_id, kind, **overrides))


class Clock:
    """A deterministic clock: one millisecond per call."""

    def __init__(self) -> None:
        self.n = 0

    def __call__(self) -> str:
        self.n += 1
        return f"2026-09-27T10:00:00.{self.n:03d}000Z"
