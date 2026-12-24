"""D-03 HA s.2.7 (T-24, C-2): no agent swallows a retrieval failure, and none drops the tier.

P04 MEDIUM-2: a blanket `except Exception` around retrieval turned a policy `EgressRefused` into an
empty list, and an empty list into a PubMed and web answer. The rule is an allow-list, not a list of
known offenders: around a retrieval call the only handler an agent may have names `PackageUnavailable`.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

AGENTS = Path(__file__).resolve().parents[2] / "mao" / "agents"
MODULES = ("graphrag_agent.py", "clinical_agent.py", "summarizer_agent.py")
#: What retrieves, directly or by returning what retrieved.
RETRIEVING = {"retrieve", "_retrieve_evidence", "_handle_pdf_report", "_handle_text_question"}
ALLOWED = {"PackageUnavailable"}


def _called(node: ast.AST) -> set[str]:
    out: set[str] = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            if isinstance(n.func, ast.Name):
                out.add(n.func.id)
            elif isinstance(n.func, ast.Attribute):
                out.add(n.func.attr)
    return out


def _retrieves(body: list[ast.stmt]) -> bool:
    names = set().union(*(_called(s) for s in body)) if body else set()
    # `future.result()` is how the pool's retrieval comes back
    return bool(names & (RETRIEVING | {"result"}))


def _handler_types(handler: ast.ExceptHandler) -> set[str]:
    if handler.type is None:
        return {"<bare>"}
    nodes = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
    return {ast.unparse(n).rsplit(".", 1)[-1] for n in nodes}


def swallowers(source: str) -> list[str]:
    bad: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Try) and _retrieves(node.body):
            for handler in node.handlers:
                # `except BaseException: ...; raise` (pool cancellation) re-raises, so it swallows nothing
                reraises = isinstance(handler.body[-1], ast.Raise) and handler.body[-1].exc is None
                extra = _handler_types(handler) - ALLOWED
                if extra and not reraises:
                    bad.append(f"line {handler.lineno}: {sorted(extra)}")
        if isinstance(node, (ast.With, ast.AsyncWith)) and _retrieves(node.body):
            if any("suppress" in _called(item.context_expr) for item in node.items):
                bad.append(f"line {node.lineno}: contextlib.suppress")
    return bad


def unlabelled(source: str) -> list[str]:
    """Functions that hold a retrieval result and neither note its tier nor hand it on (C-2)."""
    bad: list[str] = []
    for fn in ast.walk(ast.parse(source)):
        if not isinstance(fn, ast.FunctionDef):
            continue
        names = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}
        consts = {n.value for n in ast.walk(fn) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        if not (_called(fn) & RETRIEVING or "retrieve" in names):
            continue
        if not ("note_tier" in names or "_ranked_chunks" in consts or "weakest_of" in names):
            bad.append(fn.name)
        elif "_ranked_chunks" in consts and fn.name.endswith("_node") and "note_tier" not in names:
            bad.append(fn.name)
    return bad


@pytest.mark.parametrize("module", MODULES)
def test_no_handler_swallows(module: str) -> None:
    assert swallowers((AGENTS / module).read_text(encoding="utf-8")) == []


@pytest.mark.parametrize("module", MODULES)
def test_every_retrieval_result_reaches_note_tier(module: str) -> None:
    source = (AGENTS / module).read_text(encoding="utf-8")
    assert "note_tier" in source and unlabelled(source) == []


@pytest.mark.parametrize("metadata", [{}, {"report_b64": "x"}], ids=["text", "pdf"])
def test_a_clinical_answer_from_the_replica_keeps_its_tier(metadata: dict, monkeypatch) -> None:
    """The two clinical handlers build an evidence bundle from the chunks; the tier is on the chunks."""
    from mao.agents import clinical_agent as ca
    from mao.rag.retrieval.serving import TIER_REPLICA, ServedChunks

    monkeypatch.setattr(ca, "retrieve", lambda *a, **k: ServedChunks([], tier=TIER_REPLICA, reason="connection"))
    monkeypatch.setattr(ca, "_call_llm", lambda *a, **k: "Answer.")
    monkeypatch.setattr(ca, "_synthesise", lambda *a, **k: "Answer.")
    monkeypatch.setattr(ca, "_web_search_clinical", lambda *a, **k: [])
    monkeypatch.setattr(ca, "_extract_pdf_text", lambda *a, **k: "Diagnosis: Alzheimer disease. MMSE 21/30.")
    state = {"user_query": "Is donepezil effective?", "metadata": metadata, "session_id": "s", "user_id": "u"}
    out = ca.clinical_node(state)
    assert out["response"].startswith("Answer.") and out["evidence_tier"] == TIER_REPLICA
    assert not any(k.startswith("_") for k in out["metadata"])


@pytest.mark.parametrize("snippet", [
    "try:\n    x = retrieve(q)\nexcept PackageUnavailable:\n    raise\nexcept Exception:\n    x = []\n",
    "try:\n    x = retrieve(q)\nexcept:\n    x = []\n",
    "try:\n    x.extend(future.result())\nexcept (PackageUnavailable, ValueError):\n    pass\n",
    "with contextlib.suppress(Exception):\n    x = retrieve(q)\n",
    "try:\n    a, b = _handle_text_question(q, m)\nexcept RuntimeError:\n    a = ''\n",
])
def test_the_guard_detects_a_swallower(snippet: str) -> None:
    assert swallowers(snippet)


def test_the_guard_detects_a_dropped_tier() -> None:
    assert unlabelled("def f(q):\n    return retrieve(q)\n") == ["f"]
    assert unlabelled("def x_node(s):\n    r = _handle_text_question(s)\n    return r['_ranked_chunks']\n") == ["x_node"]
    assert unlabelled("def f(s):\n    c = retrieve(q)\n    note_tier(s, c)\n") == []
