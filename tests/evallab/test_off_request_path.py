"""The Evaluation Lab and the offline graph rebuild stay off the request path (GD invariants)."""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OFFLINE = ("mao.evallab", "mao.rag.graph_w9", "mao.rag.graph_w7s1")


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
        elif isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
    return names


#: Offline packages (MAO-P2-GD invariants: the request path imports neither the Lab nor the benchmark harness).
#: The W8 benchmark harness reuses the offline graph extractor; that is allowed only because nothing outside
#: the offline packages imports the harness (checked below), so the request path still cannot reach the graph.
OFFLINE_DIRS = ("mao/evallab/", "mao/rag/graph_w9/", "mao/rag/graph_w7s1/", "mao/benchmarks/")


def test_no_request_path_module_imports_the_lab_or_offline_graph() -> None:
    offenders = []
    for path in sorted((ROOT / "mao").rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        if rel.startswith(OFFLINE_DIRS):
            continue
        bad = [m for m in _imports(path) if m.startswith((*OFFLINE, "mao.benchmarks"))]
        if bad:
            offenders.append((rel, bad))
    assert offenders == []


def test_lab_does_not_import_observability_or_benchmarks() -> None:
    for path in sorted((ROOT / "mao" / "evallab").rglob("*.py")):
        bad = [m for m in _imports(path) if m.startswith(("mao.observability", "mao.benchmarks", "mao.api"))]
        assert bad == [], path
