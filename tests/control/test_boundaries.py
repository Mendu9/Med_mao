"""Anti-corruption between the four domains, enforced on the import graph.

The domain rules are prose until something checks them. These tests read the
real source with ``ast`` and hold the parts of the rules an import graph can
express:

* the Evidence and Trust sides never import the control layer, so evidence
  truth cannot come to depend on task, execution or improvement state;
* the control layer's evidence door does not depend on execution state;
* the Task domain does not import evidence modules — it cannot hold evidence truth;
* Improvement imports nothing that can mutate production, and performs no write;
* nothing on the request path imports the control layer, which is what makes
  Wave 3.5 additive rather than a behaviour change.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
MAO = REPO_ROOT / "mao"
CONTROL = MAO / "control"


def _module_name(path: Path) -> str:
    parts = path.relative_to(REPO_ROOT).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _imports(path: Path, package: str | None = None) -> set[str]:
    """Absolute module names *path* imports, at any depth (lazy imports count)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    if package is None:
        package = _module_name(path).rsplit(".", 1)[0] if path.name != "__init__.py" else _module_name(path)
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[: len(base) - node.level + 1]
                found.add(".".join([*base, node.module] if node.module else base))
            elif node.module:
                found.add(node.module)
                found.update(f"{node.module}.{alias.name}" for alias in node.names)
    return found


def _importers_of(prefix: str, root: Path) -> list[str]:
    hits = []
    for path in sorted(root.rglob("*.py")):
        if CONTROL in path.parents:
            continue
        if any(name == prefix or name.startswith(prefix + ".") for name in _imports(path)):
            hits.append(str(path.relative_to(REPO_ROOT)))
    return hits


EVIDENCE_AND_TRUST = [
    MAO / "schemas",
    MAO / "trust",
    MAO / "rag" / "contracts.py",
    MAO / "artifacts",
    MAO / "corpus",
    MAO / "eval" / "benchmark_contract.py",
]


@pytest.mark.parametrize("root", EVIDENCE_AND_TRUST, ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_evidence_and_trust_never_import_the_control_layer(root: Path) -> None:
    files = [root] if root.is_file() else sorted(root.rglob("*.py"))
    offenders = [
        str(f.relative_to(REPO_ROOT))
        for f in files
        if any(name.startswith("mao.control") for name in _imports(f))
    ]
    assert offenders == []


def test_nothing_outside_the_control_layer_imports_it_yet() -> None:
    """W3.5 is additive: no Wave-3 module, route, graph or script depends on it."""
    assert _importers_of("mao.control", MAO) == []
    assert _importers_of("mao.control", REPO_ROOT / "scripts") == []
    assert _importers_of("mao.control", REPO_ROOT / "app") == []


def test_the_evidence_door_does_not_depend_on_execution_state() -> None:
    imports = _imports(CONTROL / "evidence.py")
    for execution_side in ("mao.control.lifecycle", "mao.control.worker", "mao.control.trace", "mao.control.improvement", "mao.control.task"):
        assert not any(name.startswith(execution_side) for name in imports), execution_side


def test_the_task_domain_holds_no_evidence() -> None:
    imports = _imports(CONTROL / "task.py")
    for evidence_side in ("mao.schemas", "mao.rag", "mao.control.evidence", "mao.corpus", "mao.artifacts"):
        assert not any(name.startswith(evidence_side) for name in imports), evidence_side


PRODUCTION_MUTATION_SURFACES = (
    "mao.providers",
    "mao.prompts",
    "mao.tools",
    "mao.db",
    "mao.memory",
    "mao.learning",
    "mao.artifacts",
    "mao.rag",
    "mao.eval",
    "mao.trust",
    "mao.core",
    "mao.api",
    "mao.graph",
    "subprocess",
    "shutil",
    "os",
)


def test_improvement_cannot_reach_production() -> None:
    imports = _imports(CONTROL / "improvement.py")
    reached = sorted(
        name for name in imports for surface in PRODUCTION_MUTATION_SURFACES
        if name == surface or name.startswith(surface + ".")
    )
    assert reached == []


def test_improvement_performs_no_write() -> None:
    tree = ast.parse((CONTROL / "improvement.py").read_text(encoding="utf-8"))
    calls = {
        node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
    }
    assert not calls & {"open", "write", "write_text", "write_bytes", "unlink", "rename", "replace", "mkdir", "apply"}


def test_the_control_layer_is_stdlib_and_first_party_only() -> None:
    import sys

    third_party = sorted(
        {
            name.split(".")[0]
            for path in CONTROL.rglob("*.py")
            for name in _imports(path)
            if name.split(".")[0] not in sys.stdlib_module_names and name.split(".")[0] != "mao"
        }
    )
    assert third_party == []


def test_the_scanner_sees_a_violation_when_there_is_one(tmp_path: Path) -> None:
    """Guard the guard: planted imports are found — lazy, from-imports and relative ones."""
    probe = tmp_path / "probe.py"
    probe.write_text(
        "def f():\n"
        "    from mao.control import trace\n"
        "    import mao.providers.gateway\n"
        "    from ..db import models\n",
        encoding="utf-8",
    )
    found = _imports(probe, package="mao.control")
    assert "mao.control.trace" in found
    assert "mao.providers.gateway" in found
    assert "mao.db" in found
