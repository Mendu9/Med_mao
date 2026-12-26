"""Privacy review LOW-3: the judge client is BUILD-path only; nothing on the request path imports it."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
BUILD_PACKAGE = "mao/corpus"  # the judging code's own package: build path only
BUILD_ONLY = ("mao.corpus.judge_client", "mao.corpus.judge_stats", "scripts.judge_corpus_v2")


def _imports(path: Path) -> set[str]:
    """Static imports, plus any string literal handed to importlib.import_module or __import__."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
        if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) \
                and isinstance(node.args[0].value, str):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if name in ("import_module", "__import__"):
                names.add(node.args[0].value)
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


def _request_path_files() -> list[Path]:
    """Every module of the served package and the app, except the build-only corpus package."""
    files = sorted((REPO / "mao").rglob("*.py")) + sorted((REPO / "app").rglob("*.py"))
    return [p for p in files if not p.relative_to(REPO).as_posix().startswith(BUILD_PACKAGE + "/")]


def test_the_request_path_has_files_to_check() -> None:
    assert len(_request_path_files()) > 50


@pytest.mark.parametrize("module", BUILD_ONLY)
def test_no_request_path_module_imports_the_judging_code(module: str) -> None:
    offenders = [str(p.relative_to(REPO)) for p in _request_path_files()
                 if any(name == module or name.startswith(module + ".") for name in _imports(p))]
    assert offenders == []


def test_the_checker_sees_an_import(tmp_path: Path) -> None:
    sample = tmp_path / "x.py"
    sample.write_text("from mao.corpus import judge_client\n", encoding="utf-8")
    assert "mao.corpus.judge_client" in _imports(sample)


def test_the_checker_sees_a_dynamic_import(tmp_path: Path) -> None:
    sample = tmp_path / "x.py"
    sample.write_text("import importlib\nm = importlib.import_module('mao.corpus.judge_client')\n", encoding="utf-8")
    assert "mao.corpus.judge_client" in _imports(sample)


def test_the_scan_covers_the_tools_data_and_retrieval_packages() -> None:
    roots = {p.relative_to(REPO).parts[1] for p in _request_path_files() if p.relative_to(REPO).parts[0] == "mao"}
    assert {"api", "agents", "core", "tools", "data"} <= roots and "corpus" not in roots
