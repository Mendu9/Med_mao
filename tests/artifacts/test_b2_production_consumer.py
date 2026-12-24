"""B2 was stated as an AST fact, so its closure is proven as one.

The P2-0 audit recorded the blocker this way::

    B2  THE PINNED ARTIFACT PATH HAS ZERO PRODUCTION CONSUMERS.       BLOCKING
        `mao.artifacts` is imported by NOTHING in `mao/` (AST-verified). P2-0 built
        and proved the resolver; the runtime still does not use it. Until retrieval
        loads the corpus through the pin, every benchmark runs against whatever
        happens to be on disk or in a mutable Qdrant collection, and the
        reproducibility claims in §5.4 are unenforceable.

A finding stated as a property of the import graph can silently reopen the moment
someone deletes the one import that closed it, and no behavioural test would
notice — the corpus loader would simply stop being reachable and everything would
still pass. So the same analysis the audit ran is run here, and it must now find
what it could not find before.

Three things are asserted, because "an import exists" is the weakest of them:

1. ``mao.artifacts`` has at least one importer in ``mao/`` outside itself.
2. That importer is on the corpus/index path, not parked somewhere unrelated.
3. It is not an orphan: something imports *it*, so the pin is on a live path
   rather than being dead code that satisfies a grep.
"""
from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MAO = REPO / "mao"
SCRIPTS = REPO / "scripts"

#: The module whose absence WAS B2.
CORPUS_SOURCE = "mao.corpus.source"


def _python_files(*roots: Path) -> list[Path]:
    files: list[Path] = []
    for root in roots:
        files.extend(
            path
            for path in sorted(root.rglob("*.py"))
            if "__pycache__" not in path.parts
        )
    return files


def _module_name(path: Path) -> str:
    return path.relative_to(REPO).with_suffix("").as_posix().replace("/", ".")


def _imports(path: Path) -> set[str]:
    """Every module name this file names in an import statement.

    ``from X import Y`` contributes both ``X`` and ``X.Y``, because ``Y`` may be a
    submodule and the audit's question is which packages a file reaches.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


def _reaches(imports: set[str], package: str) -> bool:
    return any(name == package or name.startswith(package + ".") for name in imports)


def _production_importers_of_artifacts() -> dict[str, set[str]]:
    """The exact analysis B2 reports, run over ``mao/**/*.py``.

    ``mao/artifacts/`` is excluded: a package importing itself is not a consumer,
    and counting it is how this test would pass while B2 stayed open.
    """
    importers: dict[str, set[str]] = {}
    for path in _python_files(MAO):
        module = _module_name(path)
        if module == "mao.artifacts" or module.startswith("mao.artifacts."):
            continue
        imports = _imports(path)
        if _reaches(imports, "mao.artifacts"):
            importers[module] = imports
    return importers


def test_mao_artifacts_has_at_least_one_production_importer() -> None:
    """The literal B2 assertion, inverted."""
    importers = _production_importers_of_artifacts()
    assert importers, (
        "B2 has reopened: `mao.artifacts` is imported by NOTHING in `mao/` outside "
        "`mao/artifacts/` itself. The pinned-artifact path has no production consumer, "
        "so every benchmark again measures whatever happens to be on disk."
    )


def test_the_importer_is_the_corpus_source_module() -> None:
    """Named explicitly, so a replacement has to be a deliberate decision."""
    importers = _production_importers_of_artifacts()
    assert CORPUS_SOURCE in importers, (
        f"{CORPUS_SOURCE} no longer reads the pin. Importers found: {sorted(importers)}"
    )


def test_the_importer_is_on_the_corpus_or_index_path() -> None:
    """An importer in, say, `mao/api/` would satisfy a grep and close nothing."""
    importers = _production_importers_of_artifacts()
    on_path = [module for module in importers if module.startswith(("mao.corpus.", "mao.rag."))]
    assert on_path, (
        "`mao.artifacts` is imported, but by nothing on the corpus or retrieval path. "
        f"Importers found: {sorted(importers)}"
    )


def test_the_retrieval_path_reaches_the_artifact_package() -> None:
    """Retrieval must load its corpus through the pin, which is B2's actual demand."""
    importers = _production_importers_of_artifacts()
    retrieval = [module for module in importers if module.startswith("mao.rag.")]
    assert retrieval, (
        "no module under `mao/rag/` reaches `mao.artifacts`; the retrieval side is "
        "not verifying anything that came through the pin"
    )


def test_the_corpus_source_module_is_not_an_orphan() -> None:
    """Dead code that imports `mao.artifacts` would close B2 on paper only."""
    consumers = [
        _module_name(path)
        for path in _python_files(MAO, SCRIPTS)
        if _module_name(path) != CORPUS_SOURCE and _reaches(_imports(path), CORPUS_SOURCE)
    ]
    assert consumers, (
        f"{CORPUS_SOURCE} imports `mao.artifacts` but nothing imports it — the pin is "
        "wired to nothing and B2 is closed in name only"
    )


def test_the_consumer_pins_against_the_shipped_corpus_manifest() -> None:
    """Reading *a* manifest is not reading *the* pin."""
    source = (MAO / "corpus" / "source.py").read_text(encoding="utf-8")
    assert "corpus.manifest.json" in source
    assert (REPO / "manifests" / "corpus.manifest.json").is_file()
