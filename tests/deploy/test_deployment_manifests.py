"""Deployment manifests must match the code and be buildable from a clean clone.

Covers P1-13 (requirements vs real imports), P1-14 (one authoritative manifest),
P1-15 (Dockerfiles reference only tracked files) and P1-16 (deploy/<target>/).
"""
from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
REQUIREMENTS = REPO_ROOT / "requirements.txt"
SKIP_DIRS = {
    ".git", ".venv", "venv", "__pycache__", "node_modules",
    ".pytest_cache", ".ruff_cache", "hf_cache", "chroma_data", "build", "dist",
    # AD/ is a separate, independently-versioned repository that happens to sit
    # inside this working tree. Its imports are not this project's dependencies.
    "AD",
    # Superseded interpreter kept for recovery, not part of the source tree.
    ".venv.broken-py312",
    "site-packages",
    # .claude/worktrees/agent-* hold complete duplicate copies of an OLDER
    # codebase (pre-Groq: ollama, duckduckgo_search, pinecone, pyvis). Scanning
    # them would make this project appear to depend on packages no current
    # module imports.
    ".claude",
}
FIRST_PARTY = {"mao", "app", "tests", "ad", "conftest", "setup", "deploy", "scripts"}

# Third-party import name -> PyPI distribution that provides it.
IMPORT_TO_DISTRIBUTION = {
    "sklearn": "scikit-learn",
    "openai": "openai",
    "anthropic": "anthropic",
    "Bio": "biopython",
    "alembic": "alembic",
    "FlagEmbedding": "FlagEmbedding",
    "asyncpg": "asyncpg",
    "chromadb": "chromadb",
    "cv2": "opencv-python-headless",
    "datasets": "datasets",
    "defusedxml": "defusedxml",
    "dotenv": "python-dotenv",
    "fastapi": "fastapi",
    "groq": "groq",
    "httpx": "httpx",
    "huggingface_hub": "huggingface_hub",
    "langchain_community": "langchain-community",
    "langchain_groq": "langchain-groq",
    "langchain_huggingface": "langchain-huggingface",
    "langgraph": "langgraph",
    "langsmith": "langsmith",
    "lxml": "lxml",
    "mem0": "mem0ai",
    "networkx": "networkx",
    "nltk": "nltk",
    "numexpr": "numexpr",
    "numpy": "numpy",
    "pandas": "pandas",
    "playwright": "playwright",
    "plotly": "plotly",
    "prometheus_client": "prometheus-client",
    "pronto": "pronto",
    "psutil": "psutil",
    "pydantic": "pydantic",
    "pyarrow": "pyarrow",
    "pypdf": "pypdf",
    "pytest": "pytest",
    "qdrant_client": "qdrant-client",
    "ragas": "ragas",
    "rank_bm25": "rank-bm25",
    "redis": "redis",
    "reportlab": "reportlab",
    "requests": "requests",
    "sentence_transformers": "sentence-transformers",
    "setuptools": "setuptools",
    "spacy": "spacy",
    "sqlalchemy": "SQLAlchemy",
    "streamlit": "streamlit",
    "tensorflow": "tensorflow",
    "tiktoken": "tiktoken",
    "torch": "torch",
    "tqdm": "tqdm",
    "transformers": "transformers",
    "uvicorn": "uvicorn",
    "whisper": "openai-whisper",
    "wikipediaapi": "Wikipedia-API",
}

# The serving surface: everything HF Spaces and the API container actually run.
RUNTIME_ROOTS = ("mao", "app/streamlit_app.py", "app/graph_explorer.py", "app.py", "deploy")
# Modules that are deliberately NOT part of the runtime manifest.
NOT_RUNTIME = {
    "pytest", "playwright", "setuptools",      # dev/test tooling
    "whisper",                                 # heavyweight optional model
    "chromadb", "datasets", "Bio", "lxml",     # ingestion / non-default backend
    "defusedxml",                              # corpus provenance parsing (build-time)
    "pyarrow",                                 # Corpus V1 parquet read (build-time)
    "sklearn",                                 # W8 offline benchmark learned arm (Group D)
}

#: Modules exempted above as *build-time* must actually be build-time. Each entry
#: maps the exempt import to the only modules under ``RUNTIME_ROOTS`` allowed to
#: name it; each must in turn be unreachable from the request graph.
#: Without this, ``NOT_RUNTIME`` is a place to silence the manifest guard rather
#: than a statement about the deployed surface.
BUILD_TIME_ONLY: dict[str, tuple[str, ...]] = {
    "pyarrow": ("mao.corpus.source",),
    # Group D: the W8 benchmark harness, the W9 Evaluation Lab and the W8 local SLM provider are offline
    # (MAO-P2-GD: the request path imports neither mao.benchmarks nor mao.evallab; the local provider is bound
    # to no role). The P07 entailment library's NLI adapter is offline and unwired (R4-13).
    # Each owner is proven unreachable from the request graph below.
    "sklearn": ("mao.benchmarks.static_router.arms",),
    # torch is no longer here: the public demo's reranker (mao.public_search.rerank) imports it on the request
    # path, so it is a declared runtime dependency in requirements.txt (owner rulings on the dev benchmark,
    # 2026-12-18, point 7). The lock has always installed the CPU wheel.
}

#: Where a request starts. Nothing reachable from here may import a build-time
#: extra, because the deployed image does not install one.
REQUEST_GRAPH = "mao.graph"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _python_files(roots: tuple[str, ...] | None = None) -> list[Path]:
    if roots is None:
        candidates = sorted(REPO_ROOT.rglob("*.py"))
    else:
        candidates = []
        for root in roots:
            target = REPO_ROOT / root
            if target.is_dir():
                candidates.extend(sorted(target.rglob("*.py")))
            elif target.is_file():
                candidates.append(target)
    return [p for p in candidates if not any(part in SKIP_DIRS for part in p.parts)]


class _ImportVisitor(ast.NodeVisitor):
    """Collect top-level module names, split into hard (module scope) and lazy."""

    def __init__(self) -> None:
        self.hard: set[str] = set()
        self.lazy: set[str] = set()
        self._depth = 0
        self._guarded = 0

    def _record(self, dotted: str) -> None:
        top = dotted.split(".")[0]
        if top in sys.stdlib_module_names or top in FIRST_PARTY:
            return
        (self.lazy if (self._depth or self._guarded) else self.hard).add(top)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._record(alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if not node.level and node.module:
            self._record(node.module)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._depth += 1
        self.generic_visit(node)
        self._depth -= 1

    visit_AsyncFunctionDef = visit_FunctionDef  # type: ignore[assignment]

    def visit_Try(self, node: ast.Try) -> None:
        self._guarded += 1
        self.generic_visit(node)
        self._guarded -= 1


def _scan_imports(roots: tuple[str, ...] | None = None) -> tuple[set[str], set[str]]:
    visitor = _ImportVisitor()
    for path in _python_files(roots):
        try:
            visitor.visit(ast.parse(path.read_text(encoding="utf-8", errors="replace")))
        except SyntaxError:  # pragma: no cover - repo is expected to parse
            continue
    return visitor.hard, visitor.lazy


_REQ_LINE = re.compile(r"^\s*([A-Za-z0-9_.\-]+)")


def _declared(path: Path) -> set[str]:
    names: set[str] = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        match = _REQ_LINE.match(line)
        if match:
            names.add(match.group(1).lower().replace("_", "-"))
    return names


def _tracked_files() -> set[str]:
    out = subprocess.run(
        ["git", "ls-files"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=120,
    )
    assert out.returncode == 0, out.stderr
    return set(out.stdout.splitlines())


# ---------------------------------------------------------------------------
# P1-13 — requirements.txt must cover every import the runtime actually makes
# ---------------------------------------------------------------------------

def _normalise(distribution: str) -> str:
    return distribution.lower().replace("_", "-")


def _all_manifests() -> set[str]:
    return (
        _declared(REQUIREMENTS)
        | _declared(REPO_ROOT / "requirements-dev.txt")
        | _declared(REPO_ROOT / "requirements-optional.txt")
    )


def test_every_third_party_import_is_declared_somewhere() -> None:
    """No import in the repo may be satisfied by luck (P1-13)."""
    hard, lazy = _scan_imports()
    declared = _all_manifests()
    unmapped = sorted(m for m in (hard | lazy) if m not in IMPORT_TO_DISTRIBUTION)
    assert not unmapped, f"import scan found unmapped third-party modules: {unmapped}"
    missing = sorted(
        IMPORT_TO_DISTRIBUTION[m]
        for m in (hard | lazy)
        if _normalise(IMPORT_TO_DISTRIBUTION[m]) not in declared
    )
    assert not missing, f"imported but declared in no manifest: {missing}"


def test_runtime_imports_are_in_the_authoritative_manifest() -> None:
    """Anything the served app imports must be in requirements.txt itself (P1-13)."""
    hard, lazy = _scan_imports(RUNTIME_ROOTS)
    declared = _declared(REQUIREMENTS)
    missing = sorted(
        IMPORT_TO_DISTRIBUTION[m]
        for m in (hard | lazy)
        if m not in NOT_RUNTIME and _normalise(IMPORT_TO_DISTRIBUTION[m]) not in declared
    )
    assert not missing, f"runtime imports missing from requirements.txt: {missing}"


def _third_party_imports_of(path: Path) -> set[str]:
    """Top-level third-party module names `path` imports, hard or lazy."""
    visitor = _ImportVisitor()
    visitor.visit(ast.parse(path.read_text(encoding="utf-8", errors="replace")))
    return visitor.hard | visitor.lazy


def _module_name_for(path: Path) -> str:
    return ".".join(path.relative_to(REPO_ROOT).with_suffix("").parts)


def _first_party_imports_of(path: Path) -> set[str]:
    """Every dotted `mao.*` name `path` imports, including `from x import y` leaves."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8", errors="replace"))):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names if a.name.startswith("mao."))
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            if node.module.startswith("mao."):
                names.add(node.module)
                names.update(f"{node.module}.{a.name}" for a in node.names)
    return names


def _path_for_module(module: str) -> Path | None:
    relative = Path(*module.split("."))
    for candidate in (
        REPO_ROOT / relative.with_suffix(".py"),
        REPO_ROOT / relative / "__init__.py",
    ):
        if candidate.is_file():
            return candidate
    return None


def _import_closure(root: str) -> set[str]:
    """Every `mao.*` module reachable from `root`, through package `__init__` too."""
    seen: set[str] = set()
    pending = [root]
    while pending:
        module = pending.pop()
        if module in seen:
            continue
        seen.add(module)
        path = _path_for_module(module)
        if path is None:
            continue
        for name in _first_party_imports_of(path):
            pending.append(name)
            parts = name.split(".")
            for depth in range(2, len(parts)):
                pending.append(".".join(parts[:depth]))
    return seen


@pytest.mark.parametrize("extra, owners", sorted(BUILD_TIME_ONLY.items()))
def test_a_build_time_extra_is_named_by_exactly_its_owners(extra: str, owners: tuple[str, ...]) -> None:
    """`NOT_RUNTIME` must not become a place to silence the manifest guard (R-46).

    `pyarrow` is exempt because `mao/corpus/source.py` is build-time only. That is
    a claim about the code, so it is asserted rather than asserted-in-a-comment: if
    a second module under the served surface starts importing the extra, the
    exemption stops being true and this goes red.
    """
    importers = sorted(
        _module_name_for(path)
        for path in _python_files(RUNTIME_ROOTS)
        if extra in _third_party_imports_of(path)
    )
    assert importers == sorted(owners), (
        f"{extra} is exempt from requirements.txt as a build-time extra owned by "
        f"{owners}, but the served surface imports it from {importers}. Either the "
        "new importer is build-time too (extend BUILD_TIME_ONLY and prove it is "
        "off the request graph), or the extra is a runtime dependency and belongs "
        "in requirements.txt."
    )


@pytest.mark.parametrize("extra, owner", sorted((e, o) for e, owners in BUILD_TIME_ONLY.items() for o in owners))
def test_a_build_time_extra_is_unreachable_from_the_request_graph(
    extra: str, owner: str
) -> None:
    """The deployed image never installs it, so a request must never need it.

    This is the premise R-46 rests on, held by a test rather than by a docstring.
    `mao.corpus.source` is also kept off the *retrieval* path by
    `tests/rag/test_query_path_cannot_fetch.py`; this covers the whole request
    graph, which is the surface `requirements.txt` actually describes.
    """
    closure = _import_closure(REQUEST_GRAPH)
    assert owner not in closure, (
        f"{owner} is reachable by import from {REQUEST_GRAPH}, so a request can pull "
        f"in {extra} — which is deliberately absent from requirements.txt and "
        "therefore absent from the deployed image. Either the import moves back "
        f"behind a build entry point, or {extra} stops being a build-time extra."
    )


@pytest.mark.parametrize(
    "distribution",
    [
        "psycopg2-binary",  # SQLAlchemy DBAPI for postgresql:// — /health depends on it
        # asyncpg was required only by the raw-connection /feedback and /export
        # endpoints. Both now go through mao/db/repository.py on the shared
        # SQLAlchemy engine (P1-7, P1-10), so nothing imports it any more.
        "streamlit",        # app/streamlit_app.py — the HF Space UI
        "nltk",             # mao/rag/chunker.py sentence splitting
        "spacy",            # mao/rag/graph_builder.py NER (retrieval steps 5-7)
        "huggingface-hub",  # mao/rag/retriever.py, mao/models/mri_predictor.py
        "prometheus-client",  # mao/monitoring/metrics.py, /metrics endpoint
        "tiktoken",         # mao/core/token_counter.py (module-level import)
    ],
)
def test_named_runtime_dependency_is_declared(distribution: str) -> None:
    assert distribution.lower() in _declared(REQUIREMENTS)


def test_spacy_model_is_installed_by_the_manifest() -> None:
    """spaCy NER is dead without a model; HF Spaces has no post-install hook."""
    text = REQUIREMENTS.read_text(encoding="utf-8")
    assert "en_core_web_sm" in text


def test_pytest_is_not_a_runtime_dependency() -> None:
    """Test tooling belongs in requirements-dev.txt, never in the deployed image."""
    declared = _declared(REQUIREMENTS)
    assert "pytest" not in declared
    assert "playwright" not in declared
    assert "pytest" in _declared(REPO_ROOT / "requirements-dev.txt")


def test_heavy_optional_extras_are_documented_not_silently_dropped() -> None:
    optional = REPO_ROOT / "requirements-optional.txt"
    assert optional.exists(), "heavyweight extras must live in a documented extras file"
    declared = _declared(optional)
    # `tensorflow` and `opencv-python-headless` were in this list. Both existed
    # solely for `mao/models/mri_predictor.py`, which M-3 deleted, so after the
    # retirement nothing in the repo imports either one and ~2 GB of wheels
    # were documenting a feature that is gone. `chromadb` and `openai-whisper`
    # keep the assertion honest: real opt-in extras must still be declared here
    # rather than silently dropped.
    for distribution in ("chromadb", "openai-whisper"):
        assert distribution in declared, f"{distribution} must be declared as an opt-in extra"

    for retired in ("tensorflow", "tf-keras", "opencv-python-headless"):
        assert retired not in declared, (
            f"{retired} is declared as an extra but nothing imports it since "
            "the MRI workflow was retired (M-3)"
        )


def test_requirements_declares_nothing_the_code_never_imports() -> None:
    hard, lazy = _scan_imports()
    used = {
        IMPORT_TO_DISTRIBUTION[m].lower().replace("_", "-")
        for m in (hard | lazy)
        if m in IMPORT_TO_DISTRIBUTION
    }
    # Distributions legitimately declared without a direct import: resolver
    # pins, DBAPI drivers, dynamically-imported names and spaCy model wheels.
    allowed_indirect = {
        "grpcio",           # resolver floor for cp312/cp313 wheels
        "protobuf",         # ditto (streamlit requires >=5)
        "transformers",     # version floor for sentence-transformers/FlagEmbedding
        "psycopg2-binary",  # SQLAlchemy DBAPI, selected by the postgresql:// URL
        "en-core-web-sm",   # spaCy model wheel, loaded by name via spacy.load()
        "langchain-core",   # version floor shared by langgraph and langchain-groq
        "ddgs",             # imported via importlib by mao/core/web_search.py
    }
    declared = _declared(REQUIREMENTS)
    unused = sorted(declared - used - allowed_indirect)
    assert not unused, f"declared but never imported: {unused}"


# ---------------------------------------------------------------------------
# P1-14 — exactly one authoritative runtime manifest
# ---------------------------------------------------------------------------

def test_stale_hf_manifest_is_retired() -> None:
    assert not (REPO_ROOT / "requirements-hf.txt").exists(), (
        "requirements-hf.txt was stale and unused; requirements.txt is authoritative"
    )
    assert "requirements-hf.txt" not in _tracked_files()


def test_requirements_states_that_it_is_authoritative() -> None:
    header = REQUIREMENTS.read_text(encoding="utf-8")[:1200]
    assert "authoritative" in header.lower()


# ---------------------------------------------------------------------------
# P1-15 — Dockerfiles must build from a clean clone
# ---------------------------------------------------------------------------

_COPY_RE = re.compile(r"^\s*COPY\s+((?:--[^\s]+\s+)*)(.+)$", re.IGNORECASE)


def _copy_sources(dockerfile: Path) -> list[str]:
    """The build-context paths a Dockerfile COPYs.

    ``COPY --from=<stage>`` is deliberately excluded: its source is a path inside an earlier
    build stage (a multi-stage build's installed prefix), not a path in the repository, so
    requiring it to be tracked by git would assert something that cannot be true.
    """
    sources: list[str] = []
    for line in dockerfile.read_text(encoding="utf-8").splitlines():
        match = _COPY_RE.match(line)
        if not match:
            continue
        if "--from=" in match.group(1).lower():
            continue
        parts = match.group(2).split()
        sources.extend(parts[:-1])  # last token is the destination
    return sources


@pytest.mark.parametrize("name", ["Dockerfile", "deploy/huggingface/Dockerfile"])
def test_every_image_ships_the_pinned_nli_model(name: str) -> None:
    """Without the model the entailment check cannot run, and every evidence answer is withheld (P04C)."""
    from mao.eval.nli_checker import NLI_MODEL_DIR_ENV

    text = (REPO_ROOT / name).read_text(encoding="utf-8")
    final = text[text.rindex("\nFROM "):]
    assert f"ENV {NLI_MODEL_DIR_ENV}=/opt/mao/nli" in final
    assert f'RUN python deploy/fetch_nli_model.py "${NLI_MODEL_DIR_ENV}"' in final


@pytest.mark.parametrize("name", ["Dockerfile", "deploy/huggingface/Dockerfile"])
def test_dockerfile_copies_only_tracked_paths(name: str) -> None:
    dockerfile = REPO_ROOT / name
    assert dockerfile.exists(), f"{name} is missing"
    tracked = _tracked_files()
    for source in _copy_sources(dockerfile):
        if source in {".", "./"}:
            continue
        path = (REPO_ROOT / source).resolve()
        assert path.exists(), f"{name} COPYs {source!r} which does not exist"
        rel = path.relative_to(REPO_ROOT).as_posix()
        assert rel in tracked, f"{name} COPYs {source!r} which is not tracked by git"


def test_dockerignore_keeps_secrets_and_caches_out_of_images() -> None:
    """Both Dockerfiles `COPY . .`; without a .dockerignore that bakes .env in."""
    dockerignore = REPO_ROOT / ".dockerignore"
    assert dockerignore.exists(), "COPY . . needs a .dockerignore or .env ships in the image"
    patterns = {
        line.strip()
        for line in dockerignore.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    # reports/ (owner ruling on the in-image test, 2026-12-19): records, not runtime, and some name people.
    for required in (".env", ".git", "hf_cache", ".venv", "reports/"):
        assert required in patterns, f".dockerignore must exclude {required}"


def test_dockerfile_spacy_download_has_spacy_installed() -> None:
    """Dockerfile:20 ran `spacy download` after spacy was dropped from requirements (P1-15)."""
    text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    if "spacy download" in text:
        assert "spacy" in _declared(REQUIREMENTS)


# ---------------------------------------------------------------------------
# D-11 / SR-12 - the image is Python 3.12, pinned by digest, from a hash-locked set
# ---------------------------------------------------------------------------

LOCK = REPO_ROOT / "requirements.lock.txt"
DOCKERFILES = ("Dockerfile", "deploy/huggingface/Dockerfile")
_FROM_RE = re.compile(r"^\s*FROM\s+(\S+)", re.IGNORECASE)


def _instructions(dockerfile: Path) -> list[str]:
    """The Dockerfile's instructions: comments dropped, line continuations joined."""
    text = dockerfile.read_text(encoding="utf-8")
    kept = [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]
    joined, buffer = [], ""
    for line in kept:
        stripped = line.rstrip()
        if stripped.endswith(chr(92)):
            buffer += stripped[:-1] + " "
            continue
        joined.append((buffer + stripped).strip())
        buffer = ""
    if buffer:
        joined.append(buffer.strip())
    return [ln for ln in joined if ln]


def _from_images(dockerfile: Path) -> list[str]:
    return [m.group(1) for line in _instructions(dockerfile) if (m := _FROM_RE.match(line))]


@pytest.mark.parametrize("name", DOCKERFILES)
def test_every_base_image_is_python_312_pinned_by_digest(name: str) -> None:
    """A floating tag can change under the Space between two builds; a digest cannot."""
    images = _from_images(REPO_ROOT / name)
    assert images, f"{name} has no FROM line"
    for image in images:
        assert "@sha256:" in image, f"{name}: {image} is not pinned by digest"
        assert image.startswith("python:3.12."), f"{name}: {image} is not a Python 3.12 base"


@pytest.mark.parametrize("name", DOCKERFILES)
def test_dependencies_are_installed_from_the_hash_locked_set(name: str) -> None:
    """No `pip install -r requirements.txt` in an image: ranges resolve differently every build."""
    installs = [ln for ln in _instructions(REPO_ROOT / name) if "pip install" in ln and "-r " in ln]
    assert installs, f"{name} installs no requirement file"
    for line in installs:
        assert "--require-hashes" in line, f"{name}: {line!r} does not require hashes"
        assert "requirements.txt" not in line, f"{name}: {line!r} installs unpinned ranges"


@pytest.mark.parametrize("name", DOCKERFILES)
def test_the_final_stage_installs_no_compiler(name: str) -> None:
    """Every locked distribution is a prebuilt wheel, so the served image carries no toolchain."""
    instructions = _instructions(REPO_ROOT / name)
    starts = [i for i, ln in enumerate(instructions) if _FROM_RE.match(ln)]
    assert len(starts) >= 2, f"{name} is not a multi-stage build"
    final = " ".join(instructions[starts[-1]:])
    for tool in ("build-essential", "gcc", "g++", "python3-dev", "libpq-dev"):
        assert tool not in final, f"{name}: the final stage installs {tool}"


def test_the_lock_is_fully_pinned_and_hashed() -> None:
    """Each entry is an exact version (or a URL) and carries at least one sha256."""
    lines = LOCK.read_text(encoding="utf-8").splitlines()
    entries, current = {}, None
    for line in lines:
        if line.startswith("#") or not line.strip():
            continue
        if not line.startswith(" "):
            current = line.split(" ")[0]
            assert "==" in current or current.startswith("-r ") or " @ " in line, (
                f"{current!r} is not an exact pin"
            )
            if "==" in current or " @ " in line:
                entries[current] = 0
        elif current is not None and "--hash=sha256:" in line:
            entries[current] = entries.get(current, 0) + 1
    assert len(entries) > 150, f"only {len(entries)} pinned distributions in the lock"
    unhashed = sorted(k for k, n in entries.items() if n == 0)
    assert not unhashed, f"pinned without a hash: {unhashed}"


def test_the_lock_pins_the_spacy_model_by_url_and_hash() -> None:
    lines = LOCK.read_text(encoding="utf-8").splitlines()
    at = [i for i, ln in enumerate(lines) if ln.startswith("en-core-web-sm")]
    assert at, "the spaCy model is not in the lock"
    assert "en_core_web_sm-3.8.0-py3-none-any.whl" in lines[at[0]]
    hashes = [ln for ln in lines[at[0] + 1:at[0] + 4] if "--hash=sha256:" in ln]
    assert hashes, "the spaCy model wheel is pinned by URL but not by hash"


def test_the_lock_installs_cpu_only_torch() -> None:
    """The PyPI linux wheel brings 19 GPU-only packages, proprietary and unusable on a CPU image."""
    entries = [ln for ln in LOCK.read_text(encoding="utf-8").splitlines() if _LOCK_ENTRY_RE.match(ln)]
    torch = [ln for ln in entries if ln.startswith("torch")]
    assert len(torch) == 1 and torch[0].startswith("torch @ https://download.pytorch.org/whl/cpu/torch-")
    gpu = [ln for ln in entries if re.match(r"nvidia-|cuda-|triton==", ln)]
    assert not gpu, f"GPU-only distributions in the lock: {gpu}"


def test_the_lock_resolves_the_streamlit_the_evals_tab_is_tested_on() -> None:
    assert "\nstreamlit==1.40.0" in LOCK.read_text(encoding="utf-8")


def _gitignore_patterns() -> list[str]:
    lines = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]


def test_start_hf_script_is_tracked_not_ignored() -> None:
    """The HF launcher is deployment SOURCE — it must be in version control (P1-15)."""
    tracked = _tracked_files()
    assert "deploy/huggingface/start_hf.sh" in tracked
    assert "deploy/huggingface/Dockerfile" in tracked


def test_no_unanchored_pattern_can_swallow_the_deploy_glue() -> None:
    """A bare `start_hf.sh` line matches at every depth, including under deploy/.

    That is what excluded the deploy source in the first place (P1-15). A
    root-anchored `/scripts/start_hf.sh` is fine — it hides the superseded copy
    at the repo root and cannot reach `deploy/huggingface/`. So the rule is
    about anchoring, not about mentioning the filename.
    """
    risky = [
        p
        for p in _gitignore_patterns()
        if ("start_hf.sh" in p or "Dockerfile.hf" in p) and not p.startswith("/")
    ]
    assert not risky, f"unanchored deploy-glue patterns: {risky}"


def test_gitignore_does_not_exclude_the_deploy_tree() -> None:
    check = subprocess.run(
        ["git", "check-ignore", "-q", "deploy/huggingface/start_hf.sh"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=60,
    )
    assert check.returncode == 1, "deploy/huggingface/start_hf.sh is gitignored"


# ---------------------------------------------------------------------------
# P1-16 — deployment glue lives under deploy/<target>/
# ---------------------------------------------------------------------------

def test_huggingface_deployment_assets_live_under_deploy() -> None:
    target = REPO_ROOT / "deploy" / "huggingface"
    assert (target / "Dockerfile").exists()
    assert (target / "start_hf.sh").exists()
    assert (target / "space_entrypoint.py").exists()


def test_deploy_documents_the_authoritative_entrypoint_per_target() -> None:
    readme = (REPO_ROOT / "deploy" / "README.md").read_text(encoding="utf-8")
    for token in ("app.py", "Dockerfile", "gunicorn", "huggingface"):
        assert token in readme, f"deploy/README.md must document {token}"


def test_hf_space_entrypoint_still_resolves() -> None:
    """HF reads app_file from README front-matter; that file must exist at the root."""
    front_matter = (REPO_ROOT / "README.md").read_text(encoding="utf-8").split("---")[1]
    match = re.search(r"^app_file:\s*(\S+)", front_matter, re.MULTILINE)
    assert match, "README front-matter must declare app_file for HF Spaces"
    assert (REPO_ROOT / match.group(1)).exists()


def test_root_app_py_delegates_to_the_deploy_target() -> None:
    """Root app.py stays a thin shim; the HF logic lives under deploy/huggingface/."""
    text = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    assert "deploy" in text and "huggingface" in text
    assert len(text.splitlines()) < 40, "app.py must stay a shim, not a second entrypoint"


def test_no_duplicate_two_process_launcher_at_the_root() -> None:
    """start.sh and scripts/start_hf.sh were two divergent copies of one script (P1-16).

    Asserted against *tracked* state, not the filesystem. The old copy was
    gitignored and untracked, so a fresh clone never had it; a stale leftover in
    one developer's working tree is not a repository defect, and a filesystem
    assertion would make this test pass or fail by accident of local history.
    """
    import subprocess

    tracked = subprocess.run(
        ["git", "ls-files", "scripts/start_hf.sh", "start.sh"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    ).stdout.split()
    assert tracked == [], f"duplicate launcher still tracked: {tracked}"
    assert (REPO_ROOT / "deploy" / "huggingface" / "start_hf.sh").exists()


# ---------------------------------------------------------------------------
# SR-02 / D-04 — the loopback hop the per-IP limit depends on must be vouched for
# somewhere that actually runs. Nothing set MAO_TRUST_LOOPBACK_CLIENT_IP, so on the
# live Space `trusts_loopback_hop()` was False, `X-MAO-Forwarded-For` was never read,
# and every caller on earth shared the one `ip:127.0.0.1` bucket.
# ---------------------------------------------------------------------------

ENTRYPOINT = REPO_ROOT / "deploy" / "huggingface" / "space_entrypoint.py"


def test_the_space_entrypoint_vouches_for_its_own_loopback_hop() -> None:
    """`configure_environment` creates the hop, so it is what may vouch for it."""
    from mao.api.client_address import TRUST_LOOPBACK_ENV

    text = ENTRYPOINT.read_text(encoding="utf-8")
    assert TRUST_LOOPBACK_ENV in text, (
        f"{TRUST_LOOPBACK_ENV} is set nowhere, so the per-IP limit counts every caller as 127.0.0.1"
    )
    body = text.split("def configure_environment")[1].split("\ndef ")[0]
    assert f'os.environ.setdefault("{TRUST_LOOPBACK_ENV}", "1")' in body, (
        f"{TRUST_LOOPBACK_ENV} must be set by configure_environment, which is what creates the hop"
    )


def _runs_the_ui_in_the_api_process(dockerfile_text: str) -> bool:
    """True when the image's CMD is the single-process `streamlit run app.py`.

    That command is `app.py` -> `space_entrypoint.main()`, which starts FastAPI on a thread of
    the Streamlit process. Such an image *is* the loopback hop, so it may vouch for it; the
    Space branch's root Dockerfile does exactly that. Any other image only reaches the API over
    loopback and must not.
    """
    return bool(re.search(r'CMD\s*\[\s*"streamlit"\s*,\s*"run"\s*,\s*"app\.py"',
                          dockerfile_text))


@pytest.mark.parametrize("name", DOCKERFILES)
def test_only_an_image_that_creates_the_loopback_hop_may_trust_it(name: str) -> None:
    """An image that does not run the UI in the API's process may not vouch for a hop.

    Asserted on the CMD rather than on the file name, so it stays true on the publication
    lineages: on `publish/medmao-space-evals` the root `Dockerfile` IS the one-process Space
    image and sets MAO_TRUST_LOOPBACK_CLIENT_IP=1 legitimately, while on this branch the same
    path is the API-only gunicorn image and must not.
    """
    from mao.api.client_address import TRUST_LOOPBACK_ENV

    text = (REPO_ROOT / name).read_text(encoding="utf-8")
    if _runs_the_ui_in_the_api_process(text):
        return
    assert TRUST_LOOPBACK_ENV not in text, (
        f"{name} does not run the UI in the API's process, so it must not set "
        f"{TRUST_LOOPBACK_ENV}: a forwarded address would then be believed from any process "
        "that reaches the API over loopback"
    )


# ---------------------------------------------------------------------------
# SR-12 — deploy/README.md must say, per target, what installs what, and which
# publication branch carries which README front matter.
#
# Its dependency table still said `requirements.txt` was installed by "every
# target". After 10665b9 no image installs it: both Dockerfiles install a lock
# with `--require-hashes`, and the Space branch (`publish/medmao-space-evals`,
# `sdk: docker`) installs `requirements.lock.txt` from its hardened root
# Dockerfile. The GitHub lineage (`publish/medmao-evals`) is the only artifact
# that still carries `sdk: streamlit`, and no Space deploys it (OD-4).
# ---------------------------------------------------------------------------

DEPLOY_README = REPO_ROOT / "deploy" / "README.md"

_PIP_REQ_RE = re.compile(r"-r\s+(\S+)")


def _installed_requirement_files(dockerfile: Path) -> set[str]:
    """The requirement files a Dockerfile's `pip install` lines actually install."""
    found: set[str] = set()
    for line in _instructions(dockerfile):
        if "pip install" not in line:
            continue
        found.update(_PIP_REQ_RE.findall(line))
    return found


@pytest.mark.parametrize("name", DOCKERFILES)
def test_deploy_readme_names_the_requirement_file_each_image_installs(name: str) -> None:
    readme = DEPLOY_README.read_text(encoding="utf-8")
    installed = _installed_requirement_files(REPO_ROOT / name)
    assert installed, f"{name} installs no requirement file"
    for requirement in installed:
        assert f"`{requirement}`" in readme, (
            f"{name} installs {requirement}, which deploy/README.md never names"
        )


def test_deploy_readme_does_not_claim_requirements_txt_is_installed_by_every_target() -> None:
    readme = DEPLOY_README.read_text(encoding="utf-8")
    manifests = readme.split("## Dependency manifests", 1)
    assert len(manifests) == 2, "deploy/README.md must keep a Dependency manifests section"
    section = manifests[1]
    rows = [ln for ln in section.splitlines() if ln.startswith("| `requirements.txt`")]
    assert rows, "the dependency table must still have a `requirements.txt` row"
    assert "every target" not in rows[0].lower(), (
        "no target installs requirements.txt: both Dockerfiles install a lock with "
        "--require-hashes, and the Space branch's root Dockerfile installs requirements.lock.txt"
    )
    assert "--require-hashes" in section, (
        "the table must say how the locks are installed, not only that they are"
    )


def test_deploy_readme_names_the_three_release_artifacts_and_their_front_matter() -> None:
    readme = DEPLOY_README.read_text(encoding="utf-8")
    for token in (
        "publish/medmao-space-evals",   # the Space branch, the one that is deployed
        "publish/medmao-evals",         # the GitHub lineage, deployed by nothing
        "sdk: docker",                  # the Space branch's front matter
        "sdk: streamlit",               # the GitHub lineage's front matter
    ):
        assert token in readme, f"deploy/README.md must name {token}"


def test_deploy_readme_gives_the_space_the_port_its_front_matter_declares() -> None:
    """The deployed Space is `sdk: docker` with `app_port: 8501`, not an HF-managed 7860."""
    readme = DEPLOY_README.read_text(encoding="utf-8")
    live = [ln for ln in readme.splitlines() if "HuggingFace Space (live)" in ln]
    assert live, "deploy/README.md must still mark which target is live"
    assert "8501" in live[0], "the live Space serves app_port 8501"
    assert "7860" not in live[0], (
        "7860 is the Streamlit-SDK default, and no Space deploys the `sdk: streamlit` lineage"
    )


# ---------------------------------------------------------------------------
# MEDIUM-3 — the dependency-licence report must cover the whole locked set.
# It covered 202 of 203: `en-core-web-sm`, the one distribution fetched from
# outside PyPI, had no row, which is exactly the one a PyPI metadata read and
# an OSV query both miss.
# ---------------------------------------------------------------------------

LICENCE_REPORT = REPO_ROOT / "reports" / "dashboard" / "DEPENDENCY_LICENCES_312.md"

_LOCK_ENTRY_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?(?:==|\s+@\s+)")


def _canonical(name: str) -> str:
    """PEP 503 normalisation, so `en_core_web_sm` and `en-core-web-sm` are one name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _locked_distributions() -> set[str]:
    found = set()
    for line in LOCK.read_text(encoding="utf-8").splitlines():
        match = _LOCK_ENTRY_RE.match(line)
        if match:
            found.add(_canonical(match.group(1)))
    return found


def _reported_distributions() -> set[str]:
    table = LICENCE_REPORT.read_text(encoding="utf-8").split("## Every pinned distribution")
    assert len(table) == 2, "the licence report must keep its per-distribution table"
    found = set()
    for line in table[1].splitlines():
        if line.startswith("| ") and not line.startswith("| name"):
            found.add(_canonical(line.split("|")[1].strip()))
    return found


def test_the_dependency_licence_report_covers_every_locked_distribution() -> None:
    locked, reported = _locked_distributions(), _reported_distributions()
    assert locked, "no distribution parsed out of the lock - has its format changed?"
    assert not locked - reported, (
        f"in requirements.lock.txt but not in the licence report: {sorted(locked - reported)}"
    )
    assert not reported - locked, (
        f"in the licence report but not in the lock: {sorted(reported - locked)}"
    )


def test_the_report_names_the_one_distribution_no_vulnerability_feed_covers() -> None:
    text = LICENCE_REPORT.read_text(encoding="utf-8")
    assert "en-core-web-sm" in text
    assert "no OSV entry" in text, (
        "the spaCy model is not on PyPI, so an OSV query cannot cover it; the report must say so"
    )


def test_the_self_hosted_row_says_the_in_process_limiter_needs_one_worker() -> None:
    """MEDIUM-2: the root Dockerfile runs 2*CPU+1 workers, which multiplies every limit."""
    readme = DEPLOY_README.read_text(encoding="utf-8")
    row = [ln for ln in readme.splitlines() if "**Self-hosted API**" in ln]
    assert row, "deploy/README.md must still have a self-hosted row"
    assert "MAO_WORKERS=1" in row[0] and "Redis" in row[0], row[0]
