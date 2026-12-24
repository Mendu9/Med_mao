"""Environment record, loaded-module identity and process logging lockdown (protocol 1.2.8: Environment, Complete
pin set / S-3 loaded modules, Content-free diagnostics / W-7).
"""
from __future__ import annotations

import importlib.metadata as md
import logging
import os
import platform
import subprocess
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
PIN = "92ee54d4ec6744fa06aa8fe495ebed8056da5967"
REPRO_PREFIX = "scripts/w8_repro/"
_DISTRIBUTIONS = ("torch", "transformers", "tokenizers", "huggingface_hub", "safetensors", "numpy", "groq",
                  "qdrant-client", "httpx", "sentence-transformers", "pronto", "networkx")


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


def library_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in _DISTRIBUTIONS:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
    return out


def _graph_sha256() -> str | None:
    import hashlib

    from mao.rag.graph_builder import GRAPH_PATH

    path = Path(GRAPH_PATH)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def environment_record(*, torch_threads: int | None = None, cache_root: str | None = None,
                       capture_settings: Mapping[str, Any] | None = None, dtype: str = "float32"
                       ) -> dict[str, Any]:
    import mao.core.llm as llm

    return {
        "dtype": dtype, "graph_sha256": _graph_sha256(),
        "python": platform.python_version(), "platform": sys.platform, "libraries": library_versions(),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "unset"),
        "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "unset"),
        "MAO_DISABLE_GRAPH": os.environ.get("MAO_DISABLE_GRAPH", "unset"),
        "GROQ_LOG": os.environ.get("GROQ_LOG", "unset"),
        "langsmith_enabled": bool(llm._LANGSMITH_ENABLED),
        "torch_threads": torch_threads, "cache_root": cache_root,
        "capture_client": dict(capture_settings or {}),
        "historical": {"python": "3.10.10", "transformers": "4.57.1", "OMP_NUM_THREADS": "unset",
                       "torch_threads": 6},
    }


def environment_problems(record: Mapping[str, Any]) -> list[str]:
    """Settings that must hold before a model-bearing process (W-7, Local weight identity)."""
    problems = []
    if record.get("GROQ_LOG") not in ("unset", ""):
        problems.append("GROQ_LOG is set")
    if record.get("langsmith_enabled"):
        problems.append("LangSmith tracing is enabled (LANGSMITH_API_KEY present)")
    return problems


#: Loggers on the model-bearing call paths (N-8: also the vector store, the encoder, transformers and the runner).
LOCKED_LOGGERS = ("mao", "groq", "httpx", "httpcore", "qdrant_client", "sentence_transformers", "transformers",
                  "huggingface_hub", "urllib3", "scripts")


def lock_down_logging(content_free: logging.Handler | None = None) -> None:
    """No formatted log record is persisted or printed: propagation from the call-path loggers to other handlers is
    off, only the content-free handler may be attached to them, and (N-8) the root logger carries only a
    NullHandler and logging's last-resort stderr handler is disabled, so a record from any other logger is dropped
    instead of being formatted to stderr. No pinned module is changed: this is process configuration only."""
    for name in LOCKED_LOGGERS:
        lg = logging.getLogger(name)
        lg.propagate = False
        for h in list(lg.handlers):
            lg.removeHandler(h)
        # a NullHandler keeps logging's last-resort handler from printing formatted records to stderr
        lg.addHandler(content_free if content_free is not None else logging.NullHandler())
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    root.addHandler(logging.NullHandler())
    logging.lastResort = None  # type: ignore[assignment]


def loaded_repo_modules(modules: Iterable[Any] | None = None) -> dict[str, Path]:
    """In-repository modules loaded in this process: repo-relative posix path -> file."""
    out: dict[str, Path] = {}
    for module in list(modules if modules is not None else sys.modules.values()):
        path = getattr(module, "__file__", None)
        if not path or not Path(path).is_absolute():
            continue  # e.g. torch.classes / torch.ops carry relative pseudo-paths, never repository files
        p = Path(path).resolve()
        if not p.is_file():
            continue
        try:
            rel = p.relative_to(REPO).as_posix()
        except ValueError:
            continue
        if rel.endswith(".py") and not rel.startswith((".venv", "tests/")):
            out[rel] = p
    return out


def module_identity(files: Mapping[str, Path], *, repro_commit: str, pin: str = PIN) -> tuple[dict[str, Any],
                                                                                              list[str]]:
    """Record path, normalized git blob id and on-disk sha256; a module whose blob id differs from its pin is a
    problem (reproduction modules are pinned at ``repro_commit``). Line-ending-only differences are not."""
    import hashlib

    record: dict[str, Any] = {}
    problems: list[str] = []
    for rel, path in sorted(files.items()):
        try:
            blob = _git("hash-object", f"--path={rel}", str(path))
        except subprocess.CalledProcessError:
            problems.append(f"{rel}: cannot compute the blob id")
            continue
        pinned_at = repro_commit if rel.startswith(REPRO_PREFIX) else pin
        try:
            expected = _git("rev-parse", f"{pinned_at}:{rel}")
        except subprocess.CalledProcessError:
            expected = None
        record[rel] = {"blob": blob, "sha256_on_disk": hashlib.sha256(path.read_bytes()).hexdigest(),
                       "pinned_at": pinned_at, "expected_blob": expected}
        if blob != expected:
            problems.append(f"{rel}: blob {blob[:12]} != {pinned_at[:12]}:{(expected or 'missing')[:12]}")
    return record, problems


__all__ = ["PIN", "environment_problems", "environment_record", "library_versions", "loaded_repo_modules",
           "lock_down_logging", "module_identity"]
