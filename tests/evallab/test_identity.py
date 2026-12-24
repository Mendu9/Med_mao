"""IDENT-1: round-trip for every kind; floating names and malformed digests refused."""
from __future__ import annotations

import pytest

from mao.evallab import identity as ident

HEX40 = "0123456789abcdef0123456789abcdef01234567"
HEX64 = "435b668f634a27e2e23facb957a560d4ad957c79eaf54aeafacfa9063a770811"

VALID = [
    f"model:hf/BAAI/bge-reranker-v2-m3@{HEX40}",
    "model:groq/llama-3.3-70b-versatile@snap-2026-09:verified=2026-09-27",
    "component:package/mao-retrieval@1.0.0#b00a8ef71ab0",
    "component:reranker/medcpt-cross-encoder@0.1.0-rc.1#0123456789ab",
    "component:policy/w7s1-s_rel@1.0.0#aaaaaaaaaaaa",
    f"dataset:w7s1-evalset@1.0.0#{HEX64}",
    f"dataset:w7s1-evalset@1.0.0#{HEX64}/held_out",
    "benchmark:benchmark_v1#a03356c6a03356c6",
    "exp:retrieval/r_rerank@1",
    "exp:graph-rag/w7s1.arm-c@12",
    "run:0123456789abcdef0123456789abcdef",
    "run:run_01J8ZQ4Y7M3N5P6Q7R8S9T0V1W",
    "decision:w7s1/S1-E1",
    "decision:w6/C1-fusion",
]

INVALID = [
    "model:hf/BAAI/bge-reranker-v2-m3",  # floating: no revision
    "model:hf/BAAI/bge-reranker-v2-m3@main",  # floating branch name
    "model:hf/x@0123456789ABCDEF0123456789abcdef01234567",  # uppercase hex
    "model:groq/llama@snap:verified=2026-13-40",  # impossible date
    "component:package/mao-retrieval@1.0.0",  # floating: no digest
    "component:package/mao-retrieval@1.0#b00a8ef71ab0",  # not semver
    "component:package/mao-retrieval@1.0.0#b00a8ef71ab",  # 11 hex
    "component:widget/x@1.0.0#b00a8ef71ab0",  # unknown kind
    "dataset:w7s1-evalset@1.0.0",  # floating
    f"dataset:w7s1-evalset@1.0.0#{HEX64[:63]}",  # short digest
    f"dataset:w7s1-evalset@1.0.0#{HEX64}/Held-Out",  # split not a token
    "benchmark:benchmark_v1",  # no fingerprint
    "exp:retrieval/r_rerank@0",  # n starts at 1
    "exp:retrieval/r_rerank",
    "run:abc",
    "run:run_01J8ZQ4Y7M3N5P6Q7R8S9T0V1U",  # 'U' is not Crockford
    "decision:",
    "thing:x",
    "no-prefix",
]


@pytest.mark.parametrize("text", VALID)
def test_round_trip(text: str) -> None:
    parsed = ident.parse(text)
    assert ident.format_identity(parsed) == text
    assert ident.parse(ident.format_identity(parsed)) == parsed


@pytest.mark.parametrize("text", INVALID)
def test_refused(text: str) -> None:
    with pytest.raises(ident.IdentityError):
        ident.parse(text)
    assert not ident.is_identity(text)


def test_every_kind_is_covered() -> None:
    kinds = {type(ident.parse(t)).kind for t in VALID}
    assert kinds == {"model", "component", "dataset", "benchmark", "experiment", "run", "decision"}


def test_dataclass_construction_refuses_floating_model() -> None:
    with pytest.raises(ident.IdentityError):
        ident.ModelIdentity("hf", "x/y", "latest")


def test_promoted_package_identity() -> None:
    assert ident.package_identity("1.0.0", ident.PROMOTED_PACKAGE_DIGEST) == ident.PROMOTED_PACKAGE
    with pytest.raises(ident.IdentityError):
        ident.package_identity("1.0.0", "b00a8ef7")


def test_with_split_round_trips() -> None:
    base = ident.parse_dataset(f"dataset:w9-evalset@1.0.0#{HEX64}")
    assert base.with_split("tuning").format().endswith("/tuning")
    assert base.with_split(None) == base


def test_identity_module_is_stdlib_only() -> None:
    import ast
    from pathlib import Path

    tree = ast.parse(Path(ident.__file__).read_text(encoding="utf-8"))
    imported = {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    imported |= {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert imported <= {"__future__", "re", "collections", "dataclasses", "datetime"}
