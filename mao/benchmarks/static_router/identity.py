"""IDENT-1 identity strings (MAO-P2-GD@1.0.0), written at the data level.

W9 owns the canonical implementation (``mao/evallab/identity.py``); W8 does not
import it before the Join. This module formats and parses the same grammar so
every W8 artifact carries conformant identities, and it REFUSES a floating name
(a model without a pinned revision, a dataset or component without a digest).
``parse(format(x)) == x`` for every kind.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_HEX40 = r"[0-9a-f]{40}"
_SNAPSHOT = r"[A-Za-z0-9_.-]+:verified=\d{4}-\d{2}-\d{2}"
_REVISION = re.compile(rf"^(?:{_HEX40}|{_SNAPSHOT})$")
_ID = r"[A-Za-z0-9_.+-]+(?:/[A-Za-z0-9_.+-]+)*"
_SEMVER = r"\d+\.\d+\.\d+"
_KINDS = frozenset({
    "chunker", "embedding", "sparse", "fusion", "reranker", "ontology", "graph", "router",
    "extractor", "rewriter", "verifier", "policy", "package",
})

_MODEL = re.compile(rf"^model:(?P<provider>[a-z0-9_-]+)/(?P<model_id>{_ID})@(?P<revision>{_HEX40}|{_SNAPSHOT})$")
_COMPONENT = re.compile(
    rf"^component:(?P<kind>[a-z]+)/(?P<cid>[A-Za-z0-9_.+-]+)@(?P<version>{_SEMVER})#(?P<digest>[0-9a-f]{{12}})$"
)
_DATASET = re.compile(
    rf"^dataset:(?P<did>[A-Za-z0-9_.+-]+)@(?P<version>{_SEMVER})#(?P<digest>[0-9a-f]{{64}})(?:/(?P<split>[a-z_]+))?$"
)
_BENCHMARK = re.compile(r"^benchmark:(?P<bid>[A-Za-z0-9_.+-]+)#(?P<fp>[0-9a-f]{12,64})$")
_EXPERIMENT = re.compile(r"^exp:(?P<arena>[a-z0-9_-]+)/(?P<eid>[A-Za-z0-9_.+-]+)@(?P<n>[1-9]\d*)$")
_RUN = re.compile(r"^run:(?P<rid>run_(?:[0-9A-HJKMNP-TV-Z]{26}|[0-9a-f]{32}))$")
_DECISION = re.compile(r"^decision:(?P<rec>[A-Za-z0-9_.+-]+(?:/[A-Za-z0-9_.+-]+)*)$")


class IdentityError(ValueError):
    """A string is not an IDENT-1 identity, or names a floating (unpinned) artifact."""


@dataclass(frozen=True)
class ModelIdentity:
    provider: str
    model_id: str
    revision: str

    def format(self) -> str:
        return format_model(self.provider, self.model_id, self.revision)


def format_model(provider: str, model_id: str, revision: str) -> str:
    """``model:<provider>/<model_id>@<revision>``; a floating name is refused."""
    if not revision or not _REVISION.match(revision):
        raise IdentityError(
            f"floating model name refused: {provider}/{model_id} has no pinned revision "
            "(need a 40-hex commit or '<snapshot>:verified=YYYY-MM-DD')"
        )
    text = f"model:{provider}/{model_id}@{revision}"
    if not _MODEL.match(text):
        raise IdentityError(f"not an IDENT-1 model identity: {text!r}")
    return text


def parse_model(text: str) -> ModelIdentity:
    match = _MODEL.match(text)
    if not match:
        raise IdentityError(f"not an IDENT-1 model identity (or floating): {text!r}")
    return ModelIdentity(match["provider"], match["model_id"], match["revision"])


def format_component(kind: str, component_id: str, version: str, sha256: str) -> str:
    if kind not in _KINDS:
        raise IdentityError(f"unknown component kind {kind!r}")
    digest = sha256[:12]
    text = f"component:{kind}/{component_id}@{version}#{digest}"
    if not _COMPONENT.match(text):
        raise IdentityError(f"floating or malformed component identity refused: {text!r}")
    return text


def format_dataset(dataset_id: str, version: str, sha256: str, split: str | None = None) -> str:
    text = f"dataset:{dataset_id}@{version}#{sha256}" + (f"/{split}" if split else "")
    if not _DATASET.match(text):
        raise IdentityError(f"floating or malformed dataset identity refused: {text!r}")
    return text


def format_benchmark(benchmark_id: str, fingerprint: str) -> str:
    text = f"benchmark:{benchmark_id}#{fingerprint}"
    if not _BENCHMARK.match(text):
        raise IdentityError(f"malformed benchmark identity: {text!r}")
    return text


def format_experiment(arena: str, experiment_id: str, n: int) -> str:
    text = f"exp:{arena}/{experiment_id}@{n}"
    if not _EXPERIMENT.match(text):
        raise IdentityError(f"malformed experiment identity: {text!r}")
    return text


def format_run(run_id: str) -> str:
    text = f"run:{run_id}"
    if not _RUN.match(text):
        raise IdentityError(f"malformed run identity: {text!r}")
    return text


def format_decision(record_id: str) -> str:
    text = f"decision:{record_id}"
    if not _DECISION.match(text):
        raise IdentityError(f"malformed decision identity: {text!r}")
    return text


_ALL = (_MODEL, _COMPONENT, _DATASET, _BENCHMARK, _EXPERIMENT, _RUN, _DECISION)


def is_identity(text: str) -> bool:
    """True iff *text* is a well-formed, pinned IDENT-1 identity of any kind."""
    return any(p.match(text) for p in _ALL)


def kind_of(text: str) -> str:
    for name, pattern in zip(
        ("model", "component", "dataset", "benchmark", "experiment", "run", "decision"), _ALL, strict=True
    ):
        if pattern.match(text):
            return name
    raise IdentityError(f"not an IDENT-1 identity: {text!r}")


__all__ = [
    "IdentityError",
    "ModelIdentity",
    "format_benchmark",
    "format_component",
    "format_dataset",
    "format_decision",
    "format_experiment",
    "format_model",
    "format_run",
    "is_identity",
    "kind_of",
    "parse_model",
]
