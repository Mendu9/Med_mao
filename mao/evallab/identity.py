"""IDENT-1: the identity grammar every Group-D artifact writes (MAO-P2-GD@1.0.0, frozen).

Pure and stdlib-only. Every identity is a string of one of seven kinds, and for each kind
``parse(format(x)) == x``. A *floating* name - a model without a revision, a component without a
content digest, a dataset without its sha256 - is refused, because a result recorded against a
floating name cannot be reproduced: the thing it names can change underneath it.

::

    model:<provider>/<model_id>@<revision>
        revision = 40-hex commit | <snapshot token>:verified=YYYY-MM-DD (hosted, no immutable revision)
    component:<kind>/<component_id>@<semver>#<sha256-12>
    dataset:<dataset_id>@<version>#<sha256-64>[/<split>]
    benchmark:<benchmark_id>#<fingerprint>
    exp:<arena>/<experiment_id>@<n>
    run:<run_id>                         run_id = 'run_' + 26-char ULID, or 32 hex
    decision:<record_id>
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

COMPONENT_KINDS: frozenset[str] = frozenset({
    "chunker", "embedding", "sparse", "fusion", "reranker", "ontology", "graph", "router", "extractor",
    "rewriter", "verifier", "policy", "package",
})

_TOKEN = r"[A-Za-z0-9][A-Za-z0-9._-]*"
_HEX40 = re.compile(r"\A[0-9a-f]{40}\Z")
_SNAPSHOT = re.compile(r"\A(" + _TOKEN + r"):verified=(\d{4}-\d{2}-\d{2})\Z")
_SEMVER = r"(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)(?:-[0-9A-Za-z.-]+)?"

_MODEL = re.compile(r"\Amodel:([a-z0-9][a-z0-9_-]*)/(" + _TOKEN + r"(?:/" + _TOKEN + r")*)@([^@\s]+)\Z")
_COMPONENT = re.compile(r"\Acomponent:([a-z]+)/(" + _TOKEN + r")@(" + _SEMVER + r")#([0-9a-f]{12})\Z")
_DATASET = re.compile(r"\Adataset:(" + _TOKEN + r")@(" + _SEMVER + r")#([0-9a-f]{64})(?:/([a-z][a-z0-9_]*))?\Z")
_BENCHMARK = re.compile(r"\Abenchmark:(" + _TOKEN + r")#([0-9a-f]{12,64})\Z")
_EXPERIMENT = re.compile(r"\Aexp:([a-z0-9][a-z0-9_-]*)/(" + _TOKEN + r")@([1-9]\d*)\Z")
# RE-1 run ids are 'run_' + a 26-char ULID or 32 lowercase hex (MAO-P2-GD RE-1); a bare 32-hex id is the legacy W9
# form, kept readable and normalised to 'run_<hex>' by mao.observability.compat (owner ruling E-GD-1).
_RUN = re.compile(r"\Arun:(run_(?:[0-9A-HJKMNP-TV-Z]{26}|[0-9a-f]{32})|[0-9a-f]{32})\Z")
_DECISION = re.compile(r"\Adecision:(" + _TOKEN + r"(?:/" + _TOKEN + r")*)\Z")


class IdentityError(ValueError):
    """A string is not a well-formed IDENT-1 identity (floating, malformed, or of an unknown kind)."""


@dataclass(frozen=True)
class ModelIdentity:
    provider: str
    model_id: str
    revision: str

    kind = "model"

    def __post_init__(self) -> None:
        if not (_HEX40.match(self.revision) or _valid_snapshot(self.revision)):
            raise IdentityError(
                f"model revision {self.revision!r} is neither a 40-hex commit nor '<snapshot>:verified=YYYY-MM-DD'; "
                "a floating model name cannot be reproduced"
            )

    def format(self) -> str:
        return f"model:{self.provider}/{self.model_id}@{self.revision}"


@dataclass(frozen=True)
class ComponentIdentity:
    component_kind: str
    component_id: str
    version: str
    digest12: str

    kind = "component"

    def __post_init__(self) -> None:
        if self.component_kind not in COMPONENT_KINDS:
            raise IdentityError(f"component kind {self.component_kind!r} is not one of {sorted(COMPONENT_KINDS)}")

    def format(self) -> str:
        return f"component:{self.component_kind}/{self.component_id}@{self.version}#{self.digest12}"


@dataclass(frozen=True)
class DatasetIdentity:
    dataset_id: str
    version: str
    sha256: str
    split: str | None = None

    kind = "dataset"

    def format(self) -> str:
        base = f"dataset:{self.dataset_id}@{self.version}#{self.sha256}"
        return f"{base}/{self.split}" if self.split else base

    def with_split(self, split: str | None) -> DatasetIdentity:
        return parse_dataset(DatasetIdentity(self.dataset_id, self.version, self.sha256, split).format())


@dataclass(frozen=True)
class BenchmarkIdentity:
    benchmark_id: str
    fingerprint: str

    kind = "benchmark"

    def format(self) -> str:
        return f"benchmark:{self.benchmark_id}#{self.fingerprint}"


@dataclass(frozen=True)
class ExperimentIdentity:
    arena: str
    experiment_id: str
    n: int

    kind = "experiment"

    def format(self) -> str:
        return f"exp:{self.arena}/{self.experiment_id}@{self.n}"


@dataclass(frozen=True)
class RunIdentity:
    run_id: str

    kind = "run"

    def format(self) -> str:
        return f"run:{self.run_id}"


@dataclass(frozen=True)
class DecisionIdentity:
    record_id: str

    kind = "decision"

    def format(self) -> str:
        return f"decision:{self.record_id}"


Identity = (ModelIdentity | ComponentIdentity | DatasetIdentity | BenchmarkIdentity | ExperimentIdentity
            | RunIdentity | DecisionIdentity)


def _valid_snapshot(revision: str) -> bool:
    match = _SNAPSHOT.match(revision)
    if not match:
        return False
    try:
        date.fromisoformat(match.group(2))
    except ValueError:
        return False
    return True


def _require(pattern: re.Pattern[str], text: str, kind: str) -> re.Match[str]:
    if not isinstance(text, str):
        raise IdentityError(f"an identity is a string, got {type(text).__name__}")
    match = pattern.match(text)
    if not match:
        raise IdentityError(f"{text!r} is not a well-formed {kind} identity (IDENT-1)")
    return match


def parse_model(text: str) -> ModelIdentity:
    m = _require(_MODEL, text, "model")
    return ModelIdentity(m.group(1), m.group(2), m.group(3))


def parse_component(text: str) -> ComponentIdentity:
    m = _require(_COMPONENT, text, "component")
    return ComponentIdentity(m.group(1), m.group(2), m.group(3), m.group(4))


def parse_dataset(text: str) -> DatasetIdentity:
    m = _require(_DATASET, text, "dataset")
    return DatasetIdentity(m.group(1), m.group(2), m.group(3), m.group(4))


def parse_benchmark(text: str) -> BenchmarkIdentity:
    m = _require(_BENCHMARK, text, "benchmark")
    return BenchmarkIdentity(m.group(1), m.group(2))


def parse_experiment(text: str) -> ExperimentIdentity:
    m = _require(_EXPERIMENT, text, "experiment")
    return ExperimentIdentity(m.group(1), m.group(2), int(m.group(3)))


def parse_run(text: str) -> RunIdentity:
    m = _require(_RUN, text, "run")
    return RunIdentity(m.group(1))


def parse_decision(text: str) -> DecisionIdentity:
    m = _require(_DECISION, text, "decision")
    return DecisionIdentity(m.group(1))


_PARSERS: dict[str, Callable[[str], Identity]] = {
    "model": parse_model, "component": parse_component, "dataset": parse_dataset, "benchmark": parse_benchmark,
    "exp": parse_experiment, "run": parse_run, "decision": parse_decision,
}


def parse(text: str) -> Identity:
    """Parse any IDENT-1 string, or raise :class:`IdentityError` (floating names included)."""
    if not isinstance(text, str) or ":" not in text:
        raise IdentityError(f"{text!r} carries no IDENT-1 kind prefix")
    prefix = text.split(":", 1)[0]
    parser = _PARSERS.get(prefix)
    if parser is None:
        raise IdentityError(f"unknown identity kind {prefix!r}; IDENT-1 kinds are {sorted(_PARSERS)}")
    return parser(text)


def format_identity(identity: Identity) -> str:
    """The canonical string of *identity*; ``parse(format_identity(x)) == x`` for every kind."""
    text = identity.format()
    if parse(text) != identity:  # pragma: no cover - a dataclass/grammar mismatch is a bug here
        raise IdentityError(f"{identity!r} does not round-trip through IDENT-1")
    return text


def is_identity(text: object) -> bool:
    try:
        parse(text)  # type: ignore[arg-type]
    except IdentityError:
        return False
    return True


def package_identity(version: str, digest: str) -> str:
    """The retrieval package as a component identity (``component:package/mao-retrieval@1.0.0#b00a8ef71ab0``)."""
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise IdentityError("a package digest is 64 lowercase hex")
    return format_identity(ComponentIdentity("package", "mao-retrieval", version, digest[:12]))


PROMOTED_PACKAGE_DIGEST = "b00a8ef71ab0de664b2aab0c49f6d9e6d0ee3e8fdb7986207d55429f62f5af25"
PROMOTED_PACKAGE = "component:package/mao-retrieval@1.0.0#b00a8ef71ab0"

__all__ = [
    "COMPONENT_KINDS",
    "PROMOTED_PACKAGE",
    "PROMOTED_PACKAGE_DIGEST",
    "BenchmarkIdentity",
    "ComponentIdentity",
    "DatasetIdentity",
    "DecisionIdentity",
    "ExperimentIdentity",
    "Identity",
    "IdentityError",
    "ModelIdentity",
    "RunIdentity",
    "format_identity",
    "is_identity",
    "package_identity",
    "parse",
    "parse_benchmark",
    "parse_component",
    "parse_dataset",
    "parse_decision",
    "parse_experiment",
    "parse_model",
    "parse_run",
]
