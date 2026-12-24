"""RE-1: the canonical Run / Stage / Event contract (``mao.observability.run_event/1.0.0``).

The specification is frozen in MAO-P2-GD@1.0.0 (``frozen_interfaces.new_specified_here.RE-1``);
this module transcribes it and nothing else. Every name here - the header fields, the event
fields, the closed event vocabulary and each event's attribute keys - is the frozen spelling.
Adding, renaming or re-typing one is a change to a frozen interface and needs a successor
contract, not an edit here. ``tests/observability/re1_frozen_spec.json`` holds an independent
transcription and a test compares the two.

Content rule (01_ARCHITECTURE "Trace / Experience Metadata", 00_RULES Persistence): an attribute
string is either a *token* (``[A-Za-z0-9_.:@/+-]{1,200}``) or an IDENT-1 identity string. Free
text cannot be written: :func:`check_attr_value` raises before a value reaches a file.

IDENT-1 is implemented by W9 (``mao/evallab/identity.py``). Group-D waves conform to it at the
data level and do not import it before the Join, so :func:`is_ident1` below is a *recogniser*
for the frozen grammar - it answers "may this string be written" - not the authoritative parser.

Stdlib only: this module is imported on the request path.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

SCHEMA_ID = "mao.observability.run_event/1.0.0"


class RunEventError(ValueError):
    """A header, event or run does not conform to RE-1, or would carry content."""


# ---------------------------------------------------------------------------
# The frozen field lists
# ---------------------------------------------------------------------------

RUN_KINDS: frozenset[str] = frozenset({"request", "benchmark", "experiment", "evaluation", "replay"})

HEADER_REQUIRED: tuple[str, ...] = (
    "schema", "run_id", "kind", "workflow", "started_at", "code", "environment", "identities",
)
HEADER_OPTIONAL: tuple[str, ...] = ("parent_run_id", "contract_ref", "experiment_id")
HEADER_FIELDS: frozenset[str] = frozenset(HEADER_REQUIRED + HEADER_OPTIONAL)

CODE_FIELDS: tuple[str, ...] = ("git_sha", "dirty")
ENVIRONMENT_FIELDS: tuple[str, ...] = (
    "device", "omp_num_threads", "torch_num_threads", "python", "platform", "host_class",
)
DEVICES: frozenset[str] = frozenset({"cpu", "cuda"})

EVENT_REQUIRED: tuple[str, ...] = ("run_id", "seq", "ts", "type")
EVENT_OPTIONAL: tuple[str, ...] = ("stage_id", "attrs")
EVENT_FIELDS: frozenset[str] = frozenset(EVENT_REQUIRED + EVENT_OPTIONAL)

#: The closed vocabulary, in the frozen order, with each type's attribute keys as the contract
#: lists them. A key marked ``?`` in the contract is in :data:`OPTIONAL_MARKED_ATTRS`. For
#: ``expansion.applied`` the contract lists ``n_terms|n_entities|n_nodes, contribution counts``;
#: contribution counts are admitted as further ``n_<token>`` integer keys
#: (:data:`COUNT_KEY_PATTERN_TYPES`).
EVENT_ATTRS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "run.started": (),
    "route.selected": ("route", "router_id", "deterministic", "escalated"),
    "rewrite.produced": ("rewrite_kind", "n_variants", "rewriter_id"),
    "model.called": ("role", "model", "input_tokens", "output_tokens", "latency_ms", "ttft_ms", "cost_usd",
                     "structured_ok", "truncated", "attempt"),
    "tool.called": ("tool_id", "ok", "latency_ms"),
    "retrieval.started": ("package", "retriever_id", "k"),
    "retrieval.completed": ("retriever_id", "n_results", "latency_ms", "results"),
    "fusion.completed": ("fusion_id", "n_results", "results"),
    "expansion.applied": ("kind", "n_terms", "n_entities", "n_nodes"),
    "rerank.completed": ("reranker_id", "results"),
    "evidence.selected": ("n_items", "evidence_ids", "doc_ids", "sources"),
    "cache.hit": (),
    "cache.miss": (),
    "retry": ("failure_class", "attempt", "target"),
    "fallback": ("from", "to", "reason_token"),
    "repair": ("failure_class", "authority", "scope"),
    "verification.completed": ("verifier_id", "level", "passed"),
    "checkpoint.written": ("unit_id", "replay_key"),
    "cost.updated": ("cost_usd_total", "input_tokens_total", "output_tokens_total"),
    "run.completed": ("terminal_state", "latency_ms"),
    "run.failed": ("failure_class", "reason_token"),
    "run.cancelled": (),
})
EVENT_TYPES: tuple[str, ...] = tuple(EVENT_ATTRS)
OPTIONAL_MARKED_ATTRS: Mapping[str, frozenset[str]] = MappingProxyType({
    "model.called": frozenset({"ttft_ms"}),
})
COUNT_KEY_PATTERN_TYPES: frozenset[str] = frozenset({"expansion.applied"})
_COUNT_KEY = re.compile(r"\An_[a-z0-9_]{1,60}\Z")

#: The record shapes inside a ``results`` list, per event type (``?`` = optional in the contract).
RESULT_FIELDS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "retrieval.completed": ("doc_id", "chunk_id", "rank", "raw_score", "score_scale"),
    "fusion.completed": ("doc_id", "fused_rank", "fused_score", "leg_ranks"),
    "rerank.completed": ("doc_id", "rank", "score"),
})
RESULT_OPTIONAL_MARKED: Mapping[str, frozenset[str]] = MappingProxyType({
    "retrieval.completed": frozenset({"chunk_id"}),
})

TERMINAL_STATES: frozenset[str] = frozenset({"SUCCEEDED", "FAILED", "CANCELLED", "NEEDS_HUMAN"})
TERMINAL_EVENTS: frozenset[str] = frozenset({"run.completed", "run.failed", "run.cancelled"})
FAILURE_CLASSES: frozenset[str] = frozenset(f"F{i}" for i in range(1, 13))
EXPANSION_KINDS: frozenset[str] = frozenset({"ontology", "entity", "graph"})

# ---------------------------------------------------------------------------
# W10 interpretation of the attribute lists (recorded in reports/w10/DECISIONS.md, W10-D2)
# ---------------------------------------------------------------------------
#
# The contract lists each event's attribute keys and marks two optional (``ttft_ms?``,
# ``chunk_id?``). Read literally, every unmarked key would be mandatory - and then no source that
# does not record a key (a historical checkpoint has ranks but no fused scores; a hosted model has
# no IDENT-1 revision) could emit the event at all, and the record would be silent exactly where
# it should show what it knows. The listed keys are therefore enforced as the CLOSED set of
# permitted keys (no other key can be written), and a minimal identifying core is required.
REQUIRED_CORE_ATTRS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "route.selected": ("route",),
    "rewrite.produced": ("rewrite_kind", "n_variants"),
    "model.called": ("role",),
    "tool.called": ("tool_id", "ok"),
    "retrieval.started": ("retriever_id",),
    "retrieval.completed": ("retriever_id", "n_results"),
    "fusion.completed": ("fusion_id", "n_results"),
    "expansion.applied": ("kind",),
    "rerank.completed": ("reranker_id", "results"),
    "evidence.selected": ("n_items",),
    "retry": ("failure_class", "attempt"),
    "fallback": ("from", "to", "reason_token"),
    "repair": ("failure_class", "authority", "scope"),
    "verification.completed": ("verifier_id", "level", "passed"),
    "checkpoint.written": ("unit_id",),
    "cost.updated": ("cost_usd_total", "input_tokens_total", "output_tokens_total"),
    "run.completed": ("terminal_state", "latency_ms"),
    "run.failed": ("failure_class", "reason_token"),
})
RESULT_REQUIRED_CORE: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "retrieval.completed": ("doc_id", "rank"),
    "fusion.completed": ("doc_id", "fused_rank"),
    "rerank.completed": ("doc_id", "rank"),
})

# ---------------------------------------------------------------------------
# Tokens, identities and timestamps
# ---------------------------------------------------------------------------

TOKEN_PATTERN = r"[A-Za-z0-9_.:@/+-]{1,200}"
_TOKEN = re.compile(rf"\A{TOKEN_PATTERN}\Z")
_HEX40 = re.compile(r"\A[0-9a-f]{40}\Z")
_RUN_ID = re.compile(r"\Arun_(?:[0-9A-HJKMNP-TV-Z]{26}|[0-9a-f]{32})\Z")
_RFC3339_UTC = re.compile(r"\A\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,9})?(?:Z|\+00:00)\Z")
_PYTHON_VERSION = re.compile(r"\A\d+\.\d+\.\d+\Z")
_CONTRACT_REF = re.compile(r"\A[A-Za-z0-9_.:/+-]{1,120}@[A-Za-z0-9_.+-]{1,40}\Z")

_SEG = r"[A-Za-z0-9_.+-]{1,120}"
_SEMVER = r"\d+\.\d+\.\d+(?:-[0-9A-Za-z.]+)?"
_COMPONENT_KINDS = (
    "chunker|embedding|sparse|fusion|reranker|ontology|graph|router|extractor|rewriter|verifier|policy|package"
)
#: The IDENT-1 grammar of MAO-P2-GD, one alternative per identity kind. A floating name (no
#: revision, digest or fingerprint) matches none of them.
_IDENT1 = re.compile(
    r"\A(?:"
    rf"model:{_SEG}/(?:{_SEG}/)*{_SEG}@(?:[0-9a-f]{{40}}|{_SEG}:verified=\d{{4}}-\d{{2}}-\d{{2}})"
    rf"|component:(?:{_COMPONENT_KINDS})/{_SEG}@{_SEMVER}#[0-9a-f]{{12}}"
    rf"|dataset:{_SEG}@{_SEG}#[0-9a-f]{{64}}(?:/{_SEG})?"
    rf"|benchmark:{_SEG}#[0-9a-f]{{64}}"
    rf"|exp:{_SEG}/{_SEG}@\d+"
    r"|run:run_(?:[0-9A-HJKMNP-TV-Z]{26}|[0-9a-f]{32})"
    rf"|decision:{_SEG}(?:/{_SEG})*"
    r")\Z"
)

#: Attribute keys that name content. Refused on every run kind whatever their value: the content
#: rule is about what a key MEANS as much as what its value looks like.
CONTENT_KEYS: frozenset[str] = frozenset({
    "query", "query_text", "text", "passage", "passages", "answer", "answer_text", "rewrite",
    "rewrite_text", "content", "prompt", "message", "messages", "patient", "note", "snippet", "title",
    "claim", "quote", "sentence",
})
#: Keys admitted on benchmark / evaluation runs only (a benchmark query id is a hash of the query).
BENCHMARK_ONLY_KEYS: frozenset[str] = frozenset({"question_id", "query_id"})
_BARE_DIGEST = re.compile(r"\A[0-9a-fA-F]{32,}\Z")


def is_token(value: object) -> bool:
    return isinstance(value, str) and bool(_TOKEN.match(value))


def is_ident1(value: object) -> bool:
    """Whether *value* is an IDENT-1 identity string of the frozen grammar."""
    return isinstance(value, str) and len(value) <= 400 and bool(_IDENT1.match(value))


def is_run_id(value: object) -> bool:
    return isinstance(value, str) and bool(_RUN_ID.match(value))


def is_rfc3339_utc(value: object) -> bool:
    return isinstance(value, str) and bool(_RFC3339_UTC.match(value))


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def check_string(value: str, where: str, *, request: bool) -> None:
    """Refuse a string that is neither a token nor IDENT-1; on request runs, refuse a bare digest too."""
    if not (is_token(value) or is_ident1(value)):
        raise RunEventError(
            f"{where}: {value[:40]!r} is neither a token nor an IDENT-1 identity; free text cannot be written"
        )
    if request and _BARE_DIGEST.match(value):
        raise RunEventError(
            f"{where}: a bare hex digest on a request run could be a hash of content, which the content rule forbids"
        )


def _check_scalar(value: object, where: str, *, request: bool) -> None:
    if isinstance(value, bool) or _is_number(value):
        if isinstance(value, float) and value != value:  # NaN is not canonical JSON
            raise RunEventError(f"{where}: NaN cannot be written")
        return
    if isinstance(value, str):
        check_string(value, where, request=request)
        return
    raise RunEventError(f"{where}: {type(value).__name__} is not an RE-1 attribute value")


def _check_key(key: object, where: str, *, request: bool) -> None:
    if not is_token(key):
        raise RunEventError(f"{where}: attribute key {key!r} is not a token")
    assert isinstance(key, str)
    if key.lower() in CONTENT_KEYS:
        raise RunEventError(f"{where}: attribute key {key!r} names content; the content rule refuses it")
    if request and key in BENCHMARK_ONLY_KEYS:
        raise RunEventError(f"{where}: {key!r} is a benchmark/evaluation identifier, not written on request runs")


def _check_result(event_type: str, entry: object, where: str, *, request: bool) -> None:
    if not isinstance(entry, Mapping):
        raise RunEventError(f"{where}: a {event_type} result is a record, got {type(entry).__name__}")
    allowed = RESULT_FIELDS[event_type]
    unknown = sorted(str(k) for k in entry if k not in allowed)
    if unknown:
        raise RunEventError(f"{where}: {event_type} results carry only {list(allowed)}, not {unknown}")
    missing = [k for k in RESULT_REQUIRED_CORE[event_type] if k not in entry]
    if missing:
        raise RunEventError(f"{where}: {event_type} result is missing {missing}")
    for key, value in entry.items():
        if key == "leg_ranks":
            if not isinstance(value, Mapping):
                raise RunEventError(f"{where}.leg_ranks: a map of leg -> rank")
            for leg, rank in value.items():
                _check_key(leg, f"{where}.leg_ranks", request=request)
                if not _is_int(rank):
                    raise RunEventError(f"{where}.leg_ranks[{leg}]: a rank is an int")
            continue
        _check_scalar(value, f"{where}.{key}", request=request)
    for rank_key in ("rank", "fused_rank"):
        if rank_key in entry and (not _is_int(entry[rank_key]) or entry[rank_key] < 1):
            raise RunEventError(f"{where}.{rank_key}: a rank is an int from 1")


def check_attrs(event_type: str, attrs: Mapping[str, Any], *, request: bool, where: str = "attrs") -> None:
    """Refuse attributes that are not RE-1: an unknown or content key, a non-token string, a bad shape."""
    if not isinstance(attrs, Mapping):
        raise RunEventError(f"{where}: attrs is a map")
    permitted = set(EVENT_ATTRS[event_type])
    for key, value in attrs.items():
        _check_key(key, where, request=request)
        if key not in permitted and not (
            event_type in COUNT_KEY_PATTERN_TYPES and _COUNT_KEY.match(key) and _is_int(value)
        ):
            raise RunEventError(
                f"{where}: {event_type} carries only {sorted(permitted)}; {key!r} is not an RE-1 attribute"
            )
        if key == "results":
            if event_type not in RESULT_FIELDS or not isinstance(value, list):
                raise RunEventError(f"{where}.results: a list of result records on {sorted(RESULT_FIELDS)}")
            for i, entry in enumerate(value):
                _check_result(event_type, entry, f"{where}.results[{i}]", request=request)
            continue
        if isinstance(value, list):
            for i, item in enumerate(value):
                _check_scalar(item, f"{where}.{key}[{i}]", request=request)
            continue
        _check_scalar(value, f"{where}.{key}", request=request)
    missing = [k for k in REQUIRED_CORE_ATTRS.get(event_type, ()) if k not in attrs]
    if missing:
        raise RunEventError(f"{where}: {event_type} requires {missing}")
    _check_typed(event_type, attrs, where)


def _check_typed(event_type: str, attrs: Mapping[str, Any], where: str) -> None:
    """The few attributes whose type or value set the contract states."""
    for key in ("deterministic", "escalated", "structured_ok", "truncated", "ok", "passed"):
        if key in attrs and not isinstance(attrs[key], bool):
            raise RunEventError(f"{where}.{key}: a bool")
    for key in ("n_variants", "input_tokens", "output_tokens", "attempt", "k", "n_results", "n_items",
                "input_tokens_total", "output_tokens_total"):
        if key in attrs and (not _is_int(attrs[key]) or attrs[key] < 0):
            raise RunEventError(f"{where}.{key}: a non-negative int")
    for key in ("latency_ms", "ttft_ms", "cost_usd", "cost_usd_total"):
        if key in attrs and (not _is_number(attrs[key]) or attrs[key] < 0):
            raise RunEventError(f"{where}.{key}: a non-negative number")
    if "failure_class" in attrs and attrs["failure_class"] not in FAILURE_CLASSES:
        raise RunEventError(f"{where}.failure_class: one of F1-F12, got {attrs['failure_class']!r}")
    if event_type == "run.completed" and attrs.get("terminal_state") not in TERMINAL_STATES:
        raise RunEventError(f"{where}.terminal_state: one of {sorted(TERMINAL_STATES)}")
    if event_type == "expansion.applied" and attrs.get("kind") not in EXPANSION_KINDS:
        raise RunEventError(f"{where}.kind: one of {sorted(EXPANSION_KINDS)}")
    for key in ("model", "router_id", "package"):
        if key in attrs and not is_ident1(attrs[key]):
            raise RunEventError(f"{where}.{key}: an IDENT-1 identity string (a floating name is refused)")


# ---------------------------------------------------------------------------
# Header and event values
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunHeader:
    """Line 1 of a run file. Construct, then :meth:`as_dict` - the dict is what is validated and written."""

    run_id: str
    kind: str
    workflow: str
    started_at: str
    code: Mapping[str, Any]
    environment: Mapping[str, Any]
    identities: Mapping[str, Any]
    parent_run_id: str | None = None
    contract_ref: str | None = None
    experiment_id: str | None = None
    schema: str = SCHEMA_ID

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema": self.schema,
            "run_id": self.run_id,
            "kind": self.kind,
            "workflow": self.workflow,
            "started_at": self.started_at,
            "code": dict(self.code),
            "environment": dict(self.environment),
            "identities": {k: (list(v) if isinstance(v, (list, tuple)) else v) for k, v in self.identities.items()},
        }
        for name in HEADER_OPTIONAL:
            value = getattr(self, name)
            if value is not None:
                out[name] = value
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RunHeader:
        return cls(**{k: data[k] for k in HEADER_FIELDS if k in data})


@dataclass(frozen=True)
class Event:
    run_id: str
    seq: int
    ts: str
    type: str
    stage_id: str | None = None
    attrs: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"run_id": self.run_id, "seq": self.seq, "ts": self.ts, "type": self.type}
        if self.stage_id is not None:
            out["stage_id"] = self.stage_id
        if self.attrs:
            out["attrs"] = dict(self.attrs)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Event:
        return cls(
            run_id=data["run_id"], seq=data["seq"], ts=data["ts"], type=data["type"],
            stage_id=data.get("stage_id"), attrs=dict(data.get("attrs") or {}),
        )


@dataclass(frozen=True)
class Run:
    """A validated run: its header and its events in seq order."""

    header: RunHeader
    events: tuple[Event, ...]

    @property
    def run_id(self) -> str:
        return self.header.run_id


__all__ = [
    "CONTENT_KEYS",
    "EVENT_ATTRS",
    "EVENT_FIELDS",
    "EVENT_REQUIRED",
    "EVENT_TYPES",
    "HEADER_FIELDS",
    "HEADER_REQUIRED",
    "RESULT_FIELDS",
    "RUN_KINDS",
    "SCHEMA_ID",
    "TERMINAL_EVENTS",
    "TERMINAL_STATES",
    "TOKEN_PATTERN",
    "Event",
    "Run",
    "RunEventError",
    "RunHeader",
    "check_attrs",
    "check_string",
    "is_ident1",
    "is_rfc3339_utc",
    "is_run_id",
    "is_token",
]
