"""RE-1 validation: a header, an event, and a whole run, each refused unless it conforms.

The writer calls these before anything reaches a file, and the reader calls them on everything
it loads, so a run file that does not validate can be neither produced nor consumed. Every
refusal is a :class:`~mao.observability.run_event.RunEventError` naming what is wrong.

W7-R5: the header's ``environment`` must carry both thread counts. ``omp_num_threads`` is the
``OMP_NUM_THREADS`` setting as a string (``"unset"`` when the variable is not set);
``torch_num_threads`` is ``torch.get_num_threads()`` when torch is loaded in the process. torch
never reports fewer than one thread, so ``0`` is reserved for "torch not loaded" (W10-D3: the
contract gives the reason no field of its own, and the sentinel is unambiguous). A run of a kind
that measures (benchmark, experiment, evaluation, replay) must have torch's count pinned, because
S1 requires the thread count of anything whose numbers are compared.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from mao.observability.run_event import (
    CODE_FIELDS,
    DEVICES,
    ENVIRONMENT_FIELDS,
    EVENT_FIELDS,
    EVENT_REQUIRED,
    HEADER_FIELDS,
    HEADER_REQUIRED,
    RUN_KINDS,
    SCHEMA_ID,
    TERMINAL_EVENTS,
    Event,
    Run,
    RunEventError,
    RunHeader,
    _CONTRACT_REF,
    _HEX40,
    _PYTHON_VERSION,
    check_string,
    is_ident1,
    is_rfc3339_utc,
    is_run_id,
    is_token,
)
from mao.observability.run_event_1_1 import check_event_attrs, is_new_event, vocabulary_for

#: Kinds whose numbers are compared across runs; S1 requires their thread counts pinned.
MEASURING_KINDS: frozenset[str] = frozenset({"benchmark", "experiment", "evaluation", "replay"})


def _require_token(value: object, where: str) -> None:
    if not is_token(value):
        raise RunEventError(f"{where}: {value!r} is not a token")


def _withheld(value: object) -> str:
    return "a value that is not repeated here"


def validate_environment(environment: object, *, kind: str) -> None:
    if not isinstance(environment, Mapping):
        raise RunEventError("environment is a map")
    missing = [k for k in ENVIRONMENT_FIELDS if k not in environment]
    if missing:
        raise RunEventError(
            f"environment is missing {missing}; W7-R5 requires the thread counts on every run header"
        )
    unknown = sorted(str(k) for k in environment if k not in ENVIRONMENT_FIELDS)
    if unknown:
        raise RunEventError(f"environment carries {unknown}, which RE-1 does not define")
    if environment["device"] not in DEVICES:
        raise RunEventError(f"environment.device must be one of {sorted(DEVICES)}")
    omp = environment["omp_num_threads"]
    if not isinstance(omp, str) or not is_token(omp):
        raise RunEventError("environment.omp_num_threads is the OMP_NUM_THREADS setting as a string ('unset' if unset)")
    torch_threads = environment["torch_num_threads"]
    if not isinstance(torch_threads, int) or isinstance(torch_threads, bool) or torch_threads < 0:
        raise RunEventError("environment.torch_num_threads is an int (0 only when torch is not loaded)")
    if kind in MEASURING_KINDS and torch_threads < 1:
        raise RunEventError(
            f"a {kind} run must record torch's pinned thread count; 0 (torch not loaded) is admitted on "
            "request runs only"
        )
    python = environment["python"]
    if not isinstance(python, str) or not _PYTHON_VERSION.match(python):
        raise RunEventError("environment.python is 'x.y.z'")
    _require_token(environment["platform"], "environment.platform")
    _require_token(environment["host_class"], "environment.host_class")


def validate_identities(identities: object) -> None:
    if not isinstance(identities, Mapping):
        raise RunEventError("identities is a map of IDENT-1 identity strings")
    for key, value in identities.items():
        _require_token(key, "identities key")
        values = value if isinstance(value, list) else [value]
        for item in values:
            if not is_ident1(item):
                raise RunEventError(
                    f"identities.{key}: {str(item)[:60]!r} is not an IDENT-1 identity (a floating name is refused)"
                )


def validate_header(header: Mapping[str, Any]) -> RunHeader:
    """Refuse a header that is not RE-1; return it as a :class:`RunHeader`."""
    if not isinstance(header, Mapping):
        raise RunEventError("the header is a JSON object")
    missing = [k for k in HEADER_REQUIRED if k not in header]
    if missing:
        raise RunEventError(f"the header is missing {missing}")
    unknown = sorted(str(k) for k in header if k not in HEADER_FIELDS)
    if unknown:
        raise RunEventError(f"the header carries {unknown}, which RE-1 does not define")
    vocabulary_for(header["schema"])            # refuses any id but 1.0.0 and 1.1.0
    if not is_run_id(header["run_id"]):
        raise RunEventError("run_id is 'run_' + a 26-char ULID or 32 lowercase hex")
    kind = header["kind"]
    if kind not in RUN_KINDS:
        raise RunEventError(f"kind must be one of {sorted(RUN_KINDS)}, got {kind!r}")
    _require_token(header["workflow"], "workflow")
    if not is_rfc3339_utc(header["started_at"]):
        raise RunEventError("started_at is RFC 3339 UTC")
    code = header["code"]
    if not isinstance(code, Mapping) or sorted(code) != sorted(CODE_FIELDS):
        raise RunEventError(f"code is exactly {list(CODE_FIELDS)}")
    if not isinstance(code["git_sha"], str) or not _HEX40.match(code["git_sha"]):
        raise RunEventError("code.git_sha is 40 lowercase hex")
    if not isinstance(code["dirty"], bool):
        raise RunEventError("code.dirty is a bool")
    validate_environment(header["environment"], kind=kind)
    validate_identities(header["identities"])
    if "parent_run_id" in header and not is_run_id(header["parent_run_id"]):
        raise RunEventError("parent_run_id is a run id")
    if "contract_ref" in header and not (
        isinstance(header["contract_ref"], str) and _CONTRACT_REF.match(header["contract_ref"])
    ):
        raise RunEventError("contract_ref is '<contract id>@<version>'")
    if "experiment_id" in header and not (
        isinstance(header["experiment_id"], str) and header["experiment_id"].startswith("exp:")
        and is_ident1(header["experiment_id"])
    ):
        raise RunEventError("experiment_id is an IDENT-1 'exp:' identity")
    return RunHeader.from_dict(header)


def validate_event(event: Mapping[str, Any], *, run_id: str, expected_seq: int, kind: str,
                   schema: str = SCHEMA_ID) -> Event:
    """Refuse an event that is not RE-1 or not the next one in its run; return it as an :class:`Event`.

    ``schema`` is the id in the run's header; without it the frozen 1.0.0 vocabulary applies.
    """
    if not isinstance(event, Mapping):
        raise RunEventError(f"event {expected_seq}: an event is a JSON object")
    missing = [k for k in EVENT_REQUIRED if k not in event]
    if missing:
        raise RunEventError(f"event {expected_seq}: missing {missing}")
    # One read: what is checked below is what is returned. A refusal of a 1.1.0 event repeats no value.
    event = dict(event)
    if isinstance(event.get("attrs"), Mapping):
        event["attrs"] = dict(event["attrs"])
    shown = _withheld if is_new_event(event["type"]) else repr
    unknown = sorted(str(k) for k in event if k not in EVENT_FIELDS)
    if unknown:
        raise RunEventError(f"event {expected_seq}: carries {shown(unknown)}, which RE-1 does not define")
    if event["run_id"] != run_id:
        raise RunEventError(f"event {expected_seq}: belongs to {shown(event['run_id'])}, not {run_id!r}")
    seq = event["seq"]
    if not isinstance(seq, int) or isinstance(seq, bool) or seq != expected_seq:
        raise RunEventError(
            f"event seq {shown(seq)} where {expected_seq} was expected: seq starts at 1, strictly increasing, no gaps"
        )
    if not is_rfc3339_utc(event["ts"]):
        raise RunEventError(f"event {seq}: ts is RFC 3339 UTC")
    event_type = event["type"]
    if event_type not in vocabulary_for(schema):
        raise RunEventError(f"event {seq}: {event_type!r} is not in the RE-1 vocabulary")
    if "stage_id" in event:
        if not is_token(event["stage_id"]):
            raise RunEventError(f"event {seq}: stage_id: {shown(event['stage_id'])} is not a token")
        check_string(event["stage_id"], f"event {seq}: stage_id", request=kind == "request")
    check_event_attrs(schema, event_type, event.get("attrs") or {}, request=kind == "request",
                      where=f"event {seq} ({event_type}).attrs")
    return Event.from_dict(event)


def validate_run(lines: Iterable[Mapping[str, Any]]) -> Run:
    """Validate a whole run - header line then events - and return it.

    Beyond each line: the first event is ``run.started``, and a terminal event (``run.completed``,
    ``run.failed``, ``run.cancelled``) is the last event if there is one. A run without a terminal
    event is admitted: it is a run still in progress, or one that was interrupted.
    """
    iterator = iter(lines)
    try:
        first = next(iterator)
    except StopIteration:
        raise RunEventError("an empty run has no header") from None
    header = validate_header(first)
    events: list[Event] = []
    for event in iterator:
        events.append(validate_event(event, run_id=header.run_id, expected_seq=len(events) + 1, kind=header.kind,
                                     schema=header.schema))
    check_event_order(events)
    return Run(header=header, events=tuple(events))


def check_event_order(events: Iterable[Event]) -> None:
    ordered = list(events)
    if ordered and ordered[0].type != "run.started":
        raise RunEventError(f"the first event is run.started, not {ordered[0].type!r}")
    for event in ordered[:-1]:
        if event.type in TERMINAL_EVENTS:
            raise RunEventError(f"{event.type} at seq {event.seq} is not the last event; nothing follows a terminal event")
    if any(e.type == "run.started" for e in ordered[1:]):
        raise RunEventError("run.started occurs once")


__all__ = [
    "MEASURING_KINDS",
    "check_event_order",
    "validate_environment",
    "validate_event",
    "validate_header",
    "validate_identities",
    "validate_run",
]
