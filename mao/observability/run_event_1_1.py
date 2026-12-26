"""RE-1 1.1.0 (``mao.observability.run_event/1.1.0``): five more events, for Case-to-Evidence runs only.

The contract is SUCCESSOR_CONTRACT_MAO-P2-GD-S2 with its revision 1.0.1 (reports/groupd). It is additive: 1.0.0 stays in :mod:`run_event`,
unedited, and a run's own header chooses its vocabulary (:func:`vocabulary_for`). Another event, attribute or value
needs another successor contract, not an edit here. ``tests/observability/re1_1_1_spec.json`` is an independent
transcription.

A 1.0.0 string need only have the shape of a token, and a surname has that shape. So every value of a new event comes
from a closed set, and a refusal of a new event never repeats what it refused. Its text is exactly ``str``: a subclass can
compare as a listed value and be written as another.

Stdlib only: this module is imported on the request path.
"""
from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from mao.observability.run_event import EVENT_ATTRS, SCHEMA_ID, RunEventError, check_attrs

SCHEMA_ID_1_1 = "mao.observability.run_event/1.1.0"

_NEW_EVENT_ATTRS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "case.protected": ("completeness", "n_unresolved", "n_identifiers"),
    "safe_query.ready": ("fields", "question_type"),
    # No count per rating: beside a known set of studies it can reveal the research intent.
    "applicability.completed": ("n_assessed", "rule_version"),
    "verification.started": ("n_claims",),
    "answer.ready": ("status", "n_released", "n_withheld"),
})
EVENT_ATTRS_1_1: Mapping[str, tuple[str, ...]] = MappingProxyType({**EVENT_ATTRS, **_NEW_EVENT_ATTRS})
EVENT_TYPES_1_1: tuple[str, ...] = tuple(EVENT_ATTRS_1_1)
_VOCABULARIES: Mapping[str, Mapping[str, tuple[str, ...]]] = MappingProxyType({
    SCHEMA_ID: EVENT_ATTRS, SCHEMA_ID_1_1: EVENT_ATTRS_1_1})

#: The values of the new attributes that are words. The lists belong to other layers; the tests compare them.
ATTR_VALUES: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "completeness": ("complete", "incomplete", "not_established"),
    "question_type": ("clinical_evidence", "therapy_choice", "intensification", "deintensification", "drug_safety",
                      "monitoring"),
    "rule_version": ("0.3.0",),
    "status": ("answered", "answered_with_gaps", "abstained"),
})
#: ``fields`` names the fields of the safe evidence query that hold a value, joined by ``+``, in this order.
QUERY_FIELDS: tuple[str, ...] = ("search_intent", "population", "condition", "intervention", "comparator", "outcomes",
                                 "findings", "jurisdiction", "freshness")
COUNT_ATTRS: frozenset[str] = frozenset({"n_unresolved", "n_identifiers", "n_assessed", "n_claims", "n_released",
                                         "n_withheld"})


def vocabulary_for(schema_id: object) -> Mapping[str, tuple[str, ...]]:
    """Event type -> attribute keys for one of the two schema ids. Any other id is refused."""
    text = str.__str__(schema_id) if isinstance(schema_id, str) else None       # the text that would be written
    if text not in _VOCABULARIES:
        raise RunEventError(f"schema must be one of {sorted(_VOCABULARIES)}")
    return _VOCABULARIES[text]


def is_new_event(event_type: object) -> bool:
    """Whether this is one of the five events 1.1.0 adds, whose refusals repeat no value."""
    return type(event_type) is str and event_type in _NEW_EVENT_ATTRS


def _is_query_fields(value: object) -> bool:
    names = value.split("+") if type(value) is str else []
    return bool(names) and names == [name for name in QUERY_FIELDS if name in names]


def _is_admitted(key: str, value: object) -> bool:
    if key in COUNT_ATTRS:
        return type(value) is int and value >= 0
    if key == "fields":
        return _is_query_fields(value)
    return type(value) is str and value in ATTR_VALUES[key]


def _check_new(event_type: str, attrs: object, where: str) -> None:
    keys = _NEW_EVENT_ATTRS[event_type]
    if not isinstance(attrs, Mapping):
        raise RunEventError(f"{where}: attrs is a map")
    if any(type(key) is not str or key not in keys for key in attrs):
        raise RunEventError(f"{where}: {event_type} carries only {list(keys)}")
    for key in keys:
        if key == "n_unresolved" and attrs.get("completeness") == "not_established":
            if key in attrs:                    # nothing was counted, and a 0 would say that nothing is unresolved
                raise RunEventError(f"{where}.{key}: absent when completeness is not_established")
            continue
        if key not in attrs:
            raise RunEventError(f"{where}: {event_type} requires {key}")
        if not _is_admitted(key, attrs[key]):
            raise RunEventError(f"{where}.{key}: the value is not in the closed set of this attribute")
    if event_type == "answer.ready" and (attrs["status"] == "abstained") != (attrs["n_released"] == 0):
        raise RunEventError(f"{where}: abstained exactly when nothing was released")


def check_event_attrs(schema_id: object, event_type: str, attrs: Mapping[str, Any], *, request: bool,
                      where: str = "attrs") -> None:
    """Refuse attributes the vocabulary of *schema_id* does not admit. A 1.0.0 event keeps its 1.0.0 rules in both."""
    if event_type not in vocabulary_for(schema_id):
        raise RunEventError(f"{where}: the event is not in the vocabulary of this schema")
    if event_type in EVENT_ATTRS:
        check_attrs(event_type, attrs, request=request, where=where)
    elif is_new_event(event_type):
        _check_new(event_type, attrs, where)
    else:
        raise RunEventError(f"{where}: the event type is not exactly text")


__all__ = ["ATTR_VALUES", "COUNT_ATTRS", "EVENT_ATTRS_1_1", "EVENT_TYPES_1_1", "QUERY_FIELDS", "SCHEMA_ID_1_1",
           "check_event_attrs", "is_new_event", "vocabulary_for"]
