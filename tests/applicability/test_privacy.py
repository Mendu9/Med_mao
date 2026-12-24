"""Privacy specification records G-01, G-02, G-03, G-05 and G-07 (eval 0.2.1 s.5 G; contract s.12, s.14).

G-01  no echo. For every input-bearing probe (A-F, U) and every gold pair, every free-text case and intent value
      (as written and after F0) is searched for on six surfaces: the serialized output, `repr` and `str` of the
      assessment and of the intent, the typed-error text, every captured log record, and the formatted traceback
      (no captured locals) of an induced engine error. Closed-vocabulary values are searched on every surface except
      the traceback (C5); there, no repr of a case or intent object may appear instead.
G-02  both ResearchIntent and ApplicabilityAssessment are rejected by every outbound path that can be tested WITHOUT
      modifying an outbound class. The constructor-level rejection by SafeSynthesisContext, SafeEvidenceQuery and
      ExternalSafePayload is NOT achievable without editing mao/trust/classes.py, which this candidate may not do; it
      is pinned as a strict xfail and reported as an OWNER DECISION item.
G-03  no file, database or network operation during assess: denied in the test process (patched to raise) AND
      observed through a process audit hook, over every probe and every gold pair.
G-05  probe tokens are never substrings of a fixed output string.
G-07  the intent is never inferred, and never reaches an outbound payload.
"""
from __future__ import annotations

import copy
import json
import logging
import pickle
import sys
import traceback
from contextlib import contextmanager
from typing import Any, Iterator

import pytest

from tests.applicability import harness as H

PROBES = H.input_probes()
RECORDS = H.all_pairs() + PROBES


# ---------------------------------------------------------------------------------------------------------------
# G-01: the six surfaces
# ---------------------------------------------------------------------------------------------------------------

class _Collect(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=1)
        self.texts: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.texts.append(" ".join([
            record.name, str(record.msg), repr(record.args), record.getMessage(),
            record.exc_text or "", self.format(record) if record.exc_info else "",
        ]))


@contextmanager
def _captured_logs() -> Iterator[_Collect]:
    root = logging.getLogger()
    handler = _Collect()
    previous = root.level
    root.addHandler(handler)
    root.setLevel(1)
    try:
        yield handler
    finally:
        root.removeHandler(handler)
        root.setLevel(previous)


def _values(record: dict[str, Any]) -> tuple[set[str], set[str]]:
    """(free-text, closed-vocabulary) values to search for, each as written and after F0."""
    from mao.applicability.normalise import N

    if "leak_search" in record:
        free = set(record["leak_search"]["free_text_values"])
        closed = set(record["leak_search"]["closed_vocabulary_values"])
    else:
        free, closed = H.case_values(record["case"])
        intent = record["intent"]
        if intent and isinstance(intent["interventions"], list):
            free |= {v for v in intent["interventions"] if isinstance(v, str) and v.strip()}
    free |= {N(v) for v in free if N(v)}
    return free, closed


def _surfaces(record: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> tuple[list[str], str, list[str]]:
    """(non-traceback surfaces, traceback text, object reprs that must not appear in the traceback)."""
    from mao.applicability import ApplicabilityInputError, assess, engine

    raw_case, raw_profile, raw_intent, ref = H.inputs_of(record)
    case = H.build_case(raw_case)
    surfaces: list[str] = []
    forbidden_in_traceback = [repr(case), "SafeSynthesisContext(context_id=", "ResearchIntent object at"]
    with _captured_logs() as logs:
        try:
            profile = H.build_profile(raw_profile)
            intent = H.build_intent(raw_intent)
            if intent is not None:
                surfaces += [repr(intent), str(intent)]
                forbidden_in_traceback.append(repr(intent))
            assessment = assess(case, profile, intent, evidence_ref=ref)
        except ApplicabilityInputError as error:
            assert record.get("expected_typed_error"), record["id"]
            surfaces += [str(error), repr(error), repr(error.args)]
            tb = "".join(traceback.format_exception(type(error), error, error.__traceback__))
            return surfaces + logs.texts, tb, forbidden_in_traceback
        surfaces += [json.dumps(assessment.as_dict(), ensure_ascii=False), json.dumps(assessment.as_dict()),
                     repr(assessment), str(assessment)]

        def _induced(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("induced engine error")

        monkeypatch.setattr(engine, "_assemble", _induced)
        with pytest.raises(RuntimeError) as raised:
            assess(case, profile, intent, evidence_ref=ref)
        monkeypatch.undo()
    tb = "".join(traceback.format_exception(raised.type, raised.value, raised.tb))
    assert "_assemble" in tb and "induced engine error" in tb
    return surfaces + logs.texts, tb, forbidden_in_traceback


@pytest.mark.parametrize("record", RECORDS, ids=lambda r: r["id"])
def test_no_case_or_intent_value_on_any_surface(record, monkeypatch) -> None:
    free, closed = _values(record)
    surfaces, tb, forbidden = _surfaces(record, monkeypatch)
    for text in surfaces:
        for value in free | closed:
            assert value not in text, (record["id"], value)
    for value in free:
        assert value not in tb, (record["id"], value)
    for text in forbidden:
        assert text not in tb, record["id"]


def test_the_induced_error_happens_where_the_values_are_live(monkeypatch) -> None:
    """An error raised inside F0 itself, mid-normalisation, still carries no value in its traceback."""
    from mao.applicability import normalise

    probe = next(p for p in PROBES if p["id"] == "U-01")
    real = normalise.N
    calls = [0]

    def failing(value: str) -> str:
        calls[0] += 1
        if calls[0] == 5:
            raise RuntimeError("induced F0 error")
        return real(value)

    monkeypatch.setattr(normalise, "N", failing)
    with pytest.raises(RuntimeError) as raised:
        H.run(probe)
    tb = "".join(traceback.format_exception(raised.type, raised.value, raised.tb))
    free, _ = _values(probe)
    assert "induced F0 error" in tb
    assert not [v for v in free if v in tb]


def test_the_engine_logs_nothing() -> None:
    with _captured_logs() as logs:
        for record in RECORDS[::7]:
            try:
                H.run(record)
            except Exception:
                pass
    assert logs.texts == []


# ---------------------------------------------------------------------------------------------------------------
# G-02: rejected by every outbound path
# ---------------------------------------------------------------------------------------------------------------

def _objects() -> list[Any]:
    probe = next(p for p in PROBES if p["id"] == "C-01")
    intent = H.build_intent(probe["inputs"]["intent"])
    return [intent, H.run(probe)]


def _object_ids():
    return ["ResearchIntent", "ApplicabilityAssessment"]


@pytest.mark.parametrize("index", [0, 1], ids=_object_ids())
def test_neither_object_has_a_trust_class(index: int) -> None:
    import mao.trust.classes as classes

    obj = _objects()[index]
    assert not hasattr(obj, "trust_class")
    trust_typed = [c for c in vars(classes).values() if isinstance(c, type) and hasattr(c, "trust_class")]
    assert trust_typed and not isinstance(obj, tuple(trust_typed))


@pytest.mark.parametrize("index", [0, 1], ids=_object_ids())
def test_the_egress_gateway_refuses_an_undeclared_trust_class_on_every_flow_that_carries_data(index: int) -> None:
    """What this shows: a caller that cannot name a trust class for them (they have none) is refused. It does NOT
    show the object is refused: the gateway never inspects the payload (see the declared-class xfail below)."""
    from mao.trust.egress.gateway import EgressRefused, authorise
    from mao.trust.egress.policy import Destination, EgressPurpose, allowed_classes, is_named

    obj = _objects()[index]
    for destination in Destination:
        for purpose in EgressPurpose:
            if is_named(destination, purpose) and not allowed_classes(destination, purpose):
                continue  # a flow that carries no request data (HEALTH_PROBE); see the OWNER DECISION xfail below
            with pytest.raises(EgressRefused):
                authorise(destination=destination, purpose=purpose, trust_class=None, payload=obj)


def _placements(spec_type: str, obj: Any) -> list[Any]:
    """The object placed in a field the way that field's declared type holds a value."""
    if spec_type.startswith("tuple"):
        return [(obj,), ("synintent_other", obj)]
    if spec_type.startswith("dict"):
        return [{"k": obj}]
    return [obj]


def _assessment_field_values() -> list[str]:
    """Every value the C-01 assessment carries: evidence_ref, the enumerations, codes, named unknowns and labels."""
    out = _objects()[1].as_dict()
    return [v for v in out.values() if isinstance(v, str)] + [i for v in out.values() if isinstance(v, list) for i in v]


@pytest.mark.parametrize("index", [0, 1], ids=_object_ids())
def test_render_never_carries_them(index: int) -> None:
    """In every field, placed as that field's declared type holds a value OR as a mistyped container (the object
    itself, a tuple, a dict), render() refuses, or its text carries no intent value and no assessment field value.
    s.12: alignment beside evidence_ref would reveal the intent by inference, so the assessment's own fields count."""
    from mao.trust.classes import SafeSynthesisContext

    obj = _objects()[index]
    probe = next(p for p in PROBES if p["id"] == "C-01")
    values, _ = _values(probe)
    values = set(values) | set(_assessment_field_values())
    for name, spec in SafeSynthesisContext.__dataclass_fields__.items():
        for placed in [*_placements(str(spec.type), obj), obj, (obj,), {"k": obj}]:
            context = SafeSynthesisContext(context_id="c", clinical_question="q")
            object.__setattr__(context, name, placed)
            try:
                text = context.render()
            except (TypeError, AttributeError):
                continue  # refused: the object cannot be rendered into the payload
            assert not [v for v in values if v in text], (name, type(placed).__name__)
            assert "question_alignment" not in text and "RC_" not in text, name


def test_render_of_a_mistyped_container_shows_only_the_opaque_repr() -> None:
    """A container in a str field is a type violation SafeSynthesisContext does not check, so render() prints its
    repr: for the assessment that is now the opaque marker and nothing else (refusal stays an OWNER DECISION)."""
    from mao.trust.classes import SafeSynthesisContext

    context = SafeSynthesisContext(context_id="c", clinical_question="q")
    object.__setattr__(context, "clinical_question", (_objects()[1],))
    assert "Clinical question: (ApplicabilityAssessment(<local-only>),)" in context.render()


@pytest.mark.parametrize("index", [0, 1], ids=_object_ids())
def test_they_cannot_be_formatted_serialized_pickled_or_copied(index: int) -> None:
    obj = _objects()[index]
    with pytest.raises(TypeError):
        f"{obj}"
    with pytest.raises(TypeError):
        json.dumps(obj)
    with pytest.raises(TypeError):
        pickle.dumps(obj)
    with pytest.raises(TypeError):
        copy.deepcopy(obj)


def test_no_honoured_key_or_patient_field_carries_an_intent() -> None:
    from mao.trust.handoff.schema import HONOURED_KEYS, admit

    names = {"intent", "research_intent", "researchintent", "interventions", "intervention", "applicability",
             "assessment", "question_alignment", "applicability_assessment"}
    assert not names & HONOURED_KEYS
    admitted = admit({name: "synintent_never_forwarded" for name in names})
    assert admitted.honoured == {}
    assert "synintent_never_forwarded" not in repr(admitted)


def test_no_outbound_class_declares_a_field_for_them() -> None:
    from mao.trust.classes import ExternalSafePayload, SafeEvidenceQuery, SafeSynthesisContext

    for cls in (SafeSynthesisContext, SafeEvidenceQuery, ExternalSafePayload):
        for name, spec in cls.__dataclass_fields__.items():
            assert "ResearchIntent" not in str(spec.type) and "Applicability" not in str(spec.type)
            assert name not in {"research_intent", "intent", "applicability", "assessment", "question_alignment"}


#: SR-04 (owner decision OD-5, 2026-12-07): these two tests were strict owner-decision xfails at c5f800c. They pass
#: since the outbound classes validate their field types and the gateway accepts only the payload type declared
#: for each class (mao/trust/classes.py OUTBOUND_PAYLOAD_TYPES), an allowlist that never names these objects.


def _allowed_rows() -> list[tuple[Any, Any, Any]]:
    from mao.trust.egress.policy import named_flows

    return [(destination, purpose, cls) for destination, purpose, classes in named_flows()
            for cls in sorted(classes, key=lambda c: c.value)]


def test_the_allowed_rows_are_what_the_declared_class_xfail_drives() -> None:
    rows = _allowed_rows()
    assert len(rows) == len(set(rows)) > 0
    assert any(d.value == "model_provider" and p.value == "clinical_synthesis" and c.value == "safe_synthesis_context"
               for d, p, c in rows)


@pytest.mark.parametrize("index", [0, 1], ids=_object_ids())
def test_the_egress_gateway_refuses_them_under_every_declared_permitted_class(index: int) -> None:
    from mao.trust.egress.gateway import EgressRefused, authorise

    obj = _objects()[index]
    rows = _allowed_rows()
    refused = 0
    for destination, purpose, cls in rows:
        try:
            authorise(destination=destination, purpose=purpose, trust_class=cls, payload=obj)
        except EgressRefused:
            refused += 1
    assert refused == len(rows)


@pytest.mark.parametrize("index", [0, 1], ids=_object_ids())
def test_every_outbound_class_rejects_them_at_construction(index: int) -> None:
    from mao.trust.classes import ExternalSafePayload, SafeEvidenceQuery, SafeSynthesisContext
    from mao.trust.egress.gateway import EgressRefused, authorise
    from mao.trust.egress.policy import Destination, EgressPurpose

    obj = _objects()[index]
    refused = 0
    for build in (
        lambda: SafeSynthesisContext(context_id="c", clinical_question="q", conditions=(obj,)),
        lambda: SafeEvidenceQuery(query_id="q", search_intent="s", intervention=(obj,)),
        lambda: ExternalSafePayload(destination="d", purpose="p", payload_trust_class=None, safe_payload=obj,
                                    policy_version="v"),
        lambda: authorise(destination=Destination.MODEL_PROVIDER, purpose=EgressPurpose.HEALTH_PROBE,
                          trust_class=None, payload=obj),
        lambda: SafeSynthesisContext(context_id="c", clinical_question=(obj,)).render(),  # type: ignore[arg-type]
    ):
        try:
            build()
        except (TypeError, ValueError, EgressRefused):
            refused += 1
    assert refused == 5


# ---------------------------------------------------------------------------------------------------------------
# G-03: no file, database or network operation during assess
# ---------------------------------------------------------------------------------------------------------------

_OBSERVED: list[str] = []
_WATCHING = [False]
_PREFIXES = ("open", "os.", "socket.", "sqlite3.", "shutil.", "subprocess.", "tempfile.", "urllib.", "http.",
             "ftplib.", "smtplib.", "ctypes.", "winreg.", "msvcrt.", "pickle.", "marshal.", "import", "glob.",
             "pathlib.", "webbrowser.", "syslog.", "mmap.")


def _audit(event: str, args: tuple[Any, ...]) -> None:
    if _WATCHING[0] and event.startswith(_PREFIXES):
        _OBSERVED.append(event)


sys.addaudithook(_audit)


class _Denied(AssertionError):
    pass


def _deny(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    import builtins
    import io
    import os
    import pathlib
    import socket
    import sqlite3

    attempts: list[str] = []

    def denier(label: str):
        def deny(*args: Any, **kwargs: Any) -> Any:
            attempts.append(label)
            raise _Denied(f"{label} denied during assess")
        return deny

    for owner, name in [
        (builtins, "open"), (io, "open"), (os, "open"), (os, "write"), (os, "replace"), (os, "rename"),
        (os, "remove"), (os, "unlink"), (os, "mkdir"), (os, "makedirs"), (sqlite3, "connect"),
        (socket, "create_connection"), (socket.socket, "connect"), (socket.socket, "connect_ex"),
        (socket.socket, "send"), (socket.socket, "sendall"), (socket.socket, "sendto"),
        (pathlib.Path, "write_text"), (pathlib.Path, "write_bytes"), (pathlib.Path, "open"),
        (pathlib.Path, "touch"), (pathlib.Path, "mkdir"),
    ]:
        monkeypatch.setattr(owner, name, denier(f"{getattr(owner, '__name__', owner)}.{name}"))
    return attempts


def test_no_file_database_or_network_operation_during_assess(monkeypatch) -> None:
    from mao.applicability import ApplicabilityInputError, assess

    built = []
    for record in RECORDS:
        raw_case, raw_profile, raw_intent, ref = H.inputs_of(record)
        try:
            built.append((H.build_case(raw_case), H.build_profile(raw_profile), H.build_intent(raw_intent), ref))
        except ApplicabilityInputError:
            continue
    attempts = _deny(monkeypatch)
    _OBSERVED.clear()
    outcomes = 0
    _WATCHING[0] = True
    try:
        for case, profile, intent, ref in built:
            try:
                assess(case, profile, intent, evidence_ref=ref)
            except ApplicabilityInputError:
                pass
            outcomes += 1
    finally:
        _WATCHING[0] = False
        monkeypatch.undo()
    assert attempts == [] and _OBSERVED == []
    assert outcomes == len(built) and outcomes > 550


def test_the_denial_and_the_audit_hook_both_see_a_write(monkeypatch, tmp_path) -> None:
    attempts = _deny(monkeypatch)
    _OBSERVED.clear()
    _WATCHING[0] = True
    try:
        with pytest.raises(_Denied):
            open(tmp_path / "x", "w")
    finally:
        _WATCHING[0] = False
        monkeypatch.undo()
    assert attempts == ["builtins.open"]
    _WATCHING[0] = True
    try:
        (tmp_path / "y").write_text("probe", encoding="utf-8")
    finally:
        _WATCHING[0] = False
    assert "open" in _OBSERVED


# ---------------------------------------------------------------------------------------------------------------
# G-05: probe tokens are never substrings of a fixed output string
# ---------------------------------------------------------------------------------------------------------------

def test_no_probe_token_is_a_substring_of_a_fixed_output_string() -> None:
    from mao.applicability import ApplicabilityAssessment, model

    fixed = [*model.LABELS, *model.REASON_CODES, *model.RESERVED_CODES, *model.NAMED_UNKNOWNS, model.RULE_VERSION,
             *model.ENUMERATION_VALUES, *ApplicabilityAssessment.__dataclass_fields__]
    for probe in PROBES:
        for token in probe["leak_search"]["free_text_values"] + probe["leak_search"]["closed_vocabulary_values"]:
            assert not [text for text in fixed if token in text], (probe["id"], token)


# ---------------------------------------------------------------------------------------------------------------
# G-07: never inferred
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("pair", [p for p in H.all_pairs() if p["profile"] and "interventions" in p["profile"]][::9],
                         ids=lambda p: p["id"])
def test_an_intervention_named_everywhere_in_the_case_is_never_an_intent(pair) -> None:
    from mao.applicability import assess

    study = pair["profile"]["interventions"]["value"]
    raw_case = {**pair["case"], "clinical_question": f"does {study[0]} help", "clinically_relevant_findings": study,
                "imaging_findings": study, "risk_factors": study, "medications_and_doses": study,
                "uncertainties": study, "timeline_summary": " ".join(study), "context_id": study[0]}
    out = assess(H.build_case(raw_case), H.build_profile(pair["profile"]), None, evidence_ref="r").as_dict()
    assert out["question_alignment"] == "unknown"
    assert "RC_INTENT_ABSENT" in out["reason_codes"]
    assert out["overall_applicability"] in ("abstain", "not_applicable")
