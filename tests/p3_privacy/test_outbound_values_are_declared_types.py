"""SR-04: the outbound trust classes and the egress gateway refuse any value that is not of a declared type.

`SafeSynthesisContext`, `SafeEvidenceQuery`, `PublicEvidence` and `ExternalSafePayload` used to be plain frozen
dataclasses that type-checked nothing, and `authorise` never looked at the payload's type. So any local-only object
(the applicability engine's `ResearchIntent` or `ApplicabilityAssessment`, or anything else) could ride in a str
field, a tuple, a dict value or the envelope's `safe_payload` on every permitted row.

The fix is an ALLOWLIST, fail-closed, with no knowledge of what is being refused: `mao/trust` never imports
`mao/applicability`.
* Each str field is exactly `str`.
* Each tuple field is exactly a `tuple` of exactly `str`.
* Each map field is exactly a `dict` of `str` to `str`.
* `authorise` accepts a payload only if it is exactly the type declared for the trust class, and re-validates its
  fields at the gateway, since a frozen dataclass can still be forged with `object.__setattr__`.

Exact types, not `isinstance`, because a subclass is the smuggling vehicle: a `str`, `tuple` or `dict` subclass, or
a NamedTuple, can carry arbitrary attributes. Every refusal names a field or a class and never a value.
"""
from __future__ import annotations

import ast
import subprocess
import sys
from collections import OrderedDict, namedtuple
from pathlib import Path
from typing import Any

import pytest

from mao.trust.classes import (
    ExternalSafePayload,
    InputChannel,
    PublicEvidence,
    SafeDerivedText,
    SafeEvidenceQuery,
    SafeSynthesisContext,
    TrustClass,
)
from mao.trust.egress.gateway import EgressRefused, authorise
from mao.trust.egress.policy import Destination, EgressPurpose, named_flows

ROOT = Path(__file__).resolve().parents[2]
TOKEN = "synsmuggled_token_7f3a"            # a unique value that must never appear in a refusal message


class Smuggler:
    """A stand-in for any local-only object; trust must refuse it without knowing what it is."""

    def __repr__(self) -> str:
        return TOKEN

    __str__ = __repr__


class TextSubclass(str):
    pass


class TupleSubclass(tuple):
    pass


class DictSubclass(dict):
    pass


Pair = namedtuple("Pair", "left right")


def _refused(build, exc=(TypeError,)) -> str:
    with pytest.raises(exc) as info:
        build()
    message = str(info.value)
    assert TOKEN not in message and TOKEN not in repr(info.value)
    return message


# ---------------------------------------------------------------------------------------------------------------
# SafeSynthesisContext
# ---------------------------------------------------------------------------------------------------------------

_SSC_TEXT = ("context_id", "clinical_question", "age_group", "sex_if_relevant", "timeline_summary", "jurisdiction")
_SSC_TUPLES = ("conditions", "medications_and_doses", "allergies", "clinically_relevant_findings", "imaging_findings",
               "risk_factors", "uncertainties", "provenance")
_SSC_MAPS = ("vitals", "labs")


def _ssc(**overrides: Any) -> SafeSynthesisContext:
    return SafeSynthesisContext(**{"context_id": "c", "clinical_question": "q", **overrides})


def test_a_well_formed_synthesis_context_is_still_accepted() -> None:
    context = _ssc(age_group="adult", conditions=("asthma",), vitals={"hr": "60"}, labs={}, provenance=("conditions",))
    assert "asthma" in context.render()


@pytest.mark.parametrize("name", _SSC_TEXT)
@pytest.mark.parametrize("bad", [Smuggler(), TextSubclass(TOKEN), (TOKEN,), None, 7], ids=lambda b: type(b).__name__)
def test_synthesis_context_text_fields_are_exactly_str(name: str, bad: Any) -> None:
    assert name in _refused(lambda: _ssc(**{name: bad}))


@pytest.mark.parametrize("name", _SSC_TUPLES)
@pytest.mark.parametrize("bad", [
    (Smuggler(),), ((TOKEN,),), ("ok", (TOKEN,)), (TextSubclass(TOKEN),), [TOKEN], TupleSubclass((TOKEN,)),
    Pair(TOKEN, TOKEN), TOKEN, None, ({"k": TOKEN},),
], ids=["object", "nested_tuple", "nested_after_ok", "str_subclass", "list", "tuple_subclass", "namedtuple", "bare_str",
        "none", "dict_element"])
def test_synthesis_context_tuple_fields_are_exactly_tuples_of_str(name: str, bad: Any) -> None:
    assert name in _refused(lambda: _ssc(**{name: bad}))


@pytest.mark.parametrize("name", _SSC_MAPS)
@pytest.mark.parametrize("bad", [
    {"hr": Smuggler()}, {"hr": (TOKEN,)}, {"hr": {"x": TOKEN}}, {"hr": TextSubclass(TOKEN)}, {Smuggler(): "1"},
    {TextSubclass(TOKEN): "1"}, DictSubclass(hr=TOKEN), OrderedDict(hr=TOKEN), (("hr", TOKEN),), None,
], ids=["object_value", "tuple_value", "dict_value", "str_subclass_value", "object_key", "str_subclass_key",
        "dict_subclass", "ordered_dict", "pairs", "none"])
def test_synthesis_context_map_fields_are_exactly_dicts_of_str(name: str, bad: Any) -> None:
    assert name in _refused(lambda: _ssc(**{name: bad}))


def test_synthesis_context_completeness_is_none_or_exactly_the_account() -> None:
    from mao.trust.handoff.accounting import CompletenessReport

    assert "completeness" in _refused(lambda: _ssc(completeness=Smuggler()))

    class Forged(CompletenessReport):
        pass

    fields = {name: () for name in CompletenessReport.__dataclass_fields__}
    try:
        forged = Forged(**fields)
    except TypeError:
        pytest.skip("CompletenessReport cannot be built from empty fields; subclass case covered by the type rule")
    assert "completeness" in _refused(lambda: _ssc(completeness=forged))


# ---------------------------------------------------------------------------------------------------------------
# SafeEvidenceQuery and PublicEvidence
# ---------------------------------------------------------------------------------------------------------------

_SEQ_TEXT = ("query_id", "search_intent", "jurisdiction", "freshness")
_SEQ_TUPLES = ("condition", "intervention", "comparator", "outcomes", "findings", "provenance")


def _seq(**overrides: Any) -> SafeEvidenceQuery:
    return SafeEvidenceQuery(**{"query_id": "q", "search_intent": "s", **overrides})


def test_a_well_formed_evidence_query_is_still_accepted() -> None:
    assert _seq(condition=("asthma",), population={"age_group": "adult"}).condition == ("asthma",)


@pytest.mark.parametrize("name", _SEQ_TEXT)
@pytest.mark.parametrize("bad", [Smuggler(), TextSubclass(TOKEN), (TOKEN,)], ids=lambda b: type(b).__name__)
def test_evidence_query_text_fields_are_exactly_str(name: str, bad: Any) -> None:
    assert name in _refused(lambda: _seq(**{name: bad}))


@pytest.mark.parametrize("name", _SEQ_TUPLES)
@pytest.mark.parametrize("bad", [(Smuggler(),), ((TOKEN,),), (TextSubclass(TOKEN),), [TOKEN], Pair(TOKEN, TOKEN)],
                         ids=["object", "nested_tuple", "str_subclass", "list", "namedtuple"])
def test_evidence_query_tuple_fields_are_exactly_tuples_of_str(name: str, bad: Any) -> None:
    assert name in _refused(lambda: _seq(**{name: bad}))


@pytest.mark.parametrize("bad", [{"age": Smuggler()}, {"age": (TOKEN,)}, DictSubclass(age=TOKEN), {Smuggler(): "x"}],
                         ids=["object_value", "tuple_value", "dict_subclass", "object_key"])
def test_evidence_query_population_is_exactly_a_dict_of_str(bad: Any) -> None:
    assert "population" in _refused(lambda: _seq(population=bad))


@pytest.mark.parametrize("name", ("evidence_id", "text", "source_id", "title", "url"))
@pytest.mark.parametrize("bad", [Smuggler(), TextSubclass(TOKEN), (TOKEN,)], ids=lambda b: type(b).__name__)
def test_public_evidence_fields_are_exactly_str(name: str, bad: Any) -> None:
    fields = {"evidence_id": "e", "text": "t", name: bad}
    assert name in _refused(lambda: PublicEvidence(**fields))


# ---------------------------------------------------------------------------------------------------------------
# ExternalSafePayload: the envelope
# ---------------------------------------------------------------------------------------------------------------

def _envelope(**overrides: Any) -> ExternalSafePayload:
    return ExternalSafePayload(**{"destination": "d", "purpose": "p", "payload_trust_class": None,
                                  "safe_payload": None, "policy_version": "v", **overrides})


def test_a_well_formed_envelope_is_still_accepted() -> None:
    context = _ssc()
    envelope = _envelope(payload_trust_class=TrustClass.SAFE_SYNTHESIS_CONTEXT, safe_payload=context,
                         evidence=(PublicEvidence(evidence_id="e", text="t"),))
    assert envelope.safe_payload is context


@pytest.mark.parametrize("trust_class", [None, *TrustClass], ids=lambda c: getattr(c, "value", "none"))
def test_the_envelope_refuses_an_undeclared_payload_under_every_class(trust_class: TrustClass | None) -> None:
    for bad in (Smuggler(), TOKEN, (TOKEN,), {"k": TOKEN}):
        _refused(lambda: _envelope(payload_trust_class=trust_class, safe_payload=bad))


def test_the_envelope_refuses_a_payload_of_another_class_type() -> None:
    _refused(lambda: _envelope(payload_trust_class=TrustClass.SAFE_EVIDENCE_QUERY, safe_payload=_ssc()))
    _refused(lambda: _envelope(payload_trust_class=None, safe_payload=_ssc()))


def test_the_envelope_refuses_a_subclass_of_the_declared_payload_type() -> None:
    @__import__("dataclasses").dataclass(frozen=True)
    class Smuggling(SafeSynthesisContext):
        extra: Any = None

    smuggling = Smuggling(context_id="c", clinical_question="q", extra=Smuggler())
    _refused(lambda: _envelope(payload_trust_class=TrustClass.SAFE_SYNTHESIS_CONTEXT, safe_payload=smuggling))


def test_the_envelope_revalidates_a_forged_payload() -> None:
    forged = _ssc()
    object.__setattr__(forged, "conditions", (Smuggler(),))
    _refused(lambda: _envelope(payload_trust_class=TrustClass.SAFE_SYNTHESIS_CONTEXT, safe_payload=forged))


@pytest.mark.parametrize("bad", [(Smuggler(),), [PublicEvidence(evidence_id="e", text="t")], (TOKEN,)],
                         ids=["object", "list", "str"])
def test_the_envelope_evidence_is_exactly_a_tuple_of_public_evidence(bad: Any) -> None:
    assert "evidence" in _refused(lambda: _envelope(evidence=bad))


def test_the_envelope_refuses_a_subclassed_public_evidence() -> None:
    @__import__("dataclasses").dataclass(frozen=True)
    class Smuggling(PublicEvidence):
        extra: Any = None

    assert "evidence" in _refused(lambda: _envelope(evidence=(Smuggling(evidence_id="e", text="t", extra=TOKEN),)))


@pytest.mark.parametrize("name", ("destination", "purpose", "policy_version", "trace_id"))
def test_the_envelope_text_fields_are_exactly_str(name: str) -> None:
    assert name in _refused(lambda: _envelope(**{name: Smuggler()}))


def test_the_envelope_trust_class_is_none_or_a_trust_class() -> None:
    assert "payload_trust_class" in _refused(lambda: _envelope(payload_trust_class="safe_synthesis_context"))


# ---------------------------------------------------------------------------------------------------------------
# The gateway
# ---------------------------------------------------------------------------------------------------------------

def _rows() -> list[tuple[Destination, EgressPurpose, TrustClass | None]]:
    rows: list[tuple[Destination, EgressPurpose, TrustClass | None]] = []
    for destination, purpose, classes in named_flows():
        rows.extend((destination, purpose, cls) for cls in classes)
        if not classes:
            rows.append((destination, purpose, None))
    return rows


def _declared_payload(trust_class: TrustClass | None) -> Any:
    return {
        TrustClass.SAFE_SYNTHESIS_CONTEXT: _ssc(),
        TrustClass.SAFE_EVIDENCE_QUERY: _seq(),
        TrustClass.PUBLIC_EVIDENCE: PublicEvidence(evidence_id="e", text="t"),
        TrustClass.SAFE_DERIVED_TEXT: SafeDerivedText(text="t", origin=InputChannel.QUERY),
    }.get(trust_class)


def test_every_declared_row_still_authorises_no_payload_and_its_declared_payload_type() -> None:
    rows = _rows()
    assert rows
    for destination, purpose, cls in rows:
        authorise(destination=destination, purpose=purpose, trust_class=cls)
        declared = _declared_payload(cls)
        if declared is not None:
            envelope = authorise(destination=destination, purpose=purpose, trust_class=cls, payload=declared)
            assert envelope.safe_payload is declared


def test_every_declared_row_refuses_an_undeclared_payload_with_a_value_free_message() -> None:
    for destination, purpose, cls in _rows():
        for bad in (Smuggler(), TOKEN, (TOKEN,), {"k": TOKEN}, _seq() if cls is not TrustClass.SAFE_EVIDENCE_QUERY
                    else _ssc()):
            _refused(lambda: authorise(destination=destination, purpose=purpose, trust_class=cls, payload=bad),
                     exc=(EgressRefused,))


def test_the_gateway_revalidates_a_forged_synthesis_context() -> None:
    forged = _ssc()
    object.__setattr__(forged, "labs", {"x": Smuggler()})
    _refused(lambda: authorise(destination=Destination.MODEL_PROVIDER, purpose=EgressPurpose.CLINICAL_SYNTHESIS,
                               trust_class=TrustClass.SAFE_SYNTHESIS_CONTEXT, payload=forged), exc=(EgressRefused,))


def test_the_gateway_refuses_undeclared_evidence_and_non_text_texts() -> None:
    row = dict(destination=Destination.MODEL_PROVIDER, purpose=EgressPurpose.CLINICAL_SYNTHESIS,
               trust_class=TrustClass.SAFE_SYNTHESIS_CONTEXT)
    _refused(lambda: authorise(**row, payload=_ssc(), evidence=(Smuggler(),)), exc=(EgressRefused,))
    _refused(lambda: authorise(**row, payload=_ssc(), texts=(Smuggler(),)), exc=(EgressRefused,))


# ---------------------------------------------------------------------------------------------------------------
# The design constraint: trust knows nothing about the applicability package
# ---------------------------------------------------------------------------------------------------------------

def test_no_trust_module_imports_the_applicability_package() -> None:
    offenders = []
    for path in sorted((ROOT / "mao" / "trust").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            if any(name == "mao.applicability" or name.startswith("mao.applicability.") for name in names):
                offenders.append(path.relative_to(ROOT).as_posix())
    assert offenders == []


def test_importing_trust_and_authorising_loads_no_applicability_module() -> None:
    probe = ("import sys; import mao.trust; from mao.trust.egress.gateway import authorise; "
             "print(any(m == 'mao.applicability' or m.startswith('mao.applicability.') for m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", probe], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "False"
