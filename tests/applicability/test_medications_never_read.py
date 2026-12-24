"""`medications_and_doses` is never read (contract s.2 I1, s.14; G-06).

Three independent checks, because each alone has a hole:

  * a seeded random property loop (hypothesis is not installed in the shared venv): with every other input fixed,
    arbitrary values in `medications_and_doses` (including values N-equal to the intent, the study intervention and
    the recorded allergies, dose strings, and values of the wrong type) never change the assessment or the error;
  * a tripwire context whose `medications_and_doses` attribute raises on access assesses identically, so the field
    is not read even indirectly (no `dataclasses.asdict`, `replace`, `fields` or `vars` over the case);
  * the engine's source names the field nowhere in code and uses no reflective access that could reach it.
"""
from __future__ import annotations

import ast
import random
from pathlib import Path
from typing import Any

import pytest

from mao.trust.classes import SafeSynthesisContext
from tests.applicability import harness as H

SEED = 20261031
ENGINE_DIR = H.ROOT / "mao" / "applicability"

RECORDS = H.all_pairs() + H.input_probes()


class _MedicationsRead(AssertionError):
    pass


class TripwireContext(SafeSynthesisContext):
    """A SafeSynthesisContext whose medications_and_doses raises when read.

    The wire is armed once construction has finished. SafeSynthesisContext validates every field's type when it is
    built (SR-04), which is a read by the trust class itself, not by the engine; every read after that trips.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "_armed", True)

    def __getattribute__(self, name: str) -> Any:
        if name == "medications_and_doses" and object.__getattribute__(self, "__dict__").get("_armed"):
            raise _MedicationsRead("the engine read medications_and_doses")
        return super().__getattribute__(name)


_UNCHANGED = object()


def _outcome(record: dict[str, Any], *, medications: Any = _UNCHANGED, tripwire: bool = False) -> Any:
    """The assessment as a dict, or the typed error's (type, text); inputs built from the record."""
    from mao.applicability import ApplicabilityInputError, assess

    raw_case, raw_profile, raw_intent, ref = H.inputs_of(record)
    raw_case = dict(raw_case)
    try:
        profile = H.build_profile(raw_profile)
        intent = H.build_intent(raw_intent)
    except ApplicabilityInputError as error:
        return ("error", type(error).__name__, str(error))
    case = H.build_case(raw_case)
    if medications is not _UNCHANGED:
        object.__setattr__(case, "medications_and_doses", medications)
    if tripwire:
        fields = {name: case.__dict__[name] for name in case.__dict__ if name != "_armed"}
        case = TripwireContext(**fields)
    try:
        return assess(case, profile, intent, evidence_ref=ref).as_dict()
    except ApplicabilityInputError as error:
        return ("error", type(error).__name__, str(error))


def _tokens(record: dict[str, Any]) -> list[str]:
    raw_case, raw_profile, raw_intent, _ = H.inputs_of(record)
    tokens = list(raw_case.get("allergies", [])) + list(raw_case.get("conditions", []))
    if raw_intent and isinstance(raw_intent.get("interventions"), list):
        tokens += [v for v in raw_intent["interventions"] if isinstance(v, str)]
    if raw_profile and "interventions" in raw_profile and isinstance(raw_profile["interventions"]["value"], list):
        tokens += [v for v in raw_profile["interventions"]["value"] if isinstance(v, str)]
    return tokens


_ALPHABET = "abcxyzßΣσé́ \t ,;/+()0123456789١_-'ｓ"


def _random_value(rng: random.Random, tokens: list[str]) -> Any:
    def one() -> str:
        kind = rng.randrange(6)
        if kind == 0 and tokens:
            token = rng.choice(tokens)
            return rng.choice([token, token.upper(), f"  {token}\t", f"{token} 5 mg od"])
        if kind == 1:
            return rng.choice(["", " ", "planned: syndrug_00", "stopped syndrug_01", "declined", "x 10 mg bd"])
        return "".join(rng.choice(_ALPHABET) for _ in range(rng.randrange(0, 24)))

    shape = rng.randrange(10)
    if shape == 0:
        return rng.choice([None, 0, 1.5, {"syndrug": "5 mg"}, object(), b"bytes", "a bare string"])
    if shape == 1:
        return [one() for _ in range(rng.randrange(0, 5))]
    return tuple(one() for _ in range(rng.randrange(0, 7)))


def test_arbitrary_medications_never_change_any_outcome() -> None:
    rng = random.Random(SEED)
    checked = 0
    for record in RECORDS:
        baseline = _outcome(record, medications=())
        tokens = _tokens(record)
        for _ in range(6):
            value = _random_value(rng, tokens)
            assert _outcome(record, medications=value) == baseline, record["id"]
            checked += 1
    assert checked == 6 * len(RECORDS) == 6 * 599


@pytest.mark.parametrize("record", RECORDS, ids=lambda r: r["id"])
def test_a_context_whose_medications_raise_on_access_assesses_identically(record) -> None:
    assert _outcome(record, tripwire=True) == _outcome(record)


def test_the_tripwire_does_fire_on_a_read() -> None:
    case = TripwireContext(context_id="c", clinical_question="q", medications_and_doses=("x",))
    with pytest.raises(_MedicationsRead):
        _ = case.medications_and_doses


_REFLECTIVE = {"getattr", "vars", "asdict", "astuple", "fields", "replace", "__dict__", "__getattribute__",
               "attrgetter", "__dataclass_fields__"}


def _code_strings(tree: ast.AST) -> list[str]:
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                docstrings.add(id(first.value))
    return [n.value for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docstrings]


@pytest.mark.parametrize("path", sorted(ENGINE_DIR.glob("*.py")), ids=lambda p: p.name)
def test_the_engine_source_never_names_the_field_or_reflects_over_the_case(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    attributes = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert "medications_and_doses" not in attributes
    assert not [s for s in _code_strings(tree) if "medications_and_doses" in s]
    assert not (attributes | names) & _REFLECTIVE


def test_the_engine_package_exists() -> None:
    assert sorted(p.name for p in ENGINE_DIR.glob("*.py"))
