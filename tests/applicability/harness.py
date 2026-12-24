"""Shared loading for the MAO-P3-APPLICABILITY@0.2.0 engine tests.

Every frozen file is read as bytes and checked against its pinned sha256 BEFORE it is parsed, so a test can never
pass against data that is not the frozen ev3-applicability@0.2.0 set. The builders turn the gold's JSON conventions
(tuples as lists, profile attributes as {value, provenance}, typed exclusions as [field, term] pairs) into the
contract's types without interpreting anything: a malformed value in the data stays malformed, so the engine sees it.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from mao.trust.classes import SafeSynthesisContext
from mao.trust.handoff.accounting import CompletenessReport

ROOT = Path(__file__).resolve().parents[2]
EV3_020 = ROOT / "reports" / "p3" / "ev3_0_2_0"

#: The frozen bytes this engine is built against, as COMMITTED (LF line endings): each pin is the sha256 of the git
#: blob, so it holds on any checkout. A core.autocrlf=true working copy turns the multi-line freeze record into CRLF
#: bytes; hashing the LF-normalised bytes is what makes the pin platform-independent. The other four files contain
#: no line break that autocrlf could rewrite, so for them the normalised and raw bytes are the same.
PINS: dict[Path, str] = {
    EV3_020 / "ev3_applicability_gold.json": "3553dc7789d1f2eb8cf436a774b6c66139a1fd02ac53e8202589fbd6007583e4",
    EV3_020 / "ev3_adversarial_probes.json": "d36c771e77efe2339be8524221d9e3941a828da6d39d448b0f5bfc856b068d54",
    EV3_020 / "related_terms_rule_0_2.json": "2f759eb95269b8f5c05c8ecfabbe7624803aa8994fef557d5a07be7bab9cef8b",
    EV3_020 / "EV3_020_FREEZE_RECORD.json": "aa0538be3e7bbebbfcb7977601c3e64183455a1c8fc8112d48f2eb8d35492940",
    ROOT / "reports" / "p3" / "ev3" / "ev3_applicability_gold.json":
        "10526ac7d680048a82521726e4ba3baed3c3a8ca1da557d066c9cff4517ba932",
}

#: Families of the probe file that carry inputs (eval 0.2.1 s.5, probe accounting C7).
INPUT_FAMILIES = ("A", "B", "B2", "C", "D", "E", "F", "U")

#: Closed-vocabulary values (eval 0.2.1 s.5 G, C5): exempt from the traceback surface only.
CLOSED_VOCABULARY = frozenset(
    {"under_18", "adult", "older_adult_65_74", "older_adult_75_89", "90_or_over", "female", "male", "any"}
)


def committed_bytes(path: Path) -> bytes:
    """The file as committed: the working-copy bytes with CRLF normalised to LF (git's text normalisation)."""
    return path.read_bytes().replace(b"\r\n", b"\n")


def sha256_of(path: Path) -> str:
    return hashlib.sha256(committed_bytes(path)).hexdigest()


def _pinned_json(path: Path) -> Any:
    data = committed_bytes(path)
    actual = hashlib.sha256(data).hexdigest()
    if actual != PINS[path]:
        raise AssertionError(f"{path.name} is not the frozen file: sha256 {actual} != {PINS[path]}")
    return json.loads(data.decode("utf-8"))


@lru_cache(maxsize=None)
def gold() -> dict[str, Any]:
    return _pinned_json(EV3_020 / "ev3_applicability_gold.json")


@lru_cache(maxsize=None)
def probes() -> dict[str, Any]:
    return _pinned_json(EV3_020 / "ev3_adversarial_probes.json")


def counted_pairs() -> list[dict[str, Any]]:
    return list(gold()["pairs"])


def adversarial_pairs() -> list[dict[str, Any]]:
    return list(gold()["adversarial_pairs"])


def all_pairs() -> list[dict[str, Any]]:
    return counted_pairs() + adversarial_pairs()


def input_probes() -> list[dict[str, Any]]:
    families = probes()["families"]
    return [probe for family in INPUT_FAMILIES for probe in families[family]]


def specification_records() -> list[dict[str, Any]]:
    return list(probes()["families"]["G"])


def _tupled(value: Any) -> Any:
    """JSON lists as tuples, recursively; every other value exactly as written."""
    if isinstance(value, list):
        return tuple(_tupled(item) for item in value)
    return value


def build_case(raw: dict[str, Any]) -> SafeSynthesisContext:
    kwargs: dict[str, Any] = {}
    for key, value in raw.items():
        if key == "completeness":
            value = None if value is None else CompletenessReport(**{k: _tupled(v) for k, v in value.items()})
        elif isinstance(value, dict):
            value = dict(value)
        else:
            value = _tupled(value)
        kwargs[key] = value
    return SafeSynthesisContext(**kwargs)


def build_profile(raw: dict[str, Any] | None) -> Any:
    from mao.applicability import Attributed, StudyProfile

    if raw is None:
        return None
    return StudyProfile(**{
        name: Attributed(_tupled(attribute["value"]), attribute["provenance"]) for name, attribute in raw.items()
    })


def build_intent(raw: dict[str, Any] | None) -> Any:
    from mao.applicability import ResearchIntent

    if raw is None:
        return None
    return ResearchIntent(interventions=_tupled(raw["interventions"]), provenance=raw["provenance"])


def inputs_of(record: dict[str, Any]) -> tuple[dict[str, Any], Any, Any, str]:
    """(raw case, raw profile, raw intent, evidence_ref) of a gold pair or a probe."""
    source = record["inputs"] if "inputs" in record else record
    return source["case"], source["profile"], source["intent"], source["evidence_ref"]


def run(record: dict[str, Any]) -> Any:
    """Build the record's inputs and assess them; typed errors propagate."""
    from mao.applicability import assess

    raw_case, raw_profile, raw_intent, ref = inputs_of(record)
    case = build_case(raw_case)
    profile = build_profile(raw_profile)
    intent = build_intent(raw_intent)
    return assess(case, profile, intent, evidence_ref=ref)


def case_values(raw_case: dict[str, Any]) -> tuple[set[str], set[str]]:
    """(free-text, closed-vocabulary) case values of a gold pair, for the leak search.

    `provenance` (field NAMES) and `completeness` (counts and line numbers) carry no patient value and are not case
    values; `age_group` and `sex_if_relevant` are the closed-vocabulary fields.
    """
    free: set[str] = set()
    closed: set[str] = set()
    for key, value in raw_case.items():
        if key in ("provenance", "completeness"):
            continue
        items: list[Any]
        if isinstance(value, list):
            items = list(value)
        elif isinstance(value, dict):
            items = [*value.keys(), *value.values()]
        else:
            items = [value]
        for item in items:
            if isinstance(item, str) and item.strip():
                (closed if key in ("age_group", "sex_if_relevant") else free).add(item)
    return free, closed
