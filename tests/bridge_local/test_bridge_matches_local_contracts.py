"""Local-only contract tests binding the research bridge to the protected layers it must never touch.

Not exported to any cloud workspace: they import the trust layer and the C1 source registry."""
from __future__ import annotations

import dataclasses
import inspect

import pytest

from mao.bridge import research as B
from mao.corpus.licensing import decide
from mao.corpus.registry import load_source_registry
from mao.trust import classes as T


def _protected_trust_types() -> set[str]:
    public = {"PublicEvidence", "SafeEvidenceQuery", "ExternalSafePayload", "TrustClass", "InputChannel"}
    return {name for name, obj in inspect.getmembers(T, inspect.isclass)
            if obj.__module__ == T.__name__ and name not in public}


def test_every_protected_trust_class_is_on_the_bridge_deny_list() -> None:
    assert _protected_trust_types() <= B.PROTECTED_TYPE_NAMES


@pytest.mark.parametrize("cls", [T.ProtectedCaseContext, T.RawSensitiveInput])
def test_a_real_protected_object_is_refused(cls: type) -> None:
    fields = {f.name: None for f in dataclasses.fields(cls)} if dataclasses.is_dataclass(cls) else {}
    obj = object.__new__(cls)
    for name in fields:
        object.__setattr__(obj, name, None)
    with pytest.raises(B.BridgeError, match="protected"):
        B.assert_public({"x": obj})


def test_the_protected_case_fields_are_on_the_key_deny_list() -> None:
    names = {f.name for f in dataclasses.fields(T.ProtectedCaseContext)}
    assert {"case_id_internal", "demographics"} <= names
    assert {"case_id_internal", "demographics"} <= B.PROTECTED_KEYS


def test_c1_doc_ids_and_licences_of_the_source_registry_are_valid_bridge_identities() -> None:
    registry = load_source_registry()
    assert registry.records
    for record in registry.records.values():
        identity = B.PaperIdentity(pmcid=record.doc_id)
        assert identity.c1_doc_id == record.doc_id
        B.SourceProvenance(source="mao.corpus.registry", source_revision=registry.schema, sha256=record.sha256,
                           license_id=record.license_id, redistributable=decide(record.license_id).redistributable,
                           attribution=B.Attribution(authors=(), title=record.doc_id))


def test_the_public_trust_class_spelling_is_the_trust_model_enum_name() -> None:
    """BX-7: the bridge encodes the trust class by enum NAME."""
    assert B.PUBLIC_TRUST_CLASS == T.TrustClass.PUBLIC_EVIDENCE.name


def test_a_protected_object_cannot_be_laundered_into_a_public_string_field() -> None:
    """BX-1: the reviewer's probe - a ProtectedCaseContext subclass placed in a public text field."""

    class Sub(T.ProtectedCaseContext):  # type: ignore[misc]
        def __str__(self) -> str:
            return "an innocent title"

    obj = object.__new__(Sub)
    raw = {"schema": B.BRIDGE_SCHEMA, "trust_class": B.PUBLIC_TRUST_CLASS, "identity": {"pmcid": "PMC1"},
           "provenance": {"source": "s", "source_revision": "r", "sha256": "a" * 64, "license_id": "CC-BY-4.0",
                          "redistributable": True, "attribution": {"authors": [], "title": obj}}}
    with pytest.raises(B.BridgeError, match="protected trust type 'ProtectedCaseContext'"):
        B.PublicResearchRecord.from_dict(raw)
