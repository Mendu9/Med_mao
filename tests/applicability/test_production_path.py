"""The production-path assertions of contract s.6 and s.14 (G-04), and the s.12 "not wired" obligation.

`SafeSynthesisContext` carries no per-field provenance, so "exclusions and the allergy precaution read only
caller-only fields" is a property of the production PATH, not of the type. It is asserted here structurally:

  * `SafeSynthesisContext` is constructed at exactly one site in mao/, `compile_synthesis_context`;
  * `ProtectedCaseContext` is constructed at exactly one site in mao/, `case_from_facts`;
  * `CALLER_ONLY` in mao/trust/handoff/effective.py contains `allergies` and `conditions`;
  * `EffectiveProjection.resolve` yields nothing EXTRACTED for either field, whatever the document says.

And s.12: no production code supplies an intent. Nothing outside mao/applicability imports the engine at all, so
every production path has `intent = None` by construction.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from tests.applicability import harness as H

MAO = H.ROOT / "mao"
PRODUCTION_TREES = (MAO, H.ROOT / "app", H.ROOT / "scripts")


def _parsed(root: Path):
    for path in sorted(root.rglob("*.py")):
        yield path, ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _construction_sites(class_name: str) -> list[tuple[str, str]]:
    sites = []
    for path, tree in _parsed(MAO):
        for function in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))] + [tree]:
            body = function.body if function is not tree else [
                n for n in tree.body if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
            for statement in body:
                for node in ast.walk(statement):
                    if isinstance(node, ast.Call):
                        called = node.func.id if isinstance(node.func, ast.Name) else (
                            node.func.attr if isinstance(node.func, ast.Attribute) else None)
                        if called == class_name:
                            owner = function.name if function is not tree else "<module>"
                            sites.append((path.relative_to(H.ROOT).as_posix(), owner))
    return sorted(set(sites))


def test_safe_synthesis_context_is_constructed_only_by_compile_synthesis_context() -> None:
    assert _construction_sites("SafeSynthesisContext") == [
        ("mao/trust/handoff/compiler.py", "compile_synthesis_context")]


def test_protected_case_context_is_constructed_only_by_case_from_facts() -> None:
    assert _construction_sites("ProtectedCaseContext") == [("mao/trust/handoff/compiler.py", "case_from_facts")]


def test_the_site_scanner_sees_a_construction(tmp_path) -> None:
    tree = ast.parse("def f():\n    return SafeSynthesisContext(context_id='x', clinical_question='q')\n")
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "SafeSynthesisContext"]
    assert len(calls) == 1


def test_caller_only_contains_both_exclusion_fields() -> None:
    from mao.applicability.model import EXCLUSION_FIELDS
    from mao.trust.handoff.effective import CALLER_ONLY, EXTRACT_BACKED

    assert EXCLUSION_FIELDS == ("allergies", "conditions")
    assert set(EXCLUSION_FIELDS) <= set(CALLER_ONLY)
    assert not set(EXCLUSION_FIELDS) & set(EXTRACT_BACKED)


_DOCUMENTS = [
    "Penicillin allergy - anaphylaxis\nType 2 diabetes mellitus\nHeart failure\nAged 81\nDonepezil 5mg od\n",
    "Allergies: penicillin, latex\nPMH: hypertension; atrial fibrillation\nHR 36\nMMSE 22/30\n",
    "No known drug allergies.\nConditions: COPD, CKD stage 3\n",
]


@pytest.mark.parametrize("document", _DOCUMENTS)
@pytest.mark.parametrize("structured", [None, {}, {"allergies": "synallergen_x", "conditions": "syncondition_x; y"},
                                        {"medications": "syndrug_x 5 mg"}])
def test_resolve_yields_nothing_extracted_for_allergies_or_conditions(document: str, structured) -> None:
    from mao.trust.handoff.effective import EffectiveProjection, FieldSource
    from mao.trust.handoff.extract import extract

    facts = extract(document)
    projection = EffectiveProjection.resolve(facts, structured)
    for name in ("allergies", "conditions"):
        resolved = projection.field(name)
        assert resolved is not None
        assert resolved.source is not FieldSource.EXTRACTED
        assert resolved.displaced == ()
        stated = (structured or {}).get(name)
        if stated:
            assert resolved.source is FieldSource.CALLER_STRUCTURED
            assert resolved.values == tuple(v.strip() for v in stated.split(";") if v.strip())
        else:
            assert resolved.source is FieldSource.ABSENT and resolved.values == ()


@pytest.mark.parametrize("structured", [None, {"allergies": "synallergen_x", "conditions": "syncondition_x"}])
def test_the_case_carries_only_the_callers_allergies_and_conditions(structured) -> None:
    """Through the real `case_from_facts`: whatever the document says, the two fields are the caller's or empty."""
    from mao.trust.handoff.compiler import case_from_facts
    from mao.trust.handoff.extract import extract

    for document in _DOCUMENTS:
        case = case_from_facts(extract(document), structured=structured)
        if structured:
            assert (case.allergies, case.conditions) == (("synallergen_x",), ("syncondition_x",))
        else:
            assert (case.allergies, case.conditions) == ((), ())


def _imports_of(tree: ast.AST) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
            found |= {f"{node.module}.{alias.name}" for alias in node.names}
    return found


def test_no_production_module_imports_the_engine() -> None:
    importers = []
    for root in PRODUCTION_TREES:
        if not root.exists():
            continue
        for path, tree in _parsed(root):
            if path.is_relative_to(MAO / "applicability"):
                continue
            if any(name == "mao.applicability" or name.startswith("mao.applicability.") for name in _imports_of(tree)):
                importers.append(path.relative_to(H.ROOT).as_posix())
    for top in ("app.py", "gunicorn.conf.py", "setup.py"):
        path = H.ROOT / top
        if path.exists() and any(n.startswith("mao.applicability") for n in _imports_of(ast.parse(path.read_text(
                encoding="utf-8")))):
            importers.append(top)
    assert importers == []


def test_no_production_code_constructs_a_research_intent() -> None:
    """With no importer (above), no production call can reach `assess`; and nothing, not even the engine itself,
    constructs an intent, so the only intent that can ever exist is one a test or a future authorized caller built."""
    offenders = []
    for root in PRODUCTION_TREES:
        if not root.exists():
            continue
        for path, tree in _parsed(root):
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                called = node.func.id if isinstance(node.func, ast.Name) else (
                    node.func.attr if isinstance(node.func, ast.Attribute) else "")
                if called == "ResearchIntent":
                    offenders.append(path.relative_to(H.ROOT).as_posix())
    assert offenders == []


def test_the_engine_imports_only_the_standard_library_and_the_trust_classes() -> None:
    import sys

    allowed_first_party = {"mao.trust.classes", "mao.applicability"}
    for path, tree in _parsed(MAO / "applicability"):
        for name in _imports_of(tree):
            top = name.split(".")[0]
            if top == "mao":
                assert any(name == a or name.startswith(a + ".") for a in allowed_first_party), (path.name, name)
            else:
                assert top in sys.stdlib_module_names or top == "__future__", (path.name, name)
