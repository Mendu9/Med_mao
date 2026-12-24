"""P2-10: every ontology/terminology/KG source the code uses is declared.

The registry is only worth having if it cannot fall silently out of step with
the code. These tests are what stop that:

* every ontology/KG URL literal and every loader in ``mao/rag`` and the
  ``mao/data`` ingesters is registered, found by an AST scan rather than a list
  somebody maintains by hand — and the scan itself is proven to catch a planted
  unregistered source (the guard is guarded);
* the hand-authored fast-path synonym table in ``retrieval/graph.py`` is pinned
  by content digest, so an edit to it fails here until the registry is updated;
* the committed manifest is exactly the registry's rendering;
* the registry module itself imports nothing that can download.
"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from mao.rag import ontology_registry as reg

REPO = Path(__file__).resolve().parents[2]
GRAPH_LEG = REPO / "mao" / "rag" / "retrieval" / "graph.py"


# --------------------------------------------------------------------------- shape


def test_every_source_declares_every_p2_10_field() -> None:
    registry = reg.REGISTRY
    assert registry.sources, "an empty registry declares nothing"
    for source in registry.sources:
        for name in (
            "source_id", "system", "kind", "version", "namespace", "license",
            "license_evidence", "access", "synonym_source", "mapping_source",
            "normalization_policy", "update_cadence",
        ):
            value = getattr(source, name)
            assert isinstance(value, str) and value.strip(), f"{source.source_id}.{name} is empty"
        assert source.domains, f"{source.source_id} declares no domains"
        assert source.loaders, f"{source.source_id} declares no loader"
        assert isinstance(source.network_at_build_time, bool)
        assert isinstance(source.network_at_query_time, bool)
        assert source.kind in reg.SOURCE_KINDS


def test_source_ids_are_unique_and_lookup_works() -> None:
    ids = [s.source_id for s in reg.REGISTRY.sources]
    assert len(ids) == len(set(ids))
    assert reg.REGISTRY.by_id("hpo").system.startswith("Human Phenotype Ontology")
    with pytest.raises(KeyError):
        reg.REGISTRY.by_id("not-a-source")


def test_the_registry_is_frozen() -> None:
    with pytest.raises(FrozenInstanceError):
        reg.REGISTRY.sources[0].version = "1.0"  # type: ignore[misc]
    assert isinstance(reg.REGISTRY.sources, tuple)


def test_floating_purls_are_declared_unpinned_not_versioned() -> None:
    """HPO and MONDO load from floating purls; the registry must not pretend otherwise."""
    for source_id in ("hpo", "mondo"):
        source = reg.REGISTRY.by_id(source_id)
        assert source.version == reg.UNPINNED_FLOATING_PURL
        assert source.pinned is False
        assert source.network_at_build_time is True
        assert any(url.startswith("http://purl.obolibrary.org/obo/") for url in source.urls)


def test_licenses_are_cited_or_marked_unverified() -> None:
    allowed_prefixes = ("repo:", "well-established:", reg.UNVERIFIED)
    for source in reg.REGISTRY.sources:
        assert source.license_evidence.startswith(allowed_prefixes), source.source_id
        if source.license_evidence == reg.UNVERIFIED:
            assert source.license == reg.UNVERIFIED, (
                f"{source.source_id} states a license it has no evidence for"
            )


def test_no_source_reaches_the_network_at_query_time() -> None:
    assert not any(s.network_at_query_time for s in reg.REGISTRY.sources)


@pytest.mark.parametrize(
    ("source_id", "module", "literal"),
    [
        ("hpo", "mao/rag/ontology_loader.py", "_HPO_ROOTS"),
        ("mondo", "mao/rag/ontology_loader.py", "_MONDO_DISEASES"),
        ("primekg", "mao/rag/kg_loader.py", "_DOMAIN_KEYWORDS"),
    ],
)
def test_declared_domains_match_the_loader_constants(source_id: str, module: str, literal: str) -> None:
    """A subtree or keyword added to a loader must be declared, and vice versa."""
    value = reg.read_module_literal((REPO / module).read_text(encoding="utf-8"), literal)
    declared = " | ".join(reg.REGISTRY.by_id(source_id).domains)
    if isinstance(value, dict):
        for name, curie in value.items():
            assert f"subtree {curie} ({name}" in declared, (source_id, curie)
        assert declared.count("subtree ") == len(value)
    else:
        for keyword in value:
            assert keyword in declared, (source_id, keyword)


# --------------------------------------------------------------------------- scan


def test_every_ontology_or_kg_url_and_loader_in_the_code_is_registered() -> None:
    problems = reg.find_undeclared(reg.REGISTRY, reg.default_scan_files(REPO), repo_root=REPO)
    assert problems == [], "\n".join(problems)


def test_every_registered_loader_and_url_still_exists_in_the_code() -> None:
    """The other direction: a registry entry pointing at code that is gone is stale."""
    problems = reg.find_stale(reg.REGISTRY, reg.default_scan_files(REPO), repo_root=REPO)
    assert problems == [], "\n".join(problems)


def test_the_scan_covers_the_known_sources() -> None:
    """If the scan found nothing it would pass vacuously; pin that it sees the real ones."""
    found = reg.scan_files(reg.default_scan_files(REPO), repo_root=REPO)
    urls = {finding.url for finding in found.urls}
    assert "http://purl.obolibrary.org/obo/hp.obo" in urls
    assert "http://purl.obolibrary.org/obo/mondo.obo" in urls
    assert "https://dataverse.harvard.edu/api/access/datafile/6180620" in urls
    assert "https://zenodo.org/records/13647592" in urls
    loaders = {finding.loader for finding in found.loaders}
    assert "mao.rag.ontology_loader:load_hpo_subgraph" in loaders
    assert "mao.rag.kg_loader:load_primekg" in loaders
    tags = {finding.tag for finding in found.graph_source_tags}
    assert {"hpo", "mondo", "primekg", "alzkb", "document"} <= tags


def _planted(tmp_path: Path, body: str) -> Path:
    pkg = tmp_path / "mao" / "rag"
    pkg.mkdir(parents=True)
    path = pkg / "planted_loader.py"
    path.write_text(body, encoding="utf-8")
    return path


def test_guard_the_guard_a_planted_unregistered_url_is_caught(tmp_path: Path) -> None:
    path = _planted(
        tmp_path,
        '_SNOMED_URL = "https://example.org/snomed/release.zip"\n'
        "def fetch(dest):\n"
        "    return _SNOMED_URL + str(dest)\n",
    )
    problems = reg.find_undeclared(reg.REGISTRY, [path], repo_root=tmp_path)
    joined = "\n".join(problems)
    assert "https://example.org/snomed/release.zip" in joined
    assert "mao.rag.planted_loader:fetch" in joined


def test_guard_the_guard_a_planted_pronto_loader_is_caught(tmp_path: Path) -> None:
    path = _planted(
        tmp_path,
        "from pronto import Ontology\n"
        "def load_doid(G, path):\n"
        "    return Ontology(path)\n",
    )
    problems = reg.find_undeclared(reg.REGISTRY, [path], repo_root=tmp_path)
    assert any("mao.rag.planted_loader:load_doid" in p for p in problems)


def test_guard_the_guard_a_planted_graph_source_tag_is_caught(tmp_path: Path) -> None:
    path = _planted(
        tmp_path,
        "def load_hetionet(G, rows):\n"
        "    for a, b in rows:\n"
        "        G.add_edge(a, b, relation='x', source='hetionet', edge_type='kg')\n",
    )
    problems = reg.find_undeclared(reg.REGISTRY, [path], repo_root=tmp_path)
    joined = "\n".join(problems)
    assert "'hetionet'" in joined
    assert "mao.rag.planted_loader:load_hetionet" in joined


def test_a_declared_non_source_url_is_not_a_finding(tmp_path: Path) -> None:
    """The exemption list is explicit and narrow: the local API example only."""
    path = _planted(tmp_path, "def usage():\n    print('curl -X POST http://localhost:8080/chat')\n")
    assert reg.find_undeclared(reg.REGISTRY, [path], repo_root=tmp_path) == []
    assert set(reg.NON_SOURCE_URLS) == {"http://localhost:8080/chat"}


# --------------------------------------------------------------------------- fast path


def test_the_fast_path_synonym_table_digest_is_pinned() -> None:
    table = reg.read_fastpath_table(GRAPH_LEG.read_text(encoding="utf-8"))
    assert reg.fastpath_table_digest(table) == reg.FASTPATH_TABLE_SHA256, (
        "the fast-path synonym table in mao/rag/retrieval/graph.py changed; a change to "
        "it changes every expanded query. Re-version it in mao/rag/ontology_registry.py "
        "(FASTPATH_TABLE_SHA256 and FASTPATH_TABLE_VERSION) and regenerate the manifest."
    )
    source = reg.REGISTRY.by_id("fastpath_synonyms")
    assert reg.FASTPATH_TABLE_SHA256 in source.version
    assert source.content_sha256 == reg.FASTPATH_TABLE_SHA256


def test_guard_the_guard_fast_path_drift_changes_the_digest() -> None:
    text = GRAPH_LEG.read_text(encoding="utf-8")
    table = reg.read_fastpath_table(text)
    drifted = text.replace('"tpa": ["tissue plasminogen activator"', '"tpa": ["alteplase"', 1)
    assert drifted != text
    assert reg.fastpath_table_digest(reg.read_fastpath_table(drifted)) != reg.fastpath_table_digest(table)


def test_fast_path_digest_is_order_sensitive() -> None:
    """The fast path takes the FIRST matching term, so reordering changes behaviour."""
    table = (("a", ("x",)), ("b", ("y",)))
    assert reg.fastpath_table_digest(table) != reg.fastpath_table_digest(tuple(reversed(table)))


def test_reading_the_table_does_not_import_the_graph_leg() -> None:
    table = reg.read_fastpath_table(GRAPH_LEG.read_text(encoding="utf-8"))
    assert len(table) > 10
    assert table[0][0] == "alzheimer"


def test_a_missing_table_is_refused() -> None:
    with pytest.raises(reg.OntologyRegistryError):
        reg.read_fastpath_table("def _expand_query_with_synonyms(q):\n    return q\n")


# --------------------------------------------------------------------------- manifest


def test_the_committed_manifest_is_the_registry_rendering() -> None:
    committed = json.loads(reg.MANIFEST_PATH.read_text(encoding="utf-8"))
    assert committed == reg.OntologyManifest.from_registry(reg.REGISTRY).as_dict(), (
        "manifests/ontology.manifest.json is stale; regenerate it with "
        "`python -m mao.rag.ontology_registry --write`"
    )


def test_the_manifest_round_trips_and_carries_a_fingerprint() -> None:
    manifest = reg.OntologyManifest.from_registry(reg.REGISTRY)
    parsed = reg.parse_ontology_manifest(manifest.as_dict())
    assert parsed == manifest
    assert manifest.registry_fingerprint == reg.REGISTRY.fingerprint()
    assert len(manifest.registry_fingerprint) == 64


def test_a_tampered_manifest_is_refused() -> None:
    payload = reg.OntologyManifest.from_registry(reg.REGISTRY).as_dict()
    payload["sources"][0]["version"] = "2099-01-01"  # type: ignore[index]
    with pytest.raises(reg.OntologyRegistryError):
        reg.parse_ontology_manifest(payload)


def test_the_ontology_manifest_is_not_a_c6_kind() -> None:
    from mao.artifacts.index_manifest import MANIFEST_FILENAMES

    assert "ontology" not in MANIFEST_FILENAMES
    assert reg.MANIFEST_PATH.name not in set(MANIFEST_FILENAMES.values())


# --------------------------------------------------------------------------- no download


_ALLOWED_IMPORTS = frozenset({
    "__future__", "argparse", "ast", "hashlib", "json", "re", "sys", "dataclasses",
    "pathlib", "typing", "collections.abc",
})


def test_the_registry_imports_nothing_that_can_download() -> None:
    tree = ast.parse(Path(reg.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
    assert imported <= _ALLOWED_IMPORTS, sorted(imported - _ALLOWED_IMPORTS)


def test_importing_the_registry_loads_no_network_or_ontology_library() -> None:
    code = (
        "import sys, mao.rag.ontology_registry as r; r.REGISTRY.fingerprint(); "
        "bad = [m for m in ('pronto', 'requests', 'httpx', 'urllib3', 'networkx', "
        "'mao.rag.ontology_loader', 'mao.rag.kg_loader', 'mao.rag.retrieval.graph') "
        "if m in sys.modules]; print(','.join(bad))"
    )
    out = subprocess.run(  # noqa: S603 - fixed argv, local interpreter
        [sys.executable, "-c", code], cwd=str(REPO), capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == ""
