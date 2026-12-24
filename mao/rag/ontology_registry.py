"""P2-10: the ontology / terminology / knowledge-graph source registry.

One typed, frozen entry per external or hand-authored vocabulary the code uses
to put nodes, edges or synonyms into the entity graph or into a query. Each
entry states what the source is, which version is used (or, honestly, that none
is pinned), which canonical-ID namespace it contributes, what is known about its
license (cited, or ``unverified``), which subtrees/domains are taken, where
synonyms and mappings come from, how terms are normalised, how often it changes,
where in the code it is loaded, and whether loading it reaches the network.

This module DESCRIBES sources; it never loads one. It imports only the standard
library — no pronto, no networkx, no HTTP client — and reads code as text (AST),
never by importing the loaders. ``tests/rag/test_ontology_registry.py`` pins
that, and pins the two directions that keep the registry honest:

* every ontology/KG URL literal, every function that calls ``pronto.Ontology``
  or references such a URL, and every function that writes a constant
  ``source=``/``edge_type=`` tag into the graph must be registered
  (:func:`find_undeclared`), and
* every registered loader, URL and tag must still exist in the code
  (:func:`find_stale`).

The hand-authored fast-path synonym table inside
``mao/rag/retrieval/graph.py::_expand_query_with_synonyms`` is a source too. It
is versioned here by the SHA-256 of its content, in order, because the fast path
takes the first matching term: reordering it changes behaviour.

``manifests/ontology.manifest.json`` is this registry rendered to JSON
(:class:`OntologyManifest`). It is NOT one of the four C6 index-manifest kinds
and is not registered in ``mao.artifacts.index_manifest.MANIFEST_FILENAMES``.
Regenerate with ``python -m mao.rag.ontology_registry --write``.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REGISTRY_SCHEMA = "mao.rag.ontology_registry/1.0.0"
MANIFEST_SCHEMA = "mao.artifacts.ontology_manifest/1.0.0"
MANIFEST_ID = "mao-ontology-v1"

_REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = _REPO_ROOT / "manifests" / "ontology.manifest.json"

UNPINNED_FLOATING_PURL = "unpinned (floating purl)"
UNVERIFIED = "unverified"

KIND_ONTOLOGY = "ontology"
KIND_KNOWLEDGE_GRAPH = "knowledge_graph"
KIND_SYNONYM_TABLE = "synonym_table"
KIND_ENTITY_EXTRACTOR = "entity_extractor"
KIND_RELATION_VOCABULARY = "relation_vocabulary"
SOURCE_KINDS: frozenset[str] = frozenset({
    KIND_ONTOLOGY, KIND_KNOWLEDGE_GRAPH, KIND_SYNONYM_TABLE, KIND_ENTITY_EXTRACTOR,
    KIND_RELATION_VOCABULARY,
})

#: URL literals in the scanned code that are NOT ontology/KG sources, each with
#: the reason. Deliberately a short explicit list: anything else is a finding.
NON_SOURCE_URLS: Mapping[str, str] = {
    "http://localhost:8080/chat": (
        "the local MAO API endpoint printed as a usage example by the ingest scripts' "
        "__main__ blocks; not a data source"
    ),
}

#: Where the fast-path synonym table lives, and its pinned identity. Changing the
#: table fails tests/rag/test_ontology_registry.py until these are updated.
FASTPATH_TABLE_FILE = "mao/rag/retrieval/graph.py"
FASTPATH_TABLE_FUNCTION = "_expand_query_with_synonyms"
FASTPATH_TABLE_NAME = "_SYNONYMS"
FASTPATH_TABLE_VERSION = "1.0.0"
FASTPATH_TABLE_SHA256 = "0a2916724fce0b023b0dbf3e5b18500f276117e98c75cd8dd96a6eb21b1f1d32"


class OntologyRegistryError(ValueError):
    """The registry, its manifest, or the code it describes is inconsistent."""


# --------------------------------------------------------------------------- types


@dataclass(frozen=True)
class OntologySource:
    """One ontology, terminology, synonym table, extractor or KG the code uses."""

    source_id: str
    system: str
    kind: str
    version: str
    pinned: bool
    namespace: str
    canonical_id_attribute: str
    urls: tuple[str, ...]
    license: str
    license_evidence: str
    access: str
    domains: tuple[str, ...]
    synonym_source: str
    mapping_source: str
    normalization_policy: str
    update_cadence: str
    loaders: tuple[str, ...]
    graph_source_tags: tuple[str, ...]
    graph_edge_types: tuple[str, ...]
    network_at_build_time: bool
    network_at_query_time: bool
    content_sha256: str | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        if self.kind not in SOURCE_KINDS:
            raise OntologyRegistryError(f"{self.source_id}: kind {self.kind!r} not in {sorted(SOURCE_KINDS)}")
        for name in ("urls", "domains", "loaders", "graph_source_tags", "graph_edge_types"):
            if not isinstance(getattr(self, name), tuple):
                raise OntologyRegistryError(f"{self.source_id}.{name} must be a tuple")
        if self.license_evidence == UNVERIFIED and self.license != UNVERIFIED:
            raise OntologyRegistryError(f"{self.source_id}: a license with no evidence must read {UNVERIFIED!r}")
        if not self.pinned and self.version != UNPINNED_FLOATING_PURL and "unpinned" not in self.version:
            raise OntologyRegistryError(f"{self.source_id}: an unpinned source must say so in its version")

    def as_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "system": self.system,
            "kind": self.kind,
            "version": self.version,
            "pinned": self.pinned,
            "namespace": self.namespace,
            "canonical_id_attribute": self.canonical_id_attribute,
            "urls": list(self.urls),
            "license": self.license,
            "license_evidence": self.license_evidence,
            "access": self.access,
            "domains": list(self.domains),
            "synonym_source": self.synonym_source,
            "mapping_source": self.mapping_source,
            "normalization_policy": self.normalization_policy,
            "update_cadence": self.update_cadence,
            "loaders": list(self.loaders),
            "graph_source_tags": list(self.graph_source_tags),
            "graph_edge_types": list(self.graph_edge_types),
            "network_at_build_time": self.network_at_build_time,
            "network_at_query_time": self.network_at_query_time,
            "content_sha256": self.content_sha256,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> OntologySource:
        tuples = ("urls", "domains", "loaders", "graph_source_tags", "graph_edge_types")
        try:
            values = {name: payload[name] for name in cls.__dataclass_fields__}
        except KeyError as exc:
            raise OntologyRegistryError(f"ontology source entry is missing {exc.args[0]!r}") from exc
        for name in tuples:
            values[name] = tuple(values[name])
        return cls(**values)


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


@dataclass(frozen=True)
class OntologyRegistry:
    """The declared set of sources. Frozen; look up with :meth:`by_id`."""

    sources: tuple[OntologySource, ...]
    schema: str = REGISTRY_SCHEMA

    def __post_init__(self) -> None:
        ids = [source.source_id for source in self.sources]
        if len(ids) != len(set(ids)):
            raise OntologyRegistryError("duplicate source_id in the ontology registry")

    def by_id(self, source_id: str) -> OntologySource:
        for source in self.sources:
            if source.source_id == source_id:
                return source
        raise KeyError(source_id)

    def urls(self) -> frozenset[str]:
        return frozenset(url for source in self.sources for url in source.urls)

    def loaders(self) -> frozenset[str]:
        return frozenset(loader for source in self.sources for loader in source.loaders)

    def graph_tags(self) -> dict[str, frozenset[str]]:
        return {
            "source": frozenset(t for s in self.sources for t in s.graph_source_tags),
            "edge_type": frozenset(t for s in self.sources for t in s.graph_edge_types),
        }

    def as_dict(self) -> dict[str, Any]:
        return {"schema": self.schema, "sources": [source.as_dict() for source in self.sources]}

    def fingerprint(self) -> str:
        return hashlib.sha256(_canonical_json(self.as_dict())).hexdigest()


@dataclass(frozen=True)
class OntologyManifest:
    """The registry as a committed artifact: sources plus a fingerprint over them."""

    manifest_id: str
    schema: str
    registry_schema: str
    registry_fingerprint: str
    sources: tuple[OntologySource, ...]
    notes: str = field(default="")

    @classmethod
    def from_registry(cls, registry: OntologyRegistry) -> OntologyManifest:
        return cls(
            manifest_id=MANIFEST_ID,
            schema=MANIFEST_SCHEMA,
            registry_schema=registry.schema,
            registry_fingerprint=registry.fingerprint(),
            sources=registry.sources,
            notes=(
                "Rendered from mao/rag/ontology_registry.py; not a C6 index-manifest kind. "
                "Describes sources only: nothing here is downloaded, and no version below is "
                "pinned unless 'pinned' is true. Ontology pinning is P2-12."
            ),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "manifest_id": self.manifest_id,
            "schema": self.schema,
            "registry_schema": self.registry_schema,
            "registry_fingerprint": self.registry_fingerprint,
            "notes": self.notes,
            "sources": [source.as_dict() for source in self.sources],
        }

    def to_json(self) -> str:
        return json.dumps(self.as_dict(), indent=2, ensure_ascii=False) + "\n"


def parse_ontology_manifest(payload: Mapping[str, Any]) -> OntologyManifest:
    """Parse a manifest, refusing one whose fingerprint does not match its sources."""
    if payload.get("schema") != MANIFEST_SCHEMA:
        raise OntologyRegistryError(f"not an ontology manifest: schema {payload.get('schema')!r}")
    sources = tuple(OntologySource.from_dict(entry) for entry in payload.get("sources", []))
    registry = OntologyRegistry(sources=sources, schema=str(payload.get("registry_schema")))
    if registry.fingerprint() != payload.get("registry_fingerprint"):
        raise OntologyRegistryError(
            "ontology manifest fingerprint does not match its sources; it was edited by hand "
            "or is stale. Regenerate with `python -m mao.rag.ontology_registry --write`."
        )
    return OntologyManifest(
        manifest_id=str(payload.get("manifest_id")),
        schema=MANIFEST_SCHEMA,
        registry_schema=registry.schema,
        registry_fingerprint=registry.fingerprint(),
        sources=sources,
        notes=str(payload.get("notes", "")),
    )


# --------------------------------------------------------------------------- fast path table


def _find_function(tree: ast.Module, name: str) -> ast.FunctionDef | None:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


def _assignment(node: ast.AST) -> tuple[list[ast.expr], ast.expr | None]:
    """The targets and value of an Assign/AnnAssign, or ([], None) for anything else."""
    if isinstance(node, ast.Assign):
        return list(node.targets), node.value
    if isinstance(node, ast.AnnAssign):
        return [node.target], node.value
    return [], None


def _literal_bound_to(nodes: Iterable[ast.AST], name: str) -> tuple[bool, Any]:
    for node in nodes:
        targets, value = _assignment(node)
        if value is not None and any(isinstance(t, ast.Name) and t.id == name for t in targets):
            return True, ast.literal_eval(value)
    return False, None


def read_fastpath_table(graph_leg_source: str) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """The fast-path synonym table, in order, read from source text (never imported)."""
    function = _find_function(ast.parse(graph_leg_source), FASTPATH_TABLE_FUNCTION)
    if function is not None:
        found, table = _literal_bound_to(ast.walk(function), FASTPATH_TABLE_NAME)
        if found and isinstance(table, dict):
            return tuple((str(term), tuple(str(s) for s in synonyms)) for term, synonyms in table.items())
    raise OntologyRegistryError(
        f"no {FASTPATH_TABLE_NAME} dict literal inside {FASTPATH_TABLE_FUNCTION}() in the given source"
    )


def fastpath_table_digest(table: Sequence[tuple[str, Sequence[str]]]) -> str:
    """SHA-256 over the table IN ORDER (the fast path takes the first matching term)."""
    payload = [[term, list(synonyms)] for term, synonyms in table]
    encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def read_module_literal(module_source: str, name: str) -> Any:
    """A module-level literal (dict/list/tuple/str) assigned to *name*, via AST."""
    found, value = _literal_bound_to(ast.parse(module_source).body, name)
    if not found:
        raise OntologyRegistryError(f"no module-level literal named {name!r}")
    return value


# --------------------------------------------------------------------------- code scan

_URL_RE = re.compile(r"https?://[^\s'\"<>()\\]+")
_GRAPH_WRITERS = frozenset({"add_node", "add_edge"})
_TAG_KEYWORDS = ("source", "edge_type")


def _urls_in(text: str) -> list[str]:
    return [match.rstrip(".,;:") for match in _URL_RE.findall(text)]


@dataclass(frozen=True)
class UrlFinding:
    url: str
    location: str


@dataclass(frozen=True)
class LoaderFinding:
    loader: str
    reason: str
    location: str


@dataclass(frozen=True)
class TagFinding:
    attribute: str
    tag: str
    loader: str
    location: str


@dataclass(frozen=True)
class ScanResult:
    urls: tuple[UrlFinding, ...]
    loaders: tuple[LoaderFinding, ...]
    graph_source_tags: tuple[TagFinding, ...]
    defined_functions: frozenset[str]


def default_scan_files(repo_root: Path = _REPO_ROOT) -> list[Path]:
    """``mao/rag/**/*.py`` and the ``mao/data`` ingesters: where sources enter the code."""
    rag = sorted((repo_root / "mao" / "rag").rglob("*.py"))
    data = sorted((repo_root / "mao" / "data").glob("*.py"))
    # The registry itself is the declaration, not a use: scanning it would find
    # every registered URL in its own constants and make find_stale vacuous.
    this = Path(__file__).resolve()
    return [path for path in rag + data if path.resolve() != this]


def _module_name(path: Path, repo_root: Path) -> str:
    relative = path.resolve().relative_to(repo_root.resolve())
    return ".".join(relative.with_suffix("").parts)


def _defs(tree: ast.Module) -> Iterable[tuple[str, ast.AST]]:
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node.name, node
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    yield f"{node.name}.{item.name}", item


def _module_url_names(tree: ast.Module) -> dict[str, list[str]]:
    bound: dict[str, list[str]] = {}
    for node in tree.body:
        targets, value = _assignment(node)
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            urls = _urls_in(value.value)
            for target in targets:
                if urls and isinstance(target, ast.Name):
                    bound[target.id] = urls
    return bound


def _is_ontology_call(node: ast.Call) -> bool:
    func = node.func
    return (isinstance(func, ast.Name) and func.id == "Ontology") or (
        isinstance(func, ast.Attribute) and func.attr == "Ontology"
    )


def _scan_def(
    loader: str, definition: ast.AST, url_names: Mapping[str, list[str]], where: str
) -> tuple[list[LoaderFinding], list[TagFinding]]:
    reasons: list[LoaderFinding] = []
    tags: list[TagFinding] = []
    for node in ast.walk(definition):
        line = getattr(node, "lineno", 0)
        location = f"{where}:{line}"
        if isinstance(node, ast.Call) and _is_ontology_call(node):
            reasons.append(LoaderFinding(loader, "calls pronto.Ontology", location))
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            for url in _urls_in(node.value):
                if url not in NON_SOURCE_URLS:
                    reasons.append(LoaderFinding(loader, f"contains source URL {url}", location))
        if isinstance(node, ast.Name) and node.id in url_names:
            for url in url_names[node.id]:
                if url not in NON_SOURCE_URLS:
                    reasons.append(LoaderFinding(loader, f"references {node.id} ({url})", location))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _GRAPH_WRITERS
        ):
            for keyword in node.keywords:
                if (
                    keyword.arg in _TAG_KEYWORDS
                    and isinstance(keyword.value, ast.Constant)
                    and isinstance(keyword.value.value, str)
                ):
                    tags.append(TagFinding(keyword.arg, keyword.value.value, loader, location))
                    reasons.append(
                        LoaderFinding(loader, f"writes graph {keyword.arg}={keyword.value.value!r}", location)
                    )
    return reasons, tags


def scan_files(paths: Iterable[Path], *, repo_root: Path = _REPO_ROOT) -> ScanResult:
    """AST scan: URL literals, loader functions, and constant graph tags."""
    urls: list[UrlFinding] = []
    loaders: list[LoaderFinding] = []
    tags: list[TagFinding] = []
    defined: set[str] = set()
    for path in paths:
        module = _module_name(path, repo_root)
        where = path.resolve().relative_to(repo_root.resolve()).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                urls.extend(UrlFinding(url, f"{where}:{node.lineno}") for url in _urls_in(node.value))
        url_names = _module_url_names(tree)
        for qualname, definition in _defs(tree):
            loader = f"{module}:{qualname}"
            defined.add(loader)
            found_reasons, found_tags = _scan_def(loader, definition, url_names, where)
            loaders.extend(found_reasons)
            tags.extend(found_tags)
    return ScanResult(tuple(urls), tuple(loaders), tuple(tags), frozenset(defined))


def find_undeclared(
    registry: OntologyRegistry, paths: Iterable[Path], *, repo_root: Path = _REPO_ROOT
) -> list[str]:
    """Every source URL, loader and graph tag in *paths* the registry does not declare."""
    scan = scan_files(paths, repo_root=repo_root)
    registered_urls = registry.urls()
    registered_loaders = registry.loaders()
    registered_tags = registry.graph_tags()
    problems: list[str] = []
    for url_finding in scan.urls:
        if url_finding.url not in registered_urls and url_finding.url not in NON_SOURCE_URLS:
            problems.append(f"undeclared source URL {url_finding.url!r} at {url_finding.location}")
    for loader_finding in scan.loaders:
        if loader_finding.loader not in registered_loaders:
            problems.append(
                f"undeclared loader {loader_finding.loader} ({loader_finding.reason}) at {loader_finding.location}"
            )
    for tag in scan.graph_source_tags:
        if tag.tag not in registered_tags[tag.attribute]:
            problems.append(
                f"undeclared graph {tag.attribute} tag {tag.tag!r} written by {tag.loader} at {tag.location}"
            )
    return sorted(set(problems))


def find_stale(
    registry: OntologyRegistry, paths: Iterable[Path], *, repo_root: Path = _REPO_ROOT
) -> list[str]:
    """Every registered loader, URL and graph tag that no longer exists in *paths*."""
    scan = scan_files(paths, repo_root=repo_root)
    found_urls = {finding.url for finding in scan.urls}
    found_tags = {(finding.attribute, finding.tag) for finding in scan.graph_source_tags}
    problems: list[str] = []
    for source in registry.sources:
        for loader in source.loaders:
            if loader not in scan.defined_functions:
                problems.append(f"{source.source_id}: registered loader {loader} is not defined")
        for url in source.urls:
            if url not in found_urls:
                problems.append(f"{source.source_id}: registered URL {url} does not occur in the code")
        for attribute, values in (("source", source.graph_source_tags), ("edge_type", source.graph_edge_types)):
            for tag in values:
                if (attribute, tag) not in found_tags:
                    problems.append(f"{source.source_id}: registered graph {attribute} tag {tag!r} is never written")
    return sorted(problems)


# --------------------------------------------------------------------------- the registry

_OBO_HPO = "http://purl.obolibrary.org/obo/hp.obo"
_OBO_MONDO = "http://purl.obolibrary.org/obo/mondo.obo"
_PRIMEKG = "https://dataverse.harvard.edu/api/access/datafile/6180620"
_ALZKB = "https://zenodo.org/records/13647592"

_NO_NETWORK_REQUIRED_NOTE = (
    "Only mao.data.ingest_knowledge_bases:run (CLI, or the background task behind "
    "mao/api/routes/ingestion.py) triggers this at build time; nothing on the query path does."
)

REGISTRY = OntologyRegistry(
    sources=(
        OntologySource(
            source_id="hpo",
            system="Human Phenotype Ontology (HPO), OBO format, parsed with pronto",
            kind=KIND_ONTOLOGY,
            version=UNPINNED_FLOATING_PURL,
            pinned=False,
            namespace="HP: CURIEs (e.g. HP:0002511); the node key IS the CURIE",
            canonical_id_attribute="ontology_id",
            urls=(_OBO_HPO,),
            license=UNVERIFIED,
            license_evidence=UNVERIFIED,
            access=(
                "public HTTP GET of the floating purl by pronto.Ontology() at build time; no auth; "
                "pronto is declared in requirements.txt (pronto>=2.5.0) and the loader returns 0 "
                "nodes when it is not importable"
            ),
            domains=(
                "subtree HP:0002511 (alzheimer)", "subtree HP:0001297 (stroke)",
                "subtree HP:0000726 (dementia, always loaded)",
                "subtree HP:0100543 (cognitive, always loaded)",
            ),
            synonym_source="none stored: load_hpo_subgraph writes term names only, no synonyms",
            mapping_source="is_a edges to direct superclasses that are already loaded; no cross-ontology xrefs",
            normalization_policy=(
                "node key = term.id; name = term.name or the id; no case folding; build_synonym_map "
                "maps name.lower() -> name"
            ),
            update_cadence="upstream-controlled; each build takes whatever the purl resolves to (unpinned)",
            loaders=("mao.rag.ontology_loader:load_hpo_subgraph", "mao.data.ingest_knowledge_bases:run"),
            graph_source_tags=("hpo",),
            graph_edge_types=("ontology",),
            network_at_build_time=True,
            network_at_query_time=False,
            notes=_NO_NETWORK_REQUIRED_NOTE + " Edge type 'ontology' is NOT declared in "
            "manifests/graph.manifest.json, so a graph carrying these edges is refused at load.",
        ),
        OntologySource(
            source_id="mondo",
            system="Mondo Disease Ontology (MONDO), OBO format, parsed with pronto",
            kind=KIND_ONTOLOGY,
            version=UNPINNED_FLOATING_PURL,
            pinned=False,
            namespace="MONDO: CURIEs (e.g. MONDO:0004975); the node key IS the CURIE",
            canonical_id_attribute="ontology_id",
            urls=(_OBO_MONDO,),
            license="CC-BY-4.0",
            license_evidence=(
                "repo: (G4-8) https://github.com/monarch-initiative/mondo/blob/master/LICENSE is the "
                "'Creative Commons Attribution 4.0 International' licence text (read 2026-09-25). The "
                "purl itself is unpinned, so this cites the project's licence, not a pinned release's"
            ),
            access="public HTTP GET of the floating purl by pronto.Ontology() at build time; no auth",
            domains=(
                "subtree MONDO:0004975 (alzheimer)", "subtree MONDO:0005098 (stroke)",
                "subtree MONDO:0002254 (vascular_dementia)", "subtree MONDO:0005180 (parkinson)",
            ),
            synonym_source=(
                "MONDO term synonyms (term.synonyms descriptions) stored raw on the node attribute "
                "'synonyms'; consumed at query time by build_synonym_map -> retrieval.graph._expand_query "
                "(up to 5 canonical names appended)"
            ),
            mapping_source="is_a edges to direct superclasses that are already loaded; no xrefs followed",
            normalization_policy=(
                "node key = term.id; name = term.name; synonyms lowercased into the synonym map, each "
                "mapping to the canonical name"
            ),
            update_cadence="upstream-controlled; each build takes whatever the purl resolves to (unpinned)",
            loaders=(
                "mao.rag.ontology_loader:load_mondo_diseases",
                "mao.rag.ontology_loader:build_synonym_map",
                "mao.rag.retrieval.graph:_expand_query",
                "mao.data.ingest_knowledge_bases:run",
            ),
            graph_source_tags=("mondo",),
            graph_edge_types=("ontology",),
            network_at_build_time=True,
            network_at_query_time=False,
            notes=_NO_NETWORK_REQUIRED_NOTE,
        ),
        OntologySource(
            source_id="primekg",
            system="PrimeKG precision-medicine knowledge graph (kg.csv), Harvard Dataverse",
            kind=KIND_KNOWLEDGE_GRAPH,
            version="unpinned (fixed Dataverse datafile id 6180620; no checksum verified)",
            pinned=False,
            namespace=(
                "source-native ids in the x_id/y_id columns, heterogeneous per x_source/y_source; the "
                "node KEY is the display name, not an id"
            ),
            canonical_id_attribute="primekg_id",
            urls=(_PRIMEKG,),
            license=UNVERIFIED,
            license_evidence=UNVERIFIED,
            access=(
                "public HTTP GET (requests, streamed, ~370 MB) by download_primekg at build time; skipped "
                "when mao/data/primekg/kg.csv already exists"
            ),
            domains=(
                "node types: disease, drug, gene/protein, effect/phenotype, biological_process, pathway",
                "name keywords: alzheimer, dementia, cognitive, amyloid, tau, apoe, stroke, ischemi, "
                "hemorrhag, cerebrovascular, cerebral, neurodegenerat, parkinson, epilep, multiple sclerosis",
                "at most 500,000 filtered rows",
            ),
            synonym_source="none",
            mapping_source="PrimeKG's own edges; relation = display_relation (falls back to relation)",
            normalization_policy=(
                "node key = x_name/y_name verbatim (str()); no case folding; first writer wins on node "
                "attributes because an existing node is never updated"
            ),
            update_cadence="manual re-download only; the datafile id is fixed in code",
            loaders=(
                "mao.rag.kg_loader:download_primekg",
                "mao.rag.kg_loader:load_primekg",
                "mao.data.ingest_knowledge_bases:run",
            ),
            graph_source_tags=("primekg",),
            graph_edge_types=("kg",),
            network_at_build_time=True,
            network_at_query_time=False,
            notes=_NO_NETWORK_REQUIRED_NOTE,
        ),
        OntologySource(
            source_id="alzkb",
            system="AlzKB v2.0 CSV exports (Zenodo record 13647592)",
            kind=KIND_KNOWLEDGE_GRAPH,
            version="unpinned (whatever CSVs are placed in mao/data/alzkb; record 13647592 named in code)",
            pinned=False,
            namespace="AlzKB node id column (id / nodeId / name); the node KEY is the name",
            canonical_id_attribute="alzkb_id",
            urls=(_ALZKB,),
            license=UNVERIFIED,
            license_evidence=UNVERIFIED,
            access=(
                "manual download by an operator into mao/data/alzkb; the loader reads local CSVs and "
                "makes no network call (the URL appears only in docstrings and log text)"
            ),
            domains=("whole export as provided (no domain filter applied)",),
            synonym_source="none",
            mapping_source="AlzKB's own edge files; relation = the edges_<type>.csv file stem",
            normalization_policy=(
                "node key = name/label verbatim; edge endpoints are the raw source/target column values, "
                "which are ids while nodes are keyed by name, so an edge endpoint need not coincide with "
                "a loaded node"
            ),
            update_cadence="manual",
            loaders=("mao.rag.kg_loader:load_alzkb", "mao.data.ingest_knowledge_bases:run"),
            graph_source_tags=("alzkb",),
            graph_edge_types=("kg",),
            network_at_build_time=False,
            network_at_query_time=False,
        ),
        OntologySource(
            source_id="fastpath_synonyms",
            system="hand-authored biomedical fast-path synonym table (retrieval/graph.py)",
            kind=KIND_SYNONYM_TABLE,
            version=f"{FASTPATH_TABLE_VERSION} (content sha256:{FASTPATH_TABLE_SHA256})",
            pinned=True,
            namespace="none: surface strings, no canonical IDs",
            canonical_id_attribute="none",
            urls=(),
            license="repo-authored (the repository carries no LICENSE file)",
            license_evidence=f"repo:{FASTPATH_TABLE_FILE}",
            access="in-repo literal; no I/O",
            domains=(
                "alzheimer cluster", "stroke abbreviations", "pharmacology/treatment",
                "biomarkers/diagnostics", "clinical-trial/study-design terms", "genetics",
            ),
            synonym_source=f"{FASTPATH_TABLE_FILE}::{FASTPATH_TABLE_FUNCTION}.{FASTPATH_TABLE_NAME}",
            mapping_source="none",
            normalization_policy=(
                "case-insensitive substring match of each term on the raw query, in table order; the "
                "FIRST matching term appends its FIRST synonym only, unless that synonym is already in "
                "the query; at most one group per query"
            ),
            update_cadence="changes only by code edit; pinned by content digest in tests",
            loaders=(
                "mao.rag.retrieval.graph:_expand_query_with_synonyms",
                "mao.rag.retrieval.graph:_expand_query",
            ),
            graph_source_tags=(),
            graph_edge_types=(),
            network_at_build_time=False,
            network_at_query_time=False,
            content_sha256=FASTPATH_TABLE_SHA256,
        ),
        OntologySource(
            source_id="ner_cooccurrence",
            system=(
                "spaCy NER for the co-occurrence entity graph: scispaCy en_ner_bc5cdr_md, falling back to "
                "en_core_sci_lg, then en_core_web_sm (+ regex biomedical patterns)"
            ),
            kind=KIND_ENTITY_EXTRACTOR,
            version=(
                "unpinned (whichever model is installed first in the fallback order; requirements.txt "
                "pins only en_core_web_sm 3.8.0)"
            ),
            pinned=False,
            namespace=(
                "none: node key is the normalised entity text; node_type is the model's label scheme "
                "(BC5CDR: DISEASE / CHEMICAL)"
            ),
            canonical_id_attribute="none",
            urls=(),
            license=UNVERIFIED,
            license_evidence=UNVERIFIED,
            access="locally installed spaCy model packages; the loader makes no network call",
            domains=("whatever the ingested documents mention",),
            synonym_source="none",
            mapping_source="none: sentence-level co-occurrence, relation 'co-occurs_with'",
            normalization_policy=(
                "graph_builder._normalize_entity on each entity; graph_builder.clean_graph drops "
                "non-biomedical nodes at every load_graph()"
            ),
            update_cadence="changes when a different spaCy model is installed",
            loaders=(
                "mao.rag.graph_builder:build_graph_from_documents",
                "mao.rag.graph_builder:_load_nlp",
                "mao.rag.graph_builder:extract_entities",
            ),
            graph_source_tags=("document",),
            graph_edge_types=("co-occurrence",),
            network_at_build_time=False,
            network_at_query_time=False,
            notes=(
                "extract_entities also runs at query time (pipeline step 5), locally. The edge "
                "attribute source=doc_id written by build_graph_from_documents does not survive "
                "serialisation: networkx.node_link_data writes the endpoint under the same key."
            ),
        ),
        OntologySource(
            source_id="llm_triple_relations",
            system="LLM-extracted semantic triples over a closed relation vocabulary (triple_extractor)",
            kind=KIND_RELATION_VOCABULARY,
            version="unpinned (repo-authored VALID_RELATIONS literal; extraction model resolved by the gateway)",
            pinned=False,
            namespace="none: relation names from VALID_RELATIONS; entities are surface strings",
            canonical_id_attribute="none",
            urls=(),
            license="repo-authored (the repository carries no LICENSE file)",
            license_evidence="repo:mao/rag/triple_extractor.py",
            access=(
                "model gateway call (ModelRole.EXTRACTION_FAST, purpose EXTRACTION) during "
                "mao.data.ingest_alzheimers; egress via the approved gateway"
            ),
            domains=("whatever the ingested chunks mention",),
            synonym_source="none",
            mapping_source="relation normalised to VALID_RELATIONS by substring match",
            normalization_policy="entities verbatim from the model output; relation lowercased, spaces/hyphens -> _",
            update_cadence="changes by code edit or by a gateway model change",
            loaders=(
                "mao.rag.triple_extractor:extract_triples",
                "mao.rag.triple_extractor:add_triples_to_graph",
            ),
            graph_source_tags=(),
            graph_edge_types=("extracted", "semantic"),
            network_at_build_time=True,
            network_at_query_time=False,
            notes=(
                "Edge type 'semantic' is NOT declared in manifests/graph.manifest.json, so a graph "
                "carrying these edges is refused at load. add_node also writes edge_type='extracted' "
                "as a NODE attribute."
            ),
        ),
    )
)


# --------------------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render or check manifests/ontology.manifest.json")
    parser.add_argument("--write", action="store_true", help="write the manifest")
    args = parser.parse_args(argv)
    rendered = OntologyManifest.from_registry(REGISTRY).to_json()
    if args.write:
        MANIFEST_PATH.write_text(rendered, encoding="utf-8", newline="\n")
        print(f"wrote {MANIFEST_PATH}")
        return 0
    current = MANIFEST_PATH.read_text(encoding="utf-8") if MANIFEST_PATH.exists() else ""
    if json.loads(current or "{}") != json.loads(rendered):
        print("manifests/ontology.manifest.json is stale", file=sys.stderr)
        return 1
    print("ontology manifest is current")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
