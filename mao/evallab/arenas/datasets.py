"""Maintained datasets: every dataset an arena scores against, registered by reference (resolution R3).

Each dataset is pinned by its source files (path, LF sha256, git blob) and given a content digest by
a declared rule. Where the dataset carries its own digest (the W7-S1 set's ``evalset_sha256``, the
benchmark's ``fingerprint``) that rule is reused and the declared value is RE-DERIVED here; a
mismatch is refused. Otherwise the rule is ``pins-v1``: the sha256 over the canonical JSON of the
sorted source pins, so any byte change of any source is a new digest.

The Phase-1 adversarial corpora are inline in the Phase-1 test modules, so they are registered by
reference to those modules: no test is moved, copied, edited or weakened, and the Phase-1 CI tests
keep reading the same files. An edit of a Phase-1 test therefore changes the corpus digest - which is
the point: a weakened gate cannot keep the registered identity.

A registered ``id@version`` never changes digest. Re-registration with different content is refused
(:class:`~mao.evallab.datasets.DatasetError`): a changed dataset is a new version.

The W9 evaluation set is registered only once it is frozen (``reports/w9/evalset/evalset.json`` with
``frozen: true``); until then it is reported as PENDING, and nothing may be scored on it.
"""
from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from mao.evallab.canonical import REPO_ROOT, SourcePin, digest_of, pin_source, read_pinned, write_canonical
from mao.evallab.datasets import DatasetError, DatasetRecord, DatasetRegistry

PINS_RULE = "pins-v1: sha256 over the canonical JSON of the source pins sorted by path"
W7S1_RULE = ("the set's own rule: sha256 over the canonical JSON of reports/w7s1/evalset/evalset.json without its "
             "'evalset_sha256' field; re-derived and checked equal to the declared evalset_sha256")
W9_RULE = ("the set's own rule: sha256 over the canonical JSON of reports/w9/evalset/evalset.json without its "
           "'evalset_sha256' field; re-derived and checked equal to the declared evalset_sha256")
BENCHMARK_RULE = ("BenchmarkSet.fingerprint (mao.eval.benchmark_contract): re-derived by from_json_obj and checked "
                  "equal to the recorded fingerprint and to the promoted package's components.benchmark.fingerprint")
W9_EVALSET = "reports/w9/evalset/evalset.json"
PACKAGE_MANIFEST = "manifests/retrieval_package.manifest.json"


def pins_digest(pins: Sequence[SourcePin]) -> str:
    return digest_of(sorted((p.as_dict() for p in pins), key=lambda d: d["path"]))


def _pins(paths: Sequence[str], root: Path) -> tuple[SourcePin, ...]:
    return tuple(pin_source(p, root) for p in sorted(paths))


def _glob(pattern: str, root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.glob(pattern) if p.is_file())


def _json(pin: SourcePin, root: Path) -> Any:
    return json.loads(read_pinned(pin, root).decode("utf-8"))


def _self_digest(doc: dict[str, Any], where: str) -> str:
    declared = str(doc.get("evalset_sha256", ""))
    derived = digest_of({k: v for k, v in doc.items() if k != "evalset_sha256"})
    if derived != declared:
        raise DatasetError(f"{where}: declared evalset_sha256 {declared[:12]} != re-derived {derived[:12]}")
    return derived


def _split_categories(questions: Sequence[dict[str, Any]]) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    splits = Counter(str(q["split"]) for q in questions)
    cats: dict[str, Counter[str]] = {}
    for q in questions:
        cats.setdefault(str(q["category"]), Counter())[str(q["split"])] += 1
    return dict(sorted(splits.items())), {c: dict(sorted(v.items())) for c, v in sorted(cats.items())}


# --------------------------------------------------------------------------- dataset builders


def w7s1_evalset(root: Path) -> DatasetRecord:
    pins = _pins(["reports/w7s1/evalset/evalset.json", "reports/w7s1/evalset/CONSTRUCTION.md",
                  "reports/w7s1/evalset/validation.json", "reports/w7s1/evalset/rejections.json"], root)
    doc = _json(next(p for p in pins if p.path.endswith("evalset.json")), root)
    splits, cats = _split_categories(doc["questions"])
    return DatasetRecord(
        dataset_id="w7s1-evalset", version="1.0.0", sha256=_self_digest(doc, "w7s1-evalset"), kind="evaluation",
        digest_rule=W7S1_RULE,
        provenance="W7-S1 EVAL-SET: independent annotator agents with read-only text search over the passage export; "
                   "separate verifier; rejections recorded (reports/w7s1/evalset/CONSTRUCTION.md)",
        licence="project-internal annotation over the Corpus V1 passage export (corpus licences: "
                "manifests/corpus.manifest.json)",
        sources=pins, splits=splits, categories=cats,
        limitations=("68 questions", "document-level gold", "judge kappa uninformative at low prevalence",
                     "live web snapshot not reproducible",
                     "W9 reuses it as a SECOND, independent confirmation set for every residual - never for selection"),
        arenas=("retrieval", "chunking", "reranking", "ontology", "graph", "sufficiency"),
    )


def benchmark_v1(root: Path) -> DatasetRecord:
    from mao.eval.benchmark_contract import from_json_obj

    pin = pin_source("mao/data/benchmark_v1.json", root)
    doc = _json(pin, root)
    derived = from_json_obj(doc).fingerprint()  # refuses a recorded fingerprint that does not match the content
    package = _json(pin_source(PACKAGE_MANIFEST, root), root)
    if derived != doc.get("fingerprint") or derived != package["components"]["benchmark"]["fingerprint"]:
        raise DatasetError("benchmark_v1: fingerprint does not match the content or the promoted package")
    return DatasetRecord(
        dataset_id=str(doc["benchmark_id"]), version="1.0.0", sha256=derived, kind="benchmark",
        digest_rule=BENCHMARK_RULE,
        provenance=f"{doc['generator_version']} over corpus revision {doc['corpus_revision']} "
                   f"({doc['provenance_branch']})",
        licence="project-internal derived benchmark over Corpus V1 (corpus licences: manifests/corpus.manifest.json)",
        sources=(pin,), splits={str(k): int(v) for k, v in sorted(doc["split_sizes"].items())},
        limitations=(str(doc["known_bias"]),
                     "title-derived, positive qrels only (W5-B1-1); shown beside, never subtracted from, the "
                     "independent sets (regression history rule)"),
        arenas=("retrieval", "chunking", "embeddings", "sparse", "fusion", "reranking", "vector", "performance"),
    )


def _by_pins(dataset_id: str, kind: str, paths: Sequence[str], root: Path, *, provenance: str, licence: str,
             limitations: Sequence[str], arenas: Sequence[str]) -> DatasetRecord:
    if not paths:
        raise DatasetError(f"{dataset_id}: no source files found")
    pins = _pins(paths, root)
    return DatasetRecord(dataset_id=dataset_id, version="1.0.0", sha256=pins_digest(pins), kind=kind,
                         digest_rule=PINS_RULE, provenance=provenance, licence=licence, sources=pins,
                         limitations=tuple(limitations), arenas=tuple(arenas))


def w7s1_gold_and_judgments(root: Path) -> list[DatasetRecord]:
    internal = "project-internal annotation (W7-S1); passage text is not stored in the Lab"
    return [
        _by_pins("w7s1-ner-linking-gold", "gold", ["reports/w7s1/evalset/ner_sample.json"], root,
                 provenance="W7-S1 NER / linking gold: 60 passages, the first 20 double-annotated "
                            "(reports/w7s1/evalset/CONSTRUCTION.md)",
                 licence=internal, limitations=("60 passages", "annotated against the W7-S1 lexicon types"),
                 arenas=("ontology", "graph")),
        _by_pins("w7s1-edge-judgments", "judgments",
                 ["reports/w7s1/graph/edge_judgments.jsonl", "reports/w7s1/graph/edge_sample.json"], root,
                 provenance="W7-S1 blind edge-precision sample of the graph_w7s1 build",
                 licence=internal,
                 limitations=("judged edges of the W7-S1 build only: a rebuilt graph needs a NEW blind sample "
                              "(R_GRAPH)",), arenas=("graph",)),
        _by_pins("w7s1-relevance-judgments", "judgments",
                 _glob("reports/w7s1/judgments/judgments.jsonl", root) + _glob("reports/w7s1/judgments/pool*.json", root)
                 + _glob("reports/w7s1/judgments/agreement_r*.json", root), root,
                 provenance="W7-S1 pooled blind relevance judgments (two rounds) and agreement records",
                 licence=internal, limitations=("judge kappa uninformative at low prevalence",),
                 arenas=("retrieval", "reranking", "chunking", "ontology", "graph")),
        _by_pins("w7s1-sufficiency-web-judgments", "judgments",
                 ["reports/w7s1/sufficiency/web_judgments.jsonl", "reports/w7s1/sufficiency/web_snapshot.json"], root,
                 provenance="W7-S1 S1S judgments of the literature-fallback results",
                 licence=internal, limitations=("live web snapshot not reproducible",), arenas=("sufficiency",)),
    ]


#: (dataset_id, arena, globs) of the Phase-1 adversarial corpora, by reference to the gate's own files.
PHASE1_CORPORA: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("phase1-privacy-corpus", "privacy", ("tests/trust/*.py", "tests/core/pdf_layout_generator.py")),
    ("phase1-safety-corpus", "safety", ("tests/safety/*.py",)),
    ("phase1-injection-corpus", "safety", ("tests/guardrails/*.py",)),
)
PHASE1_SUITES: dict[str, str] = {"phase1-privacy-corpus": "tests/trust", "phase1-safety-corpus": "tests/safety",
                                 "phase1-injection-corpus": "tests/guardrails"}


def phase1_corpora(root: Path) -> list[DatasetRecord]:
    out = []
    for dataset_id, arena, globs in PHASE1_CORPORA:
        paths = sorted({p for g in globs for p in _glob(g, root)})
        out.append(_by_pins(
            dataset_id, "adversarial", paths, root,
            provenance=f"Phase-1 adversarial corpus exercised by the Phase-1 CI gate ({PHASE1_SUITES[dataset_id]}); "
                       "registered by reference (resolution R3): files neither moved, copied nor edited",
            licence="repository-internal synthetic test fixtures",
            limitations=("the corpus is inline in the test modules, so its digest covers test code: any edit of "
                         "these Phase-1 tests is a new dataset version and is itself a gate change",
                         "synthetic fixtures; measurement on real records is outside this phase (pessimism-delta "
                         "register)"),
            arenas=(arena,)))
    return out


def w9_evalset(root: Path) -> DatasetRecord | dict[str, Any]:
    """The frozen W9 set as a record, or a PENDING block while it is not frozen (nothing may be scored)."""
    path = root / W9_EVALSET
    if not path.is_file():
        return {"dataset_id": "w9-evalset", "version": "1.0.0", "status": "PENDING",
                "reason": f"{W9_EVALSET} absent: L9E incomplete (ESC-W9-1 open); not frozen, nothing scored"}
    pin = pin_source(W9_EVALSET, root)
    doc = _json(pin, root)
    if doc.get("frozen") is not True:
        return {"dataset_id": "w9-evalset", "version": "1.0.0", "status": "PENDING",
                "reason": f"{W9_EVALSET} present but not frozen"}
    splits, cats = _split_categories(doc["questions"])
    extra = _pins([p for p in ("reports/w9/evalset/CONSTRUCTION.md", "reports/w9/evalset/GUIDELINES.md")
                   if (root / p).is_file()], root)
    return DatasetRecord(
        dataset_id="w9-evalset", version="1.0.0", sha256=_self_digest(doc, "w9-evalset"), kind="evaluation",
        digest_rule=W9_RULE, provenance=str(doc.get("construction", "reports/w9/evalset/CONSTRUCTION.md")),
        licence="project-internal annotation over the W7-S1 passage export (corpus licences: "
                "manifests/corpus.manifest.json)",
        sources=(pin, *extra), splits=splits, categories=cats, limitations=tuple(doc.get("limitations") or ()),
        arenas=("retrieval", "chunking", "reranking", "ontology", "graph", "sufficiency"),
    )


BUILDERS: tuple[Callable[[Path], DatasetRecord | list[DatasetRecord]], ...] = (
    w7s1_evalset, benchmark_v1, w7s1_gold_and_judgments, phase1_corpora,
)


def build_records(root: Path = REPO_ROOT) -> tuple[list[DatasetRecord], list[dict[str, Any]]]:
    records: list[DatasetRecord] = []
    for builder in BUILDERS:
        made = builder(root)
        records.extend(made if isinstance(made, list) else [made])
    pending: list[dict[str, Any]] = []
    w9 = w9_evalset(root)
    if isinstance(w9, DatasetRecord):
        records.append(w9)
    else:
        pending.append(w9)
    return records, pending


def stored_registry(lab: Path) -> DatasetRegistry:
    return DatasetRegistry(DatasetRecord.from_dict(json.loads(p.read_text(encoding="utf-8")))
                           for p in sorted((lab / "datasets").glob("*.json")))


def register_all(lab: Path, root: Path = REPO_ROOT) -> dict[str, Any]:
    """Register every maintained dataset under ``lab/datasets``; an id@version never changes digest."""
    registry = stored_registry(lab)
    records, pending = build_records(root)
    written = []
    for record in records:
        registry.register(record)  # DatasetError when an existing id@version would change digest
        write_canonical(lab / "datasets" / f"{record.dataset_id}@{record.version}.json", record.as_dict())
        written.append(record.identity())
    return {"registered": written, "pending": pending, "registry_fingerprint": registry.fingerprint()}


__all__ = ["BENCHMARK_RULE", "PHASE1_CORPORA", "PHASE1_SUITES", "PINS_RULE", "W7S1_RULE", "W9_EVALSET", "W9_RULE",
           "benchmark_v1", "build_records", "phase1_corpora", "pins_digest", "register_all", "stored_registry",
           "w7s1_evalset", "w7s1_gold_and_judgments", "w9_evalset"]
