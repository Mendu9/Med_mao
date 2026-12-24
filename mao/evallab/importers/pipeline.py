"""The import pipeline: sources -> pinned records -> import manifest + regression history.

One importer per source family (resolution R2):

* ``decision_matrix``  reports/w7/promotion/retrieval_decision_matrix.json: every row -> one imported
  EXP-1 record (decision and rationale verbatim; the enum class by a declared mapping); owner
  decisions -> decision records.
* ``markdown``  every table row of the W4-W7 / W7-S1 decision documents -> one decision record
  (cells verbatim, keyed by header); rows the parser cannot parse are reported.
* ``comparisons``  every JSON run report carrying ``comparisons`` in the mao.eval.comparison shape
  (and the W7-S1 per-arm deltas) -> one comparison record per comparison, deltas verbatim.
* ``run_reports``  every JSON report / run record (incl. reports/baseline.json and its checkpoint)
  -> one source record (schema, generated time, git sha, bias statement).
* ``history``  the declared history points (``history_spec``) resolved by selector into pinned values.

``docs/ai-control/**`` is never a source (local-only).
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from mao.evallab.canonical import REPO_ROOT, SourcePin, pin_source, read_pinned, write_canonical
from mao.evallab.experiment import EXPERIMENT_SCHEMA, NOT_IN_SOURCE, problems
from mao.evallab.history import HistoryPoint, document
from mao.evallab.identity import PROMOTED_PACKAGE, DatasetIdentity, format_identity
from mao.evallab.importers.markdown_tables import parse_tables
from mao.evallab.importers.select import SelectorError, resolve
from mao.evallab.store import DECISION_SCHEMA

IMPORT_MANIFEST_SCHEMA = "mao.evallab.import_manifest/1.0.0"
COMPARISON_SCHEMA = "mao.evallab.imported_comparison/1.0.0"
SOURCE_RECORD_SCHEMA = "mao.evallab.imported_source/1.0.0"

MATRIX = "reports/w7/promotion/retrieval_decision_matrix.json"
MARKDOWN_SOURCES: tuple[tuple[str, str], ...] = (
    ("w4", "reports/w4/graph/README.md"),
    ("w5", "reports/w5/vector/TOPOLOGY_DECISION.md"),
    ("w6", "reports/w6/DECISIONS.md"),
    ("w7", "reports/w7/DECISIONS.md"),
    ("w7s1", "reports/w7/RETRIEVAL_PROMOTION_DECISION.md"),
    ("w7s1", "reports/w7s1/evalset/CONSTRUCTION.md"),
)
RUN_REPORT_GLOBS: tuple[str, ...] = (
    "reports/baseline.json", "reports/baseline.checkpoint.jsonl",
    "reports/w4/**/*.json", "reports/w5/**/*.json", "reports/w6/**/*.json", "reports/w7/**/*.json",
    "reports/w7s1/ablation/*.json", "reports/w7s1/graph/*.json", "reports/w7s1/rerank/*.json",
    "reports/w7s1/sufficiency/*.json", "reports/w7s1/evalset/evalset.json",
    "reports/w7s1/judgments/agreement_r*.json",
)

VERBATIM_ONLY = "VERBATIM_ONLY"  # a recorded design decision with no promotion-outcome class
#: Declared mapping of verbatim decision text to the EXP-1 decision enum (ordered; first match wins).
#: Text that matches none is REPORTED as unmapped, not guessed.
DECISION_RULES: tuple[tuple[str, str], ...] = (
    (r"^RETAIN", "RETAIN_INCUMBENT"),
    (r"^KEEP\b", "RETAIN_INCUMBENT"),
    (r"^HELD\b|^HOLD\b", "HOLD"),
    (r"^REJECT", "REJECT"),
    (r"^local-only REJECTED", "REJECT"),
    (r"^OFF THE REQUEST PATH", "REJECT"),
    (r"^RETIRE \(none\)", VERBATIM_ONLY),
    (r"^RETIRE\b", "REJECT"),
    (r"^HELPS\b", "HOLD"),
    (r"^NOT PROMOTED\b", "HOLD"),
    (r"^NOT RE-RUN\b", "NOT_MEASURABLE"),
    (r"^PROMOTE", "PROMOTE"),
    (r"^INCONCLUSIVE", "INCONCLUSIVE"),
)
#: Arena of a decision-matrix row, by its component text (ordered; first match wins).
MATRIX_ARENAS: tuple[tuple[str, str], ...] = (
    (r"^A - frozen control", "retrieval"),
    (r"^B - ontology", "ontology"),
    (r"^C - NER \+ entity linking", "ontology"),
    (r"^[DE] - bounded", "graph"),
    (r"^graph build", "graph"),
    (r"sufficiency|^G7-2", "sufficiency"),
    (r"reranker", "reranking"),
)
_OWNER_DECISION = re.compile(r"\b(S1-E\d)\b")


def classify(rules: Sequence[tuple[str, str]], text: str) -> str | None:
    for pattern, value in rules:
        if re.search(pattern, text.strip(), re.IGNORECASE):
            return value
    return None


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-")[:60] or "x"


# --------------------------------------------------------------------------- decision matrix


def import_matrix(root: Path = REPO_ROOT) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    pin = pin_source(MATRIX, root)
    doc = json.loads(read_pinned(pin, root).decode("utf-8"))
    records: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    unparsed: list[dict[str, Any]] = []
    for i, row in enumerate(doc.get("rows") or []):
        component = str(row.get("component", ""))
        decision_text = str(row.get("decision", ""))
        arena = classify(MATRIX_ARENAS, component)
        decision = classify(DECISION_RULES, decision_text)
        if arena is None or decision is None or decision == VERBATIM_ONLY:
            unparsed.append({"pointer": f"/rows/{i}", "reason": f"unmapped arena={arena} decision={decision}",
                             "component": component, "decision": decision_text})
            continue
        metric_key = next((k for k in ("metrics_held_out_vs_A", "metrics_held_out", "metrics") if k in row), None)
        evalset = (row.get("dataset") or {}).get("evalset_sha256")
        dataset = (format_identity(DatasetIdentity("w7s1-evalset", "1.0.0", evalset, "held_out"))
                   if evalset else NOT_IN_SOURCE)
        record = {
            "schema": EXPERIMENT_SCHEMA, "origin": "import", "experiment_id": f"exp:{arena}/w7s1.matrix-r{i:02d}@1",
            "arena": arena, "question": f"W7-S1 decision matrix: {component}", "dataset": dataset,
            "candidates": [PROMOTED_PACKAGE, str(row.get("candidate", NOT_IN_SOURCE))],
            "manifests": NOT_IN_SOURCE, "code_sha": NOT_IN_SOURCE, "environment": NOT_IN_SOURCE,
            "metrics": ({str(row.get("candidate")): {"held_out": row[metric_key]}} if metric_key else
                        {str(row.get("candidate")): {"held_out": {}}}),
            "metrics_pointer": f"/rows/{i}/{metric_key}" if metric_key else None,
            "latency_resources_cost": row.get("latency", NOT_IN_SOURCE),
            "decision": decision, "decision_verbatim": decision_text,
            "rationale": row.get("rationale", NOT_IN_SOURCE),
            "limitations": list(row.get("limitations") or []),
            "residual_destination": row.get("retest_destination", NOT_IN_SOURCE),
            "run_refs": NOT_IN_SOURCE, "selection_rule_declared_at": NOT_IN_SOURCE,
            "decision_refs": [f"decision:w7s1/{m}" for m in sorted(set(_OWNER_DECISION.findall(decision_text)))],
            "sources": [pin.as_dict()], "source_pointer": f"/rows/{i}",
            "source_context": {"contract": doc.get("contract"), "contract_baseline_sha": doc.get("baseline")},
        }
        found = problems(record)
        if found:
            unparsed.append({"pointer": f"/rows/{i}", "reason": "; ".join(found)})
            continue
        records.append(record)
    for key, text in sorted((doc.get("owner_decisions") or {}).items()):
        decisions.append({"schema": DECISION_SCHEMA, "record_id": f"w7s1/{_slug(key)}",
                          "identity": f"decision:w7s1/{_slug(key)}", "kind": "owner_decision",
                          "text": text, "source": pin.as_dict(), "pointer": f"/owner_decisions/{key}"})
    return records, decisions, unparsed


# --------------------------------------------------------------------------- markdown decision tables


def _row_kind(header: Sequence[str]) -> str:
    low = [h.lower() for h in header]
    if any(h.startswith("decision") for h in low):
        return "decision"
    if "disposition" in low:
        return "disposition"
    if "severity" in low or "destination" in low or any("re-test" in h for h in low):
        return "residual"
    return "evidence"


def import_markdown(family: str, path: str, root: Path = REPO_ROOT) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pin = pin_source(path, root)
    text = read_pinned(pin, root).decode("utf-8")
    tables = parse_tables(text)
    records: list[dict[str, Any]] = []
    unparsed: list[dict[str, Any]] = []
    stem = _slug(Path(path).stem)
    for t in tables:
        kind = _row_kind(t.header)
        for r, (line, cells) in enumerate(t.rows):
            rid = f"{family}/{stem}.t{t.index:02d}.r{r:02d}"
            row = dict(zip(t.header, cells, strict=True))
            record: dict[str, Any] = {
                "schema": DECISION_SCHEMA, "record_id": rid, "identity": f"decision:{rid}", "kind": kind,
                "table": {"index": t.index, "heading": t.heading, "header": t.header}, "cells": row,
                "line": line, "source": pin.as_dict(),
            }
            if kind == "decision":
                col = next(h for h in t.header if h.lower().startswith("decision"))
                verbatim = re.sub(r"[*`]", "", row[col]).strip()
                record["decision_verbatim"] = row[col]
                record["decision_class"] = classify(DECISION_RULES, verbatim) or VERBATIM_ONLY
            records.append(record)
        for u in t.unparsed:
            unparsed.append({**u, "table": t.index, "heading": t.heading})
    summary = {"source": pin.as_dict(), "family": family, "importer": "markdown", "tables": len(tables),
               "rows_found": sum(len(t.rows) + len(t.unparsed) for t in tables), "records": len(records),
               "unparsed": unparsed,
               "verbatim_only_decisions": [r["record_id"] for r in records
                                           if r.get("decision_class") == VERBATIM_ONLY]}
    return records, summary


# --------------------------------------------------------------------------- comparisons and run reports


def _is_comparison(c: Any) -> bool:
    return isinstance(c, Mapping) and {"baseline", "candidate", "deltas"} <= set(c)


def import_comparisons(pin: SourcePin, doc: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    comps = doc.get("comparisons") if isinstance(doc, Mapping) else None
    if isinstance(comps, list):
        for i, c in enumerate(comps):
            if _is_comparison(c):
                out.append({"schema": COMPARISON_SCHEMA, "source": pin.as_dict(), "pointer": f"/comparisons/{i}",
                            "baseline": c["baseline"], "candidate": c["candidate"],
                            "subset_id": c.get("subset_id"), "verdict": c.get("verdict"),
                            "benchmark_fingerprint": c.get("benchmark_fingerprint"), "deltas": c["deltas"]})
    if isinstance(doc, Mapping) and isinstance(doc.get("held_out_vs_A"), Mapping):  # W7-S1 ablation / rerank
        for arm, deltas in sorted(doc["held_out_vs_A"].items()):
            out.append({"schema": COMPARISON_SCHEMA, "source": pin.as_dict(), "pointer": f"/held_out_vs_A/{arm}",
                        "baseline": "A", "candidate": arm, "subset_id": "w7s1-evalset held_out",
                        "verdict": None, "benchmark_fingerprint": doc.get("evalset_sha256"),
                        "deltas": deltas})
    return out


def _source_record(pin: SourcePin, doc: Any) -> dict[str, Any]:
    meta = doc if isinstance(doc, Mapping) else {}
    return {"schema": SOURCE_RECORD_SCHEMA, "source": pin.as_dict(), "report_schema": meta.get("schema"),
            "generated_utc": meta.get("generated_utc"), "git_sha": meta.get("git_sha") or meta.get("code_head"),
            "benchmark_id": meta.get("benchmark_id"), "bias_exposed": meta.get("bias_exposed"),
            "keys": sorted(meta)[:40] if meta else []}


def run_report_paths(root: Path = REPO_ROOT) -> list[str]:
    seen: set[str] = set()
    for pattern in RUN_REPORT_GLOBS:
        for p in sorted(root.glob(pattern)):
            if p.is_file() and "docs/ai-control" not in p.as_posix():
                seen.add(p.relative_to(root).as_posix())
    return sorted(seen)


def _load(pin: SourcePin, root: Path) -> Any:
    raw = read_pinned(pin, root).decode("utf-8")
    if pin.path.endswith(".jsonl"):
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    return json.loads(raw)


# --------------------------------------------------------------------------- history


def build_history(spec: Iterable[Mapping[str, Any]], root: Path = REPO_ROOT
                  ) -> tuple[list[HistoryPoint], list[dict[str, Any]]]:
    points: list[HistoryPoint] = []
    unresolved: list[dict[str, Any]] = []
    cache: dict[str, tuple[SourcePin, Any]] = {}
    for item in spec:
        path = str(item["source"])
        if path not in cache:
            p = pin_source(path, root)
            cache[path] = (p, _load(p, root))
        pin, doc = cache[path]
        try:
            value, pointer = resolve(doc, item["select"])
        except SelectorError as exc:
            unresolved.append({"item": dict(item), "reason": str(exc)})
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            unresolved.append({"item": dict(item), "reason": f"value at {pointer} is not a number"})
            continue
        points.append(HistoryPoint(item["arena"], item["stage"], item["incumbent"], item["benchmark"],
                                   item["metric"], float(value), pin.as_dict(), pointer, item.get("note", ""),
                                   item.get("direction", "higher")))
    return points, unresolved


# --------------------------------------------------------------------------- orchestration


def run_import(out_dir: Path, root: Path = REPO_ROOT) -> dict[str, Any]:
    """Import every source family into ``out_dir`` (reports/w9/lab) and return the manifest."""
    from mao.evallab.importers.history_spec import HISTORY_SPEC

    imported = out_dir / "imported"
    sources: list[dict[str, Any]] = []

    exp_records, owner, matrix_unparsed = import_matrix(root)
    write_canonical(imported / "w7s1" / "decision_matrix.experiments.json", exp_records)
    write_canonical(imported / "w7s1" / "owner_decisions.json", owner)
    matrix_rows = len(json.loads(read_pinned(pin_source(MATRIX, root), root))["rows"])
    sources.append({"source": pin_source(MATRIX, root).as_dict(), "family": "w7s1", "importer": "decision_matrix",
                    "rows_found": matrix_rows, "records": len(exp_records), "owner_decisions": len(owner),
                    "unparsed": matrix_unparsed})

    for family, path in MARKDOWN_SOURCES:
        records, summary = import_markdown(family, path, root)
        write_canonical(imported / family / f"{_slug(Path(path).name)}.decisions.json", records)
        sources.append(summary)

    comparisons_total = 0
    run_sources: list[dict[str, Any]] = []
    for path in run_report_paths(root):
        pin = pin_source(path, root)
        try:
            doc = _load(pin, root)
        except (ValueError, UnicodeDecodeError) as exc:
            sources.append({"source": pin.as_dict(), "family": path.split("/")[1], "importer": "run_reports",
                            "records": 0, "unparsed": [{"reason": f"not parseable: {exc}"}]})
            continue
        comps = import_comparisons(pin, doc)
        family = path.split("/")[1] if path.count("/") > 1 else "baseline"
        if comps:
            write_canonical(imported / family / "comparisons" / f"{_slug(path.replace('/', '__'))}.json", comps)
            comparisons_total += len(comps)
        run_sources.append(_source_record(pin, doc))
        sources.append({"source": pin.as_dict(), "family": family, "importer": "run_reports",
                        "records": 1 + len(comps), "comparisons": len(comps), "unparsed": []})
    write_canonical(imported / "run_reports.json", run_sources)

    points, unresolved = build_history(HISTORY_SPEC, root)
    write_canonical(out_dir / "history.json", {**document(points), "unresolved": unresolved})

    md = [s for s in sources if s["importer"] == "markdown"]
    manifest = {
        "schema": IMPORT_MANIFEST_SCHEMA,
        "rule": "import, not reconstruction: every record pinned (path, sha256 of LF-normalised content, git blob); "
                "unparsed rows reported, never hand-typed; docs/ai-control/** is not a source",
        "sources": sources,
        "reconciliation": {
            "decision_matrix": {"rows": matrix_rows, "experiment_records": len(exp_records),
                                "unparsed": len(matrix_unparsed), "owner_decisions": len(owner)},
            "markdown": {"files": len(md), "tables": sum(s["tables"] for s in md),
                         "rows_found": sum(s["rows_found"] for s in md), "records": sum(s["records"] for s in md),
                         "unparsed": sum(len(s["unparsed"]) for s in md),
                         "verbatim_only_decisions": sum(len(s["verbatim_only_decisions"]) for s in md)},
            "run_reports": {"files": len(run_sources), "comparisons": comparisons_total},
            "history": {"points": len(points), "unresolved": len(unresolved)},
        },
    }
    write_canonical(out_dir / "import_manifest.json", manifest)
    return manifest


__all__ = ["COMPARISON_SCHEMA", "DECISION_RULES", "IMPORT_MANIFEST_SCHEMA", "MARKDOWN_SOURCES", "MATRIX",
           "MATRIX_ARENAS", "build_history", "classify", "import_comparisons", "import_markdown", "import_matrix",
           "run_import", "run_report_paths"]
