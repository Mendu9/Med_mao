"""The Lab store: a directory of canonical JSON records under ``reports/w9/`` (tracked, content-free).

Layout (resolution R1)::

    reports/w9/lab/datasets/*.json          dataset records (mao.evallab.dataset/1.0.0)
    reports/w9/lab/benchmarks.json          BenchmarkRegistry entries
    reports/w9/lab/imported/**.json         imported EXP-1 and decision records (history)
    reports/w9/lab/import_manifest.json     sources -> records reconciliation
    reports/w9/lab/history.json             regression history
    reports/w9/lab/arenas.json              arenas: datasets, incumbents, experiments, history
    reports/w9/lab/regression/*.json        Phase-1 corpus regression EXP-1 records (L9A, resolution R3)
    reports/w9/lab/promotion/*.json         promotion PROPOSALS
    reports/w9/residuals/**/experiment*.json   W9-native EXP-1 records
    reports/w9/runs/*.jsonl                 RE-1 run files

The store is read here without side effects; the UI reads it read-only. Every EXP-1 record is
re-validated on load, and a record that fails is reported, never silently shown.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mao.evallab.canonical import REPO_ROOT
from mao.evallab.experiment import EXPERIMENT_SCHEMA, problems

W9_ROOT = REPO_ROOT / "reports" / "w9"
LAB = W9_ROOT / "lab"
DECISION_SCHEMA = "mao.evallab.decision/1.0.0"


@dataclass
class LabStore:
    root: Path = W9_ROOT
    experiments: dict[str, dict[str, Any]] = field(default_factory=dict)
    decisions: dict[str, dict[str, Any]] = field(default_factory=dict)
    invalid: dict[str, list[str]] = field(default_factory=dict)

    @property
    def lab(self) -> Path:
        return self.root / "lab"

    def _json(self, path: Path) -> Any:
        return json.loads(path.read_text(encoding="utf-8"))

    def load(self) -> LabStore:
        paths = (sorted((self.lab / "imported").rglob("*.json")) + sorted((self.lab / "regression").glob("*.json"))
                 + sorted((self.root / "residuals").rglob("*.json")))
        for path in paths:
            data = self._json(path)
            rows = data if isinstance(data, list) else [data]
            for row in rows:
                if not isinstance(row, Mapping):
                    continue
                if row.get("schema") == EXPERIMENT_SCHEMA:
                    found = problems(row)
                    key = str(row.get("experiment_id"))
                    if found:
                        self.invalid[f"{path.relative_to(self.root).as_posix()}#{key}"] = found
                    else:
                        self.experiments[key] = dict(row)
                elif row.get("schema") == DECISION_SCHEMA:
                    self.decisions[str(row.get("record_id"))] = dict(row)
        return self

    def optional(self, name: str) -> Any:
        path = self.lab / name
        return self._json(path) if path.exists() else None

    def datasets(self) -> list[dict[str, Any]]:
        return [self._json(p) for p in sorted((self.lab / "datasets").glob("*.json"))]

    def promotions(self) -> list[dict[str, Any]]:
        return [self._json(p) for p in sorted((self.lab / "promotion").glob("*.json"))]

    def by_arena(self) -> dict[str, list[dict[str, Any]]]:
        out: dict[str, list[dict[str, Any]]] = {}
        for exp in self.experiments.values():
            out.setdefault(str(exp["arena"]), []).append(exp)
        return {k: sorted(v, key=lambda e: str(e["experiment_id"])) for k, v in sorted(out.items())}


def load_store(root: Path = W9_ROOT) -> LabStore:
    return LabStore(root=root).load()


__all__ = ["DECISION_SCHEMA", "LAB", "W9_ROOT", "LabStore", "load_store"]
