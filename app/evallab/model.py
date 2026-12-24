"""What each Evaluation Lab view shows, as plain data (no Streamlit import; read-only).

A view is a list of :class:`Section`: a title plus table rows, or a note. Every number shown comes
from the store (``reports/w9``) as written by the importers, the dataset registry and the arena build;
nothing here computes a metric. Cells are rendered as strings so mixed-type columns display as stored.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

from mao.evallab.arenas.spec import ARENAS, SURFACE_VIEWS
from mao.evallab.store import W9_ROOT, LabStore

Row = dict[str, str]
_ARENA_BY_SLUG = {a.slug: a for a in ARENAS}
#: view -> the arenas it shows (from the arena declarations), in declaration order
VIEW_ARENAS: dict[str, list[str]] = {v: [a.slug for a in ARENAS if a.view == v] for v in SURFACE_VIEWS}

PROMOTION_RULES = (
    "A PROMOTE needs held-out evidence BETTER than the incumbent with no WORSE, the candidate on the Pareto front, "
    "a rollback identity (the incumbent), the retained trust/safety regression green and the declared replication. "
    "Newer, larger or more complex is never a reason. Inside W9 a promotion is only PROPOSED; it is applied, if at "
    "all, at the Group-D Join after control-plane authorization (mao.evallab.experiment)."
)


@dataclass
class Section:
    title: str
    rows: list[Row] = field(default_factory=list)
    note: str = ""


def _cell(value: Any, limit: int = 240) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _rows(items: Iterable[Mapping[str, Any]]) -> list[Row]:
    return [{str(k): _cell(v) for k, v in item.items()} for item in items]


class LabModel:
    """Loads the store once; every accessor is a pure read."""

    def __init__(self, root: Path = W9_ROOT) -> None:
        self.root = root
        self.store = LabStore(root=root).load()

    def _json(self, name: str) -> Any:
        path = self.store.lab / name
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    @cached_property
    def arenas(self) -> dict[str, Any]:
        return self._json("arenas.json") or {"arenas": {}, "unassigned": {}, "invalid": {}}

    @cached_property
    def history(self) -> dict[str, Any]:
        return self._json("history.json") or {"arenas": {}, "regressions": []}

    @cached_property
    def datasets(self) -> dict[str, dict[str, Any]]:
        return {d["identity"]: d for d in self.store.datasets()}

    @cached_property
    def comparisons(self) -> dict[tuple[str, str], dict[str, Any]]:
        out: dict[tuple[str, str], dict[str, Any]] = {}
        for path in sorted((self.store.lab / "imported").rglob("comparisons/*.json")):
            for c in json.loads(path.read_text(encoding="utf-8")):
                out[(c["source"]["path"], c["pointer"])] = c
        return out

    # ------------------------------------------------------------------ sections

    def arena_sections(self, slug: str) -> list[Section]:
        a = self.arenas["arenas"].get(slug)
        name = _ARENA_BY_SLUG[slug].name
        if a is None:
            return [Section(name, note="arenas.json has no entry for this arena: run `w9_lab.py arenas`.")]
        inc = a["incumbent"]
        out = [Section(f"{name} — incumbent",
                       [{"pointer": p, "value": _cell(v)} for p, v in inc["values"].items()],
                       note="; ".join(x for x in (inc.get("note", ""),
                                                  f"pinned: {inc['source']['path']} "
                                                  f"sha256 {inc['source']['sha256'][:12]}" if inc.get("source") else "")
                                      if x))]
        if a.get("corpora"):
            out.append(Section("Knowledge-base artifacts", _rows(
                {"id": c["id"], "source / artifact": (c.get("source") or {}).get("path") or c.get("artifact"),
                 "sha256": ((c.get("source") or {}).get("sha256") or c.get("sha256", ""))[:16], "note": c["note"]}
                for c in a["corpora"])))
        out.append(Section("Datasets", _rows(
            {"identity": i, "kind": self.datasets.get(i, {}).get("kind"), "splits": self.datasets.get(i, {}).get("splits"),
             "limitations": self.datasets.get(i, {}).get("limitations")} for i in a["datasets"]),
            note="" if a["datasets"] else "no registered dataset for this arena"))
        if a["pending_datasets"]:
            out.append(Section("Pending datasets (not frozen: nothing may be scored on them)", _rows(a["pending_datasets"])))
        out.append(Section("Benchmarks", [{"identity": b} for b in a["benchmarks"]]))
        out.append(Section("Experiments (EXP-1)", self.experiment_rows(e["experiment_id"] for e in a["experiments"]),
                           note="" if a["experiments"] else "no EXP-1 record in this arena yet"))
        out.append(Section("Imported decisions", self.decision_rows(a["decisions"])))
        out.append(Section("Imported comparisons", self.comparison_rows(a["comparisons"])))
        out.append(Section("Regression history", self.history_rows([slug]),
                           note=f"{a['history']['points']} points; regressions: {len(a['history']['regressions'])}"))
        if a["promotions"]:
            out.append(Section("Promotion proposals", [{"record_id": str(p)} for p in a["promotions"]]))
        return out

    def experiment_rows(self, ids: Iterable[str]) -> list[Row]:
        rows = []
        for i in ids:
            e = self.store.experiments.get(i)
            if e is not None:
                rows.append({"experiment_id": i, "origin": e.get("origin", "native"), "decision": e["decision"],
                             "dataset": e["dataset"], "rationale": e["rationale"],
                             "limitations": e["limitations"], "destination": e["residual_destination"]})
        return _rows(rows)

    def decision_rows(self, ids: Iterable[str]) -> list[Row]:
        rows = []
        for rid in ids:
            d = self.store.decisions[rid]
            header = (d.get("table") or {}).get("header") or []
            cells = d.get("cells") or {}
            rows.append({"record_id": rid, "kind": d["kind"], "class": d.get("decision_class", ""),
                         "label": cells.get(header[0], "") if header else d.get("text", ""),
                         "row": {h: cells.get(h) for h in header[1:]} if header else "",
                         "source": f"{d['source']['path']}:{d.get('line', d.get('pointer', ''))}"})
        return _rows(rows)

    def comparison_rows(self, refs: Iterable[Mapping[str, Any]]) -> list[Row]:
        rows = []
        for ref in refs:
            c = self.comparisons.get((ref["source"], ref["pointer"]), {})
            rows.append({"candidate": ref["candidate"], "baseline": ref["baseline"], "verdict": ref.get("verdict"),
                         "subset": c.get("subset_id"), "deltas": c.get("deltas"),
                         "source": f"{ref['source']}#{ref['pointer']}"})
        return _rows(rows)

    def history_rows(self, slugs: Iterable[str]) -> list[Row]:
        rows = []
        for slug in slugs:
            for p in self.history["arenas"].get(slug, []):
                rows.append({"arena": slug, "stage": p["stage"], "incumbent": p["incumbent"],
                             "benchmark": p["benchmark"], "metric": p["metric"], "value": p["value"],
                             "source": f"{p['source']['path']}#{p['pointer']}"})
        return _rows(rows)

    # ------------------------------------------------------------------ views

    def overview(self) -> list[Section]:
        arenas = self.arenas["arenas"]
        counts = [{"arena": _ARENA_BY_SLUG[s].name, "view": a["view"], "datasets": len(a["datasets"]),
                   "pending datasets": len(a["pending_datasets"]), "experiments": len(a["experiments"]),
                   "decisions": len(a["decisions"]), "comparisons": len(a["comparisons"]),
                   "history points": a["history"]["points"]} for s, a in arenas.items()]
        pending: list[dict[str, Any]] = next((a["pending_datasets"] for a in arenas.values()
                                              if a["pending_datasets"]), [])
        manifest = self._json("import_manifest.json") or {}
        return [
            Section("Arenas", _rows(counts)),
            Section("W9 evaluation set", _rows(pending) if pending else [],
                    note="" if pending else "w9-evalset is registered (frozen): see Datasets in each arena"),
            Section("Import reconciliation", _rows({"importer": k, "counts": v}
                                                  for k, v in (manifest.get("reconciliation") or {}).items())),
            Section("Store integrity", [{"invalid EXP-1 records": str(len(self.store.invalid)),
                                         "unassigned decisions": str(len(self.arenas["unassigned"].get("decisions", []))),
                                         "unassigned comparisons": str(len(self.arenas["unassigned"].get("comparisons", [])))}],
                    note="an invalid record is reported here, never shown as evidence"),
        ]

    def latency_cost_rows(self, keyword: str) -> list[Row]:
        rows = []
        for i, e in sorted(self.store.experiments.items()):
            lrc = e.get("latency_resources_cost")
            if lrc and lrc != "NOT_IN_SOURCE":
                rows.append({"experiment_id": i, "decision": e["decision"], "latency_resources_cost": lrc})
        for rid, d in sorted(self.store.decisions.items()):
            cols = [h for h in ((d.get("table") or {}).get("header") or []) if keyword in h.lower()]
            if cols:
                rows.append({"experiment_id": rid, "decision": d.get("decision_class", d["kind"]),
                             "latency_resources_cost": {h: d["cells"].get(h) for h in cols}})
        return _rows(rows)

    def view(self, name: str) -> list[Section]:
        if name not in SURFACE_VIEWS:
            raise KeyError(f"{name!r} is not a surface view")
        if name == "Overview":
            return self.overview()
        if name == "Regression History":
            regress = self.history.get("regressions", [])
            return [Section("Incumbent per arena, in stage order", self.history_rows(sorted(self.history["arenas"])),
                            note="numbers on different benchmarks are shown side by side, never subtracted"),
                    Section("Regressions (consecutive points, same arena/benchmark/metric)", _rows(regress),
                            note="" if regress else "no regression between consecutive incumbents")]
        if name == "Pareto / promotion rationale":
            pareto = [r for (src, _), r in self.comparisons.items() if src.endswith("eval/pareto.json")]
            pareto_ids = [rid for rid, d in sorted(self.store.decisions.items())
                          if (d.get("table") or {}).get("heading") == "Pareto"]
            proposals = self.store.promotions()
            promotes = [i for i, e in sorted(self.store.experiments.items()) if e["decision"] == "PROMOTE"]
            return [Section("Promotion rules", note=PROMOTION_RULES),
                    Section("Pareto comparisons (imported)", self.comparison_rows(
                        {"source": r["source"]["path"], "pointer": r["pointer"], "candidate": r["candidate"],
                         "baseline": r["baseline"], "verdict": r.get("verdict")} for r in pareto)),
                    Section("Pareto table rows (imported)", self.decision_rows(pareto_ids)),
                    Section("Promotion proposals", _rows(proposals),
                            note="" if proposals else "no promotion proposal recorded in W9"),
                    Section("PROMOTE decisions", self.experiment_rows(promotes),
                            note="" if promotes else "no EXP-1 record decides PROMOTE")]
        if name == "Cost":
            return [Section("Cost evidence", self.latency_cost_rows("cost"),
                            note="acceptable-cost thresholds are declared before measurement; cost numbers are cited "
                                 "only from the Join serial measurement window (S1)")]
        out: list[Section] = []
        for slug in VIEW_ARENAS[name]:
            out.extend(self.arena_sections(slug))
        if name == "Performance":
            out.append(Section("Latency / resource evidence", self.latency_cost_rows("latency"),
                               note="imported W4-W7S1 numbers are history; W9 numbers come only from the Join window"))
        if name == "Privacy":
            register = self._json("pessimism_register.json")
            out.append(Section("Pessimism-delta register", _rows((register or {}).get("items", [])),
                               note="" if register else "built in L9D (reports/w9/lab/pessimism_register.json)"))
        return out


__all__ = ["PROMOTION_RULES", "VIEW_ARENAS", "LabModel", "Section"]
