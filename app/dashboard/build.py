"""Build the dashboard bundle from tracked records at one pinned commit.

Every source is read from git objects (``git show <commit>:<path>``), never the working tree, so a bundle is a
function of (commit, spec, builder) and its pins can be re-checked by anyone holding that commit. Values are
copied as stored; nothing is computed except the decision class (``spec.decision_class``) and set membership.
"""
from __future__ import annotations

import json
import re
import subprocess
from functools import cached_property
from pathlib import Path, PurePosixPath
from typing import Any

from app.dashboard import policy
from app.dashboard.pointers import resolve
from app.dashboard.release_tests import landmarks, table_row
from app.dashboard.spec import (FA3, FA4, METRICS, PACKAGE_MANIFEST, PUBLIC_LINEAGE, PUBLIC_REPO_URL,
                                RELEASE_MEASURES, REPORT_INDEX, SPEC, W10_RUNS, Spec, decision_class)

SCHEMA = "mao.dashboard.evidence/1"
BUILDER = "app/dashboard/build.py@2"
PUBLICATION_MANIFEST = "reports/publication/PHASE2_PUBLICATION_MANIFEST.json"
RUN_KEYS = ("run_id", "wave", "kind", "workflow", "label", "n_events", "terminal_state", "sha256")
REPORT_KEYS = ("id", "workstream", "evidence_status", "contract", "integration_state", "canonical_path", "blob")


class BuildError(RuntimeError):
    """The sources do not support the declared record (missing pointer, mixed family, unclassified decision)."""


class GitSource:
    """Read-only access to tracked files at one commit."""

    def __init__(self, repo: Path, commit: str) -> None:
        self.repo = repo
        self.commit = self._git("rev-parse", f"{commit}^{{commit}}").strip()
        self.tree = self._git("rev-parse", f"{self.commit}^{{tree}}").strip()
        self.date = self._git("show", "-s", "--format=%cs", self.commit).strip()
        self._published: dict[str, str] = {}

    def _git(self, *args: str, check: bool = True) -> str:
        done = subprocess.run(["git", "-C", str(self.repo), *args], capture_output=True, check=False)
        if check and done.returncode != 0:
            raise BuildError(f"git {' '.join(args)}: {done.stderr.decode('utf-8', 'replace').strip()}")
        return done.stdout.decode("utf-8") if done.returncode == 0 else ""

    def blob(self, path: str, commit: str | None = None) -> str:
        return self._git("rev-parse", f"{commit or self.commit}:{path}", check=commit is None).strip()

    def text(self, path: str, commit: str | None = None) -> str:
        return self._git("show", f"{commit or self.commit}:{path}", check=commit is None)

    def json(self, path: str) -> Any:
        return json.loads(self.text(path))

    def published(self, path: str) -> bool:
        """True when the public lineage holds this exact blob at the same path."""
        if path not in self._published:
            self._published[path] = self.blob(path, PUBLIC_LINEAGE)
        return self._published[path] == self.blob(path)


class Builder:
    def __init__(self, source: GitSource, spec: Spec = SPEC) -> None:
        self.src = source
        self.spec = spec
        self._docs: dict[str, Any] = {}

    def doc(self, path: str) -> Any:
        if path not in self._docs:
            self._docs[path] = self.src.json(path)
        return self._docs[path]

    def pin(self, path: str, pointers: dict[str, str] | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {"path": path, "blob": self.src.blob(path), "published": self.src.published(path)}
        if pointers:
            out["pointers"] = pointers
        return out

    def extract(self, path: str, fields: dict[str, str]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Resolved values and the pin recording each concrete pointer."""
        values, concrete = {}, {}
        for name, pointer in fields.items():
            try:
                values[name], concrete[name] = resolve(self.doc(path), pointer)
            except LookupError as exc:
                raise BuildError(f"{path} {name}: {exc}") from exc
        return values, self.pin(path, concrete)

    # ------------------------------------------------------------------ sections

    def comparisons(self, final: dict[str, dict[str, Any]] | None = None
                    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """*final*: decision id -> built decision, to resolve each comparison's ``superseded_by``."""
        rows = []
        for c in self.spec.comparisons:
            values, pin = self.extract(c.source, c.fields)
            row = {"id": c.id, "family": c.family, "candidate": c.candidate, "metric": c.metric,
                   "component": c.component, **values, "source": pin}
            if "decision" in values:
                row["decision_class"] = decision_class(values["decision"])
            if c.superseded_by:
                row.update(_superseded(c.superseded_by, final or {}, c.id, c.superseded_note))
            rows.append(row)
        families = []
        for f in self.spec.families:
            members = [r for r in rows if r["family"] == f.id]
            if not members:
                raise BuildError(f"family {f.id} has no comparison")
            agreed = {}
            for key in ("dataset_id", "baseline_id", "n"):
                seen = {json.dumps(r.get(key)) for r in members}
                if len(seen) != 1:
                    raise BuildError(f"family {f.id} mixes {key}: {sorted(seen)} - incomparable records")
                agreed[key] = members[0].get(key)
            families.append({"id": f.id, "view": f.view, "title": f.title, "contract": f.contract,
                             "dataset": f.dataset, "split": f.split, "baseline": f.baseline, "caveat": f.caveat,
                             **agreed})
        return families, rows

    def absolutes(self) -> list[dict[str, Any]]:
        out = []
        for a in self.spec.absolutes:
            values, pin = self.extract(a.source, a.fields)
            out.append({"id": a.id, "view": a.view, "label": a.label, "metric": a.metric, "context": a.context,
                        **values, "source": pin})
        return out

    def line_of(self, path: str, literal: str) -> int:
        """The number of the one line of *path* that holds *literal*."""
        hits = [i for i, line in enumerate(self.src.text(path).splitlines(), start=1) if literal in line]
        if len(hits) != 1:
            raise BuildError(f"{path}: statement {literal[:60]!r} found {len(hits)} times, need exactly 1")
        return hits[0]

    def statements(self) -> list[dict[str, Any]]:
        return [{"id": s.id, "view": s.view, "label": s.label, "literal": s.literal,
                 "line": self.line_of(s.source, s.literal), "source": self.pin(s.source)}
                for s in self.spec.statements]

    def release_tests(self) -> list[dict[str, Any]]:
        """Each release test: its counts by pointer, its bars and statements verbatim, its landmark trials by name."""
        out = []
        for t in self.spec.release_tests:
            run, score, result = (f"{t.folder}/{name}" for name in ("run.json", "score.json", "RESULT.md"))
            head, head_pin = self.extract(run, {"started": "/started", "code": "/code"})
            measures = []
            for mid, (label, block) in RELEASE_MEASURES.items():
                values, pin = self.extract(score, {"count": f"{block}/both", "n": f"{block}/n",
                                                   "ci_low": f"{block}/interval/0", "ci_high": f"{block}/interval/1"})
                measures.append({"id": mid, "label": label, **values, "source": pin})
            text = self.src.text(result)
            try:
                bars = [{"label": name, **table_row(text, f"| {name} | "), "source": self.pin(result)}
                        for name in t.bars]
                named = {**landmarks(text), "source": self.pin(result)}
            except LookupError as exc:
                raise BuildError(f"{result}: {exc}") from exc
            out.append({"id": t.id, "label": t.label, "outcome": t.outcome, **head, "source": head_pin,
                        "measures": measures, "bars": bars, "landmarks": named,
                        "statements": [{"id": sid, "literal": literal, "line": self.line_of(result, literal),
                                        "source": self.pin(result)} for sid, literal in t.statements]})
        return out

    def composition(self) -> list[dict[str, Any]]:
        values, pin = self.extract(PACKAGE_MANIFEST, self.spec.composition)
        if not str(values["status"]).startswith("promoted"):
            raise BuildError(f"{PACKAGE_MANIFEST}: status {values['status']!r} is not a promotion")
        return [{"label": k, "value": v, "source": {**pin, "pointers": {k: pin["pointers"][k]}}}
                for k, v in values.items()]

    def disposition(self, path: str, row_prefix: str) -> dict[str, Any]:
        """The last cell of the one markdown table row that starts with *row_prefix*, emphasis removed."""
        lines = self.src.text(path).splitlines()
        hits = [i for i, line in enumerate(lines, start=1) if line.startswith(row_prefix)]
        if len(hits) != 1:
            raise BuildError(f"{path}: table row {row_prefix!r} found {len(hits)} times, need exactly 1")
        cell = lines[hits[0] - 1].rstrip().rstrip("|").rsplit("|", 1)[-1]
        return {"text": cell.replace("**", "").strip(), "line": hits[0], "source": self.pin(path)}

    def decisions(self) -> list[dict[str, Any]]:
        out = []
        for d in self.spec.decisions:
            values, pin = self.extract(d.source, d.fields)
            row = {"id": d.id, "label": d.label, "group": d.group, **values, "counted": d.counted, "source": pin}
            if d.id.startswith("w8:"):
                if values.get("proposal_only") is not True:
                    raise BuildError(f"{d.id}: a W8 record must be proposal_only to be shown as historical")
                row["decision_class"] = "HISTORICAL PROPOSAL (not reproduced; fenced)"
            else:
                row["decision_class"] = decision_class(values["decision"])
            if d.disposition:
                row["disposition"] = self.disposition(d.disposition.source, d.disposition.row_prefix)
            out.append(row)
        by_id = {r["id"]: r for r in out}
        for d in self.spec.decisions:
            if d.superseded_by:
                by_id[d.id].update(_superseded(d.superseded_by, by_id, d.id, d.superseded_note))
        return out

    def w8(self) -> dict[str, Any]:
        """FA-3 qualifications as text. Their numbers (historical primary, agreement, TOST) are left out: the
        qualification states what they mean, and without each cell's metric they would be unlabelled figures."""
        fa3 = self.doc(FA3)
        quals = [{"id": e["id"], "subject": e["subject"], "kind": e["kind"], "qualification": e["qualification"],
                  "source": self.pin(FA3, {"entry": f"/entries/{i}"})} for i, e in enumerate(fa3["entries"])]
        fence = self.doc(FA4)
        index = self.doc(REPORT_INDEX)
        recovery = [(i, e) for i, e in enumerate(index["entries"]) if e["integration_state"] == "executor-owned"]
        if len(recovery) != 1:
            raise BuildError("the report index must name exactly one executor-owned W8 recovery entry")
        i, e = recovery[0]
        return {
            "qualifications": quals,
            "fence": {"rule": fence["rule"], "fenced": fence["fenced"],
                      "legacy_bindings_unchanged": fence["legacy_bindings_unchanged"],
                      "source": self.pin(FA4, {"rule": "/rule", "fenced": "/fenced",
                                               "legacy_bindings_unchanged": "/legacy_bindings_unchanged"})},
            # no contract version or status: the index pins the entry, not the executor's current contract or state
            "recovery": {"id": e["id"], "workstream": e["workstream"], "integration_state": e["integration_state"],
                         "statement": "A prospective validation, owned by its executor. It is separate from the "
                                      "historical W8 study; no recovery result is shown or implied here.",
                         "source": self.pin(REPORT_INDEX, {"entry": f"/entries/{i}"})},
        }

    def runs(self) -> dict[str, Any]:
        doc = self.doc(W10_RUNS)
        return {"rows": [{k: r.get(k) for k in RUN_KEYS} for r in doc["runs"]],
                "not_imported": sorted(doc.get("not_imported", {})),
                "source": self.pin(W10_RUNS, {"rows": "/runs"})}

    @cached_property
    def phases(self) -> dict[str, list[str]]:
        """Report path -> the phase pages that link it (reports/phases/PHASE_N.md)."""
        out: dict[str, list[str]] = {}
        for n in (1, 2, 3, 4):
            page = f"reports/phases/PHASE_{n}.md"
            for target in re.findall(r"\]\(([^)#\s]+)", self.src.text(page)):
                path = str(PurePosixPath("reports/phases", target))
                parts: list[str] = []
                for part in path.split("/"):
                    parts = parts[:-1] if part == ".." else [*parts, part]
                out.setdefault("/".join(parts), []).append(f"Phase {n}")
        return out

    def reports(self) -> dict[str, Any]:
        index = self.doc(REPORT_INDEX)
        entries, withheld = [], {}
        for e in index["entries"]:
            phase = (self.phases.get(e["canonical_path"]) or ["unindexed"])[0]
            if e["integration_state"] != "historical":
                withheld[phase] = withheld.get(phase, 0) + 1
                continue
            row = {k: e[k] for k in REPORT_KEYS}
            row["phase"] = phase
            row["published"] = self.src.published(e["canonical_path"])
            row["url"] = (f"{PUBLIC_REPO_URL}/blob/{PUBLIC_LINEAGE}/{e['canonical_path']}"
                          if row["published"] else "")
            entries.append(row)
        return {"entries": entries, "withheld_counts": withheld, "source": self.pin(REPORT_INDEX)}

    def build(self) -> dict[str, Any]:
        decisions = self.decisions()
        families, comparisons = self.comparisons({d["id"]: d for d in decisions})
        return {
            "schema": SCHEMA,
            "audience": "public",
            "source": {"commit": self.src.commit, "tree": self.src.tree, "date": self.src.date,
                       "public_lineage": PUBLIC_LINEAGE,
                       "public_repo_url": PUBLIC_REPO_URL, "builder": BUILDER},
            "metrics": METRICS,
            "families": families,
            "comparisons": comparisons,
            "absolutes": self.absolutes(),
            "statements": self.statements(),
            "composition": self.composition(),
            "decisions": decisions,
            "w8": self.w8(),
            "runs": self.runs(),
            "reports": self.reports(),
            "release_tests": self.release_tests(),
        }


#: ceiling on shingles removed as already-published boilerplate; more means a published source overlaps the
#: withheld text broadly, which needs a look before anything is screened against the remainder
MAX_SUBTRACTED = 5_000


def _superseded(target: str, final: dict[str, dict[str, Any]], who: str, note: str = "") -> dict[str, Any]:
    if target not in final:
        raise BuildError(f"{who}: superseded_by {target!r} names no built decision")
    later = final[target]
    out = {"superseded_by": f"{later['label']} ({later['group']})", "final_class": later["decision_class"]}
    if note:
        out["superseded_note"] = note
    return out


def protected_shingles(src: GitSource, bundle: dict[str, Any]) -> tuple[set[int], int]:
    """8-word shingles of every file the Phase-2 publication withheld, minus text the public lineage already
    publishes unchanged in the bundle's own source files (shared boilerplate such as limitation sentences).
    Returns the set and how many shingles the subtraction removed. Fails closed on a missing withheld file."""
    manifest = json.loads(src.text(PUBLICATION_MANIFEST, PUBLIC_LINEAGE) or "{}")
    withheld = [e["path"] for e in manifest.get("excluded", [])]
    if not withheld:
        raise BuildError("the public lineage's publication manifest lists no withheld files")
    protected: set[int] = set()
    for path in withheld:
        raw = src.text(path, src.commit)
        if not raw:
            raise BuildError(f"withheld file {path} is absent at {src.commit[:12]}: the overlap screen would shrink")
        protected |= policy.shingles(policy.text_leaves(raw))
    before = len(protected)
    for path in {s["path"] for _, s in _pins(bundle) if s.get("published")}:
        protected -= policy.shingles(policy.text_leaves(src.text(path)))
    subtracted = before - len(protected)
    if subtracted > MAX_SUBTRACTED:
        raise BuildError(f"{subtracted} withheld shingles also occur in published sources (> {MAX_SUBTRACTED})")
    return protected, subtracted


def _pins(node: Any, where: str = ""):
    if isinstance(node, dict):
        if "path" in node and "blob" in node:
            yield where, node
        for k, v in node.items():
            yield from _pins(v, f"{where}/{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _pins(v, f"{where}/{i}")


__all__ = ["BUILDER", "SCHEMA", "BuildError", "Builder", "GitSource", "protected_shingles"]
