"""What each dashboard view shows, as plain data (no Streamlit import). Reads only a verified bundle.

Nothing here computes a metric. The view model groups records, formats them and attaches each record's
provenance; a chart is built only from records of one comparison family and one metric.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from app.dashboard.spec import RELEASE_VIEW, VIEWS, metric_name

#: decision classes, most to least favourable; anything that is not the package's own promotion is shown as such
CLASS_ORDER = ("INCUMBENT RETAINED", "HELD", "NOT PROMOTED", "NOT MEASURABLE", "NOT RE-RUN", "REJECTED",
               "HISTORICAL PROPOSAL (not reproduced; fenced)")


@dataclass
class Chart:
    """One family, one metric: deltas against the family's baseline with 95% intervals."""
    family: dict[str, Any]
    metric: str
    definition: str
    rows: list[dict[str, Any]]


@dataclass
class FamilyView:
    family: dict[str, Any]
    charts: list[Chart] = field(default_factory=list)
    table: list[dict[str, Any]] = field(default_factory=list)


def fmt(value: Any, digits: int = 3, signed: bool = False) -> str:
    if value is None:
        return "not recorded"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:{'+' if signed else ''}.{digits}f}"
    return str(value)


def outcome(record: dict[str, Any]) -> str:
    """The recorded decision class, and the later decision that superseded it where there is one."""
    original = record.get("decision_class", "benchmark only")
    if record.get("final_class"):
        note = f" ({record['superseded_note']})" if record.get("superseded_note") else ""
        return f"{original}; re-decided: {record['final_class']}{note}"
    return original


def interval(low: Any, high: Any, signed: bool = True) -> str:
    if low is None or high is None:
        return "no interval in source"
    return f"[{fmt(float(low), 3, signed)}, {fmt(float(high), 3, signed)}]"


class DashboardModel:
    def __init__(self, bundle: dict[str, Any]) -> None:
        self.b = bundle
        self.source = bundle["source"]

    # ------------------------------------------------------------------ provenance

    def provenance(self, pin: dict[str, Any], pointer: str | None = None) -> str:
        where = f"{pin['path']} (blob {pin['blob'][:12]})"
        if pointer is None and pin.get("pointers"):
            pointer = next(iter(pin["pointers"].values()))
        return f"{where} {pointer}" if pointer else where

    def link(self, pin: dict[str, Any]) -> str:
        """A public URL when the public lineage holds this exact blob; otherwise empty (internal record)."""
        if not pin.get("published"):
            return ""
        return f"{self.source['public_repo_url']}/blob/{self.source['public_lineage']}/{pin['path']}"

    # ------------------------------------------------------------------ views

    def views(self) -> tuple[str, ...]:
        return VIEWS

    def status(self) -> list[dict[str, str]]:
        return [{"item": s["label"], "recorded statement": s["literal"].replace("**", ""),
                 "source": f"{s['source']['path']}:{s['line']}"} for s in self.b["statements"]]

    def composition(self) -> list[dict[str, str]]:
        return [{"component": c["label"], "value": "none (not on the request path)" if c["value"] is None
                 else str(c["value"]), "source": self.provenance(c["source"])} for c in self.b["composition"]]

    def current_decisions(self) -> list[dict[str, Any]]:
        """Evaluated retrieval alternatives at their latest decision: not the control, not a descriptive subset,
        not W8 (shown on its own), and not an outcome a later decision superseded."""
        return [d for d in self.b["decisions"] if d.get("counted", True) and not d.get("superseded_by")]

    def decision_counts(self) -> dict[str, int]:
        counts = Counter(d["decision_class"] for d in self.current_decisions())
        return {k: counts[k] for k in CLASS_ORDER if counts[k]}

    def superseded_count(self) -> int:
        return sum(1 for d in self.b["decisions"] if d.get("superseded_by"))

    def families(self, view: str) -> list[FamilyView]:
        out = []
        for f in self.b["families"]:
            if f["view"] != view:
                continue
            members = [c for c in self.b["comparisons"] if c["family"] == f["id"]]
            fv = FamilyView(f)
            by_metric: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for c in members:
                by_metric[c["metric"]].append(c)
                fv.table.append({
                    "candidate": c["candidate"], "metric": metric_name(c["metric"]),
                    "delta vs baseline": fmt(c["delta"], signed=True),
                    "95% interval": interval(c["ci_low"], c["ci_high"]), "verdict": c["verdict"], "n": c["n"],
                    "decision": outcome(c) if "decision_class" in c else "benchmark only (no decision rule)",
                    "superseded by": c.get("superseded_by", ""),
                    "limitations": "; ".join(c.get("limitations") or []),
                    "source": self.provenance(c["source"], c["source"]["pointers"]["delta"]),
                })
            for metric, rows in by_metric.items():
                # the decision (and any later re-decision) sits in the label, so a "better" verdict is never
                # read as a promotion
                fv.charts.append(Chart(f, metric, self.b["metrics"].get(metric, metric), [
                    {"candidate": r["candidate"], "label": f"{r['candidate']} [{outcome(r)}]",
                     "delta": r["delta"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                     "verdict": r["verdict"], "decision": outcome(r),
                     "limitations": "; ".join(r.get("limitations") or []) or "see the family limitation",
                     "source": self.provenance(r["source"], r["source"]["pointers"]["delta"])} for r in rows]))
            out.append(fv)
        return out

    def absolutes(self, view: str) -> list[dict[str, str]]:
        return [{"measure": a["label"], "metric": metric_name(a["metric"]),
                 "value": fmt(a["value"], 4 if isinstance(a["value"], float) and a["value"] < 10 else 1),
                 "95% interval": interval(a.get("ci_low"), a.get("ci_high"), signed=False) if "ci_low" in a
                 else "no interval in source", "n": str(a.get("n", "not recorded")), "context": a["context"],
                 "source": self.provenance(a["source"], a["source"]["pointers"]["value"])}
                for a in self.b["absolutes"] if a["view"] == view]

    def decisions(self) -> dict[str, list[dict[str, str]]]:
        groups: dict[str, list[dict[str, str]]] = defaultdict(list)
        for d in self.b["decisions"]:
            if "disposition" in d:  # W8: the historical proposal, then the accepted current disposition
                row = {"role": d["label"], "historical W8 proposal (not current)": str(d["decision"]),
                       "current Phase-2 disposition": d["disposition"]["text"],
                       "disposition source": f"{d['disposition']['source']['path']}:{d['disposition']['line']}"}
            else:
                row = {"item": d["label"], "outcome": outcome(d), "superseded by": d.get("superseded_by", ""),
                       "recorded decision": str(d["decision"])}
            row.update({"rationale": str(d.get("rationale") or ""), "destination": str(d.get("destination") or ""),
                        "limitations": "; ".join(d.get("limitations") or []), "source": self.provenance(d["source"])})
            groups[d["group"]].append(row)
        return dict(groups)

    def w8(self) -> dict[str, Any]:
        w8 = self.b["w8"]
        return {
            "qualifications": [{"id": q["id"], "cell": q["subject"], "kind": q["kind"],
                                "qualification": q["qualification"]} for q in w8["qualifications"]],
            "fence_rule": w8["fence"]["rule"],
            "fenced": [{"fenced": x.get("model") or x.get("composition"), "scope": x["scope"]}
                       for x in w8["fence"]["fenced"]],
            "legacy": [{"role": k, "binding (legacy, unpromoted)": v}
                       for k, v in sorted(w8["fence"]["legacy_bindings_unchanged"].items())],
            "recovery": w8["recovery"],
        }

    def runs(self, kind: str | None = None, state: str | None = None) -> tuple[list[dict[str, Any]], dict[str, int]]:
        rows = [r for r in self.b["runs"]["rows"]
                if (kind is None or r["kind"] == kind) and (state is None or r["terminal_state"] == state)]
        counts = Counter(r["terminal_state"] for r in rows)
        return [{**r, "sha256": r["sha256"][:16]} for r in rows], dict(sorted(counts.items()))

    def reports(self) -> dict[str, list[dict[str, str]]]:
        groups: dict[str, list[dict[str, str]]] = defaultdict(list)
        for e in self.b["reports"]["entries"]:
            groups[e["phase"]].append({
                "workstream": e["workstream"], "status": e["evidence_status"], "contract": e["contract"],
                "state": e["integration_state"], "record": e["canonical_path"], "blob": e["blob"],
                "public copy": e["url"] or "internal record (not in the public lineage)"})
        return dict(sorted(groups.items()))

    def release_tests(self) -> list[dict[str, Any]]:
        """Each release test for the page: failed when any bar's own pass cell says no, counts beside their intervals."""
        out = []
        for t in self.b["release_tests"]:
            named = t["landmarks"]
            found, total = len(named["shown"]), len(named["shown"]) + len(named["missing"])
            rows = [{"what": m["label"], "result": f"{m['count']} of {m['n']}",
                     "interval": f"{m['ci_low']:.1%} to {m['ci_high']:.1%}"} for m in t["measures"]]
            pooled = next(b for b in t["bars"] if b["label"] == "Precision, pooled")
            rows.append({"what": "Relevant studies, counted together with the practice questions used while building the "
                                 "search (\"dev\")", "result": pooled["result"],
                         "interval": "in square brackets" if "[" in pooled["result"] else "not in the record"})
            rows.append({"what": "Well-known trials, named before the test, that the search found",
                         "result": f"{found} of {total}", "interval": "not in the record"})
            out.append({"label": t["label"], "date": t["started"][:10], "code": t["code"][:12],
                        "failed": any(b["passed"].startswith("no") for b in t["bars"]), "outcome": t["outcome"],
                        "rows": rows, "missing": named["missing"], "bars": t["bars"], "statements": t["statements"],
                        "source": self.provenance(t["bars"][0]["source"]),
                        "scores": self.provenance({**t["measures"][0]["source"], "pointers": {}})})
        return out

    def withheld_reports(self) -> dict[str, int]:
        return dict(sorted(self.b["reports"]["withheld_counts"].items()))


__all__ = ["CLASS_ORDER", "RELEASE_VIEW", "Chart", "DashboardModel", "FamilyView", "fmt", "interval", "metric_name",
           "outcome"]
